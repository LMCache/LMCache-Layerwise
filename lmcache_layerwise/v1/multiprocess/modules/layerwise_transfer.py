# SPDX-License-Identifier: Apache-2.0
"""The layer-wise transfer module and the server module serving its RPCs.

Load with::

    lmcache server ... --server-module '{
        "module_path": "lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer",
        "config": {"batch_layers": 4}}'

``batch_layers`` (default 4) is how many model layers each signalled batch
of a retrieve covers. ``frames_port`` (default 0, a random free port) is the
TCP port of the frame channel, bound on the server's ``--host``; fix it when
only known ports are reachable, as with published container ports.
``enqueue_per_batch`` (default false) enqueues and signals each layer batch
as soon as it is built, instead of an object group's batches in one native
call. It pays off when that one call would enqueue many copies, as with a
small ``batch_layers``, and costs a little per extra call otherwise.
"""

# Standard
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence
import threading
import time

# Third Party
import zmq

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.utils import EngineType
from lmcache.v1.distributed.storage_manager import l1_owners_of
from lmcache.v1.gpu_connector.utils import LayoutHints
from lmcache.v1.mp_observability.event import Event, EventType, next_transfer_key
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey, KVCache
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.ext_server_module import server_module_handler
from lmcache.v1.multiprocess.group_view import EngineGroupInfo
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
    all_null_chunk_masks,
    get_layout_desc,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache_layerwise import _dsa, debug
from lmcache_layerwise.v1.multiprocess import protocol
from lmcache_layerwise.v1.multiprocess.dsa_fd_channel import (
    DsaFdChannelServer,
    dsa_fd_channel_path,
)
from lmcache_layerwise.v1.multiprocess.dsa_transfer import (
    DsaBackend,
    DsaConfig,
    DsaEventGate,
    DsaObjectGroupPlan,
    PreparedDsaObjectGroup,
    parse_dsa_config,
    prepare_dsa_object_group_transfer,
    server_attach_dsa_bar,
    should_fallback_to_cuda_for_groups,
)
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import (
    DsaWqManager,
    dsa_fail_fast,
)
from lmcache_layerwise.v1.platform.base.event_pool import EventPool
from lmcache_layerwise.v1.platform.devices.cuda.cache_context import (
    GPULayerwiseCacheContext,
)

logger = init_logger(__name__)

_MAX_COMPLETED_CALL_STATUSES = 8192


@dataclass(frozen=True)
class _PreparedGroupSubmission:
    prepared: PreparedDsaObjectGroup
    priorities: list[int]
    sort_keys: list[int]
    batch_group_indices: list[list[int]]
    batch_local_layers: list[list[int]]
    reg_layer_indices: list[list[int]]


@dataclass
class _PriorityRetrieveJob:
    instance_id: int
    call_id: int
    bundle_id: int
    backend: DsaBackend
    device_str: str
    model_name: str
    request_id: str
    cache_salt: str
    transfer_key: str
    wq_name: str
    bar1_flush: bool
    async_load_layers: int
    sort_p0: bool
    submissions: list[_PreparedGroupSubmission]
    remaining_batches: int
    total_batches: int
    total_chunks: int
    retained_keys: list[Any]
    read_completion: Any
    held_memory_objs: list[Any]
    retrieved_count: int
    total_bytes: int
    num_tokens: int
    uncovered_layers: list[int]
    t_submit: float
    succeeded: bool = True
    total_descs: int = 0
    total_dsa_ns: int = 0
    completed: bool = False


@dataclass
class _PriorityStoreJob:
    instance_id: int
    call_id: int
    bundle_id: int
    backend: DsaBackend
    device_str: str
    model_name: str
    request_id: str
    transfer_key: str
    wq_name: str
    submissions: list[_PreparedGroupSubmission]
    remaining_batches: int
    total_batches: int
    total_chunks: int
    l1_owners: dict[Any, int]
    held_memory_objs: list[Any]
    stored_count: int
    total_bytes: int
    num_tokens: int
    t_submit: float
    succeeded: bool = True
    total_descs: int = 0
    total_dsa_ns: int = 0
    completed: bool = False


@dataclass(frozen=True)
class _QueuedTaskRef:
    job: _PriorityRetrieveJob | _PriorityStoreJob
    is_h2d: bool
    reg_layer_indices: list[int]


def _select_batch_priorities(
    cache_context: Any,
    plan: DsaObjectGroupPlan,
    async_load_layers: int,
) -> tuple[list[int], bool]:
    num_batches = len(plan.batches)
    if async_load_layers == 0:
        return [_dsa.PRIORITY_P0] * num_batches, True
    if async_load_layers < 0:
        return [_dsa.PRIORITY_P1] * num_batches, False

    raw_depths = getattr(cache_context, "model_depths", None)
    if raw_depths is not None:
        sorted_depths = sorted(set(raw_depths))
    else:
        sorted_depths = list(range(int(cache_context.num_layers)))

    if async_load_layers >= len(sorted_depths):
        return [_dsa.PRIORITY_P1] * num_batches, False

    leading_depths = set(sorted_depths[:async_load_layers])
    priorities: list[int] = []
    for batch in plan.batches:
        is_leading = False
        for depth in batch.depths:
            if depth in leading_depths:
                is_leading = True
                break
        if is_leading:
            priorities.append(_dsa.PRIORITY_P1)
        else:
            priorities.append(_dsa.PRIORITY_P2)
    return priorities, False


def _batch_layers(config: Mapping[str, Any]) -> int:
    value = config.get("batch_layers", 4)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"batch_layers must be an integer >= 1, got {value!r}")
    return value


def _enqueue_per_batch(config: Mapping[str, Any]) -> bool:
    value = config.get("enqueue_per_batch", False)
    if not isinstance(value, bool):
        raise ValueError(f"enqueue_per_batch must be a boolean, got {value!r}")
    return value


def _frames_port(config: Mapping[str, Any]) -> int:
    value = config.get("frames_port", 0)
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < 65536:
        raise ValueError(f"frames_port must be an integer in [0, 65535], got {value!r}")
    return value


class _RetrieveSignal:
    """The :class:`LayerSignal` of one retrieve.

    A batch's leader is its first KV cache, and the leader's pool event marks
    the batch. Announcing a batch notes the leader of each of its caches and
    publishes a frame.
    """

    def __init__(
        self,
        pool: EventPool,
        stream: object,
        num_layers: int,
        publish: Callable[[int, list[int]], None],
    ) -> None:
        self._pool = pool
        self._stream = stream
        self._publish = publish
        self.leaders = [-1] * num_layers
        """Leader of each KV cache; -1 until a batch covers it."""

    def event(self, layers: list[int]) -> int:
        return self._pool.native_event(layers[0])

    def __call__(self, layers: list[int], *, recorded: bool = False) -> None:
        leader = layers[0]
        if not recorded:
            self._pool.record(leader, self._stream)
        for layer in layers:
            self.leaders[layer] = leader
        self._publish(leader, layers)

    def mark_dsa_ready(self, layers: list[int]) -> None:
        for layer in layers:
            self.leaders[layer] = protocol.DSA_READY_LEADER
        self._publish(protocol.DSA_READY_LEADER, layers)


class _FramePublisher:
    """The frame channel: a ZMQ PUB socket, one topic per instance.

    A retrieve sends its frames from its own thread, non-blocking, under a
    lock. A sender thread would cost a GIL handoff per frame: it waits up to
    the interpreter's switch interval to run whenever a retrieve is running
    Python. Frames never wait for the worker; PUB drops what a slow or
    absent subscriber cannot take.

    Args:
        host: Interface to bind, as the server's request port.
        port: Port to bind; 0 for a random free one.

    Raises:
        RuntimeError: If the port cannot be bound.
    """

    def __init__(self, host: str, port: int = 0) -> None:
        socket = zmq.Context.instance().socket(zmq.PUB)
        socket.setsockopt(zmq.LINGER, 0)
        address = f"tcp://{host or '*'}"
        try:
            if port:
                socket.bind(f"{address}:{port}")
            else:
                port = socket.bind_to_random_port(address)
        except zmq.ZMQError as e:
            socket.close()
            raise RuntimeError(
                f"Cannot bind the layer-wise frame channel to {address}:{port}: {e}"
            ) from e
        self.port = port
        self._socket = socket
        self._lock = threading.Lock()
        self._closed = False

    def publish(self, instance_id: int, frame: protocol.Frame) -> None:
        parts = [protocol.frames_topic(instance_id), protocol.encode(frame)]
        with self._lock:
            if self._closed:
                return
            try:
                self._socket.send_multipart(parts, flags=zmq.NOBLOCK)
            except zmq.ZMQError:
                # Frames are best effort; the answer names every event.
                logger.debug("Dropped a layer-wise frame", exc_info=True)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._socket.close()


class LayerwiseTransferModule(LMCacheDrivenTransferModule):
    """LMCache-driven transfer module with a layer-wise retrieve.

    Every store writes layer-major objects, so plain ``retrieve`` cannot read
    them and is refused; :meth:`retrieve_layerwise` runs the inherited
    retrieve with a per-batch signal instead. Everything else is LMCache's.
    It keeps the inherited ``module_name``, so the server builds it in place
    of :class:`LMCacheDrivenTransferModule`.

    Args:
        ctx: The shared server context.
        layer_batch: Model depths per signalled layer batch.
        enqueue_per_batch: Enqueue and signal each layer batch as soon as it
            is built.
        frames_host: Interface the frame channel binds; the server's host.
        frames_port: Port the frame channel binds; 0 for a random free one.

    Raises:
        ValueError: For a ``layer_batch`` below 1.
        RuntimeError: If the frame channel cannot be bound.
    """

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> "LayerwiseTransferModule":
        """Build from the ``--server-module`` config.

        Raises:
            ValueError: For an invalid ``batch_layers``,
                ``enqueue_per_batch`` or ``frames_port``, or
                in ``engine_driven`` transfer mode.
            RuntimeError: If ``frames_port`` cannot be bound.
        """
        if build_ctx.mp_config.supported_transfer_mode == "engine_driven":
            raise ValueError(
                "lmcache_layerwise needs --supported-transfer-mode "
                "lmcache_driven or auto"
            )
        config = build_ctx.config_for(cls)
        dsa_config = parse_dsa_config(config)
        dsa_fd_socket_path = ""
        if dsa_config.enable:
            mp_port = getattr(build_ctx.mp_config, "port", 0)
            dsa_fd_socket_path = dsa_fd_channel_path(int(mp_port))
        return cls(
            build_ctx.engine_context,
            layer_batch=_batch_layers(config),
            enqueue_per_batch=_enqueue_per_batch(config),
            frames_host=build_ctx.mp_config.host,
            frames_port=_frames_port(config),
            dsa_config=dsa_config,
            dsa_fd_socket_path=dsa_fd_socket_path,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        layer_batch: int = 4,
        enqueue_per_batch: bool = False,
        frames_host: str = "localhost",
        frames_port: int = 0,
        *,
        dsa_config: DsaConfig | None = None,
        dsa_fd_socket_path: str = "",
        dsa_wq_manager: DsaWqManager | None = None,
    ) -> None:
        if layer_batch < 1:
            raise ValueError(f"layer_batch must be at least 1, got {layer_batch}")
        super().__init__(ctx)
        self._layer_batch = layer_batch
        self._enqueue_per_batch = enqueue_per_batch
        self._dsa_config = dsa_config if dsa_config is not None else DsaConfig()
        self._tls = threading.local()
        # Per-instance layer-wise state, guarded by its own leaf lock.
        self._layerwise_lock = threading.Lock()
        self._model_depths: dict[int, list[int]] = {}
        self._event_pools: dict[int, EventPool] = {}
        self._call_status_lock = threading.Lock()
        self._inflight_calls: dict[int, set[int]] = {}
        self._completed_calls: dict[int, OrderedDict[int, bool]] = {}
        self._frames: _FramePublisher | None = _FramePublisher(frames_host, frames_port)
        self._dsa_fd_server: DsaFdChannelServer | None = None
        self._dsa_wq_manager: DsaWqManager | None = None
        if self._dsa_config.enable:
            socket_path = (
                dsa_fd_socket_path if dsa_fd_socket_path else dsa_fd_channel_path(0)
            )
            self._dsa_fd_server = DsaFdChannelServer(socket_path)
            self._dsa_wq_manager = (
                dsa_wq_manager
                if dsa_wq_manager is not None
                else DsaWqManager(self._dsa_config.wqs)
            )

    @property
    def layer_batch(self) -> int:
        """Model depths per signalled layer batch."""
        return self._layer_batch

    @property
    def dsa_enabled(self) -> bool:
        return self._dsa_config.enable

    @property
    def dsa_priority_queue_enabled(self) -> bool:
        return self._dsa_config.enable and self._dsa_config.priority_queue

    @property
    def dsa_fd_server(self) -> DsaFdChannelServer | None:
        return self._dsa_fd_server

    @property
    def dsa_wq_manager(self) -> DsaWqManager | None:
        return self._dsa_wq_manager

    def _create_cache_context(
        self,
        kv_caches: KVCache,
        *,
        instance_id: int,
        engine_type: EngineType,
        layout_hints: LayoutHints | None,
        engine_group_infos: Sequence[EngineGroupInfo],
    ) -> BaseCacheContext:
        with self._layerwise_lock:
            model_depths = self._model_depths.get(instance_id)
        return GPULayerwiseCacheContext(
            kv_caches,
            self._ctx.chunk_size,
            layout_hints,
            engine_group_infos,
            engine_type,
            self._ctx.separate_object_groups,
            self._ctx.full_sw_kv,
            model_depths=model_depths,
            layer_signal=lambda: getattr(self._tls, "signal", None),
            layer_batch=self._layer_batch,
            enqueue_per_batch=self._enqueue_per_batch,
            dsa_enabled=self._dsa_config.enable,
        )

    @request_handler()
    def unregister_kv_cache(self, instance_id: int) -> None:
        """Unregister as LMCache does, then drop the layer-wise state."""
        super().unregister_kv_cache(instance_id)
        self.drop_instance_state(instance_id)

    def drop_instance_state(self, instance_id: int) -> None:
        """Drop a gone instance's depths and events."""
        with self._layerwise_lock:
            self._model_depths.pop(instance_id, None)
            self._event_pools.pop(instance_id, None)
        with self._call_status_lock:
            self._inflight_calls.pop(instance_id, None)
            self._completed_calls.pop(instance_id, None)

    def close(self) -> None:
        """Close the frame channel, then run LMCache's teardown."""
        with self._layerwise_lock:
            frames, self._frames = self._frames, None
            dsa_fd_server, self._dsa_fd_server = self._dsa_fd_server, None
            self._event_pools.clear()
            self._model_depths.clear()
        with self._call_status_lock:
            self._inflight_calls.clear()
            self._completed_calls.clear()
        if frames is not None:
            frames.close()
        if dsa_fd_server is not None:
            dsa_fd_server.close()
        super().close()

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def retrieve(
        self,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
        skip_first_n_tokens: int = 0,
    ) -> tuple[bytes, bool]:
        """Refuse a plain retrieve: stored objects are layer-major.

        Answered rather than raised, so the worker fails fast instead of
        waiting out its timeout; no device work is submitted.

        Returns:
            ``(b"", False)``.
        """
        del key, gpu_block_ids, event_ipc_handle, skip_first_n_tokens
        logger.error(
            "Rejecting plain retrieve for GPU instance ID %d: this server "
            "stores layer-major objects and serves layerwise.retrieve only. "
            "Run the worker with the layer-wise connector.",
            instance_id,
        )
        return b"", False

    def set_model_depths(self, instance_id: int, depths: list[int]) -> None:
        """Record each KV cache's model depth before it is registered.

        Raises:
            ValueError: For a negative depth.
        """
        if any(d < 0 for d in depths):
            raise ValueError("model depths must be non-negative")
        with self._layerwise_lock:
            self._model_depths[instance_id] = list(depths)

    def register_events(self, instance_id: int) -> protocol.RegisterEventsResponse:
        """Create, once, the event pool of a registered instance.

        Raises:
            ValueError: If the instance is not registered.
        """
        with self._layerwise_lock:
            pool = self._event_pools.get(instance_id)
        if pool is None:
            entry = self.get_and_touch_context_entry(instance_id)
            if entry is None or entry.event_backend is None:
                raise ValueError(f"GPU instance ID {instance_id} is not registered")
            cache_context = entry.cache_context
            new_pool = EventPool(
                entry.event_backend, cache_context.device, cache_context.num_layers
            )
            with self._layerwise_lock:
                pool = self._event_pools.setdefault(instance_id, new_pool)
        frames = self._frames
        dsa_fd_server = self._dsa_fd_server
        return protocol.RegisterEventsResponse(
            self._layer_batch,
            pool.handles,
            frames.port if frames else 0,
            dsa_enabled=self._dsa_config.enable,
            dsa_fd_socket_path=dsa_fd_server.path if dsa_fd_server is not None else "",
            gdrdrv_dev=self._dsa_config.gdrdrv_dev,
            dsa_priority_queue=self.dsa_priority_queue_enabled,
        )

    def _attach_priority_runtime(
        self, instance_id: int, entry: Any, backend: DsaBackend
    ) -> None:
        pq = _dsa.DsaPriorityQueue.create(
            backend.queue_ctx, f"dsa-pq-{backend.wq_name}"
        )
        gate = DsaEventGate(
            entry.cache_context.device,
            entry.event_backend,
            name=f"dsa-gate-{instance_id}",
        )
        notifier = threading.Thread(
            target=self._run_priority_notifier,
            args=(instance_id, backend, pq),
            name=f"dsa-notify-{instance_id}",
            daemon=True,
        )
        backend.priority_queue = pq
        backend.event_gate = gate
        backend.notifier_thread = notifier
        notifier.start()

    def register_dsa_bar(
        self, request: protocol.RegisterDsaBarRequest
    ) -> protocol.RegisterDsaBarResponse:
        if (
            not self._dsa_config.enable
            or self._dsa_fd_server is None
            or self._dsa_wq_manager is None
        ):
            raise RuntimeError("DSA transfer is not enabled on this server")
        entry = self.get_and_touch_context_entry(request.instance_id)
        if entry is None:
            dsa_fail_fast(
                f"layerwise.register_dsa_bar called for unregistered GPU instance "
                f"{request.instance_id}"
            )
        on_backend_created: Callable[[DsaBackend], None] | None = None
        if self._dsa_config.priority_queue:
            on_backend_created = lambda backend: self._attach_priority_runtime(
                request.instance_id, entry, backend
            )
        return server_attach_dsa_bar(
            cache_context=entry.cache_context,
            request=request,
            fd_server=self._dsa_fd_server,
            wq_manager=self._dsa_wq_manager,
            dsa_config=self._dsa_config,
            on_backend_created=on_backend_created,
        )

    def _mark_call_inflight(self, instance_id: int, call_id: int) -> None:
        with self._call_status_lock:
            inflight = self._inflight_calls.get(instance_id)
            if inflight is None:
                inflight = set()
                self._inflight_calls[instance_id] = inflight
            inflight.add(call_id)
            completed = self._completed_calls.get(instance_id)
            if completed is not None:
                completed.pop(call_id, None)

    def _mark_call_done(
        self, instance_id: int, call_id: int, succeeded: bool
    ) -> None:
        with self._call_status_lock:
            inflight = self._inflight_calls.get(instance_id)
            if inflight is not None:
                inflight.discard(call_id)
            completed = self._completed_calls.get(instance_id)
            if completed is None:
                completed = OrderedDict()
                self._completed_calls[instance_id] = completed
            completed[call_id] = succeeded
            completed.move_to_end(call_id)
            while len(completed) > _MAX_COMPLETED_CALL_STATUSES:
                completed.popitem(last=False)

    def query_call_status(
        self, instance_id: int, call_ids: list[int]
    ) -> protocol.QueryCallStatusResponse:
        statuses: list[int] = []
        with self._call_status_lock:
            inflight = self._inflight_calls.get(instance_id)
            completed = self._completed_calls.get(instance_id)
            for call_id in call_ids:
                if completed is not None and call_id in completed:
                    statuses.append(
                        protocol.CALL_STATUS_DONE_OK
                        if completed[call_id]
                        else protocol.CALL_STATUS_DONE_ERR
                    )
                elif inflight is not None and call_id in inflight:
                    statuses.append(protocol.CALL_STATUS_INFLIGHT)
                else:
                    statuses.append(protocol.CALL_STATUS_UNKNOWN)
        return protocol.QueryCallStatusResponse(statuses=statuses)

    def promote_bundles(
        self, instance_id: int, call_ids: list[int]
    ) -> protocol.PromoteBundlesResponse:
        if not call_ids or not self.dsa_priority_queue_enabled:
            return protocol.PromoteBundlesResponse(moved=0)
        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            return protocol.PromoteBundlesResponse(moved=0)
        cache_context = entry.cache_context
        with cache_context.dsa_lock:
            backend = getattr(cache_context, "dsa_backend", None)
            if backend is None or not backend.active or backend.priority_queue is None:
                return protocol.PromoteBundlesResponse(moved=0)
            pq = backend.priority_queue
            gate = backend.event_gate

        bundle_ids: list[int] = []
        for call_id in call_ids:
            bundle_ids.append(call_id + 1)
        if gate is not None:
            gate.mark_promoted(bundle_ids)
        moved = int(pq.promote_bundles(bundle_ids, _dsa.PRIORITY_P0, True))
        return protocol.PromoteBundlesResponse(moved=moved)

    def _submit_job_to_priority_queue(
        self,
        job: _PriorityRetrieveJob | _PriorityStoreJob,
        is_h2d: bool,
        promoted: bool = False,
    ) -> None:
        backend = job.backend
        pq = backend.priority_queue
        if pq is None:
            job.succeeded = False
            if is_h2d:
                assert isinstance(job, _PriorityRetrieveJob)
                self._finalize_retrieve_job(job)
            else:
                assert isinstance(job, _PriorityStoreJob)
                self._finalize_store_job(job)
            return

        submitted_batches = 0
        for sub_index in range(len(job.submissions)):
            sub = job.submissions[sub_index]
            batch_count = len(sub.batch_group_indices)
            task_ids = backend.next_task_ids(batch_count)
            task_refs: list[tuple[int, _QueuedTaskRef]] = []
            for idx in range(batch_count):
                task_refs.append(
                    (
                        task_ids[idx],
                        _QueuedTaskRef(
                            job=job,
                            is_h2d=is_h2d,
                            reg_layer_indices=sub.reg_layer_indices[idx],
                        ),
                    )
                )
            backend.register_pending_tasks(task_refs)

            if promoted:
                priorities = [_dsa.PRIORITY_P0] * batch_count
                sort_p0 = True
            else:
                priorities = sub.priorities
                sort_p0 = is_h2d and isinstance(job, _PriorityRetrieveJob) and job.sort_p0

            try:
                pq.submit_batches(
                    sub.prepared.plan.geometries,
                    sub.prepared.chunk_host_ptrs,
                    sub.prepared.chunk_nbytes,
                    sub.prepared.chunk_indices,
                    sub.prepared.group_block_ids,
                    sub.prepared.chunk_skip_blocks,
                    is_h2d,
                    sub.prepared.bar1_flush if is_h2d else False,
                    job.bundle_id,
                    task_ids,
                    priorities,
                    sub.sort_keys,
                    sub.batch_group_indices,
                    sub.batch_local_layers,
                    sort_p0,
                )
            except RuntimeError:
                for task_id in task_ids:
                    backend.pop_pending_task(task_id)
                job.succeeded = False
                if submitted_batches == 0:
                    if is_h2d:
                        assert isinstance(job, _PriorityRetrieveJob)
                        self._finalize_retrieve_job(job)
                    else:
                        assert isinstance(job, _PriorityStoreJob)
                        self._finalize_store_job(job)
                    return
                unsubmitted = 0
                for rem_index in range(sub_index, len(job.submissions)):
                    unsubmitted += len(
                        job.submissions[rem_index].batch_group_indices
                    )
                job.remaining_batches -= unsubmitted
                if job.remaining_batches <= 0:
                    if is_h2d:
                        assert isinstance(job, _PriorityRetrieveJob)
                        self._finalize_retrieve_job(job)
                    else:
                        assert isinstance(job, _PriorityStoreJob)
                        self._finalize_store_job(job)
                return
            submitted_batches += batch_count

    def _run_priority_notifier(
        self, instance_id: int, backend: DsaBackend, pq: Any
    ) -> None:
        while True:
            completed_items = pq.pop_completed_batch(64)
            if not completed_items:
                break
            for task_id, desc_count, elapsed_ns, cancelled in completed_items:
                task_ref = backend.pop_pending_task(int(task_id))
                if task_ref is None:
                    continue
                try:
                    self._on_completed_priority_task(
                        task_ref, int(desc_count), int(elapsed_ns), bool(cancelled)
                    )
                except Exception:
                    logger.exception(
                        "Error handling completed priority DSA task %d for "
                        "instance %d",
                        task_id,
                        instance_id,
                    )

    def _on_completed_priority_task(
        self,
        task_ref: _QueuedTaskRef,
        desc_count: int,
        elapsed_ns: int,
        cancelled: bool,
    ) -> None:
        job = task_ref.job
        if cancelled:
            job.succeeded = False
        else:
            job.total_descs += desc_count
            job.total_dsa_ns += elapsed_ns
            if task_ref.is_h2d and task_ref.reg_layer_indices:
                self._publish_frame(
                    job.instance_id,
                    protocol.Frame(
                        job.call_id,
                        protocol.DSA_READY_LEADER,
                        task_ref.reg_layer_indices,
                    ),
                )
        job.remaining_batches -= 1
        if job.remaining_batches <= 0:
            if task_ref.is_h2d:
                assert isinstance(job, _PriorityRetrieveJob)
                self._finalize_retrieve_job(job)
            else:
                assert isinstance(job, _PriorityStoreJob)
                self._finalize_store_job(job)

    def _finalize_retrieve_job(self, job: _PriorityRetrieveJob) -> None:
        if job.completed:
            return
        job.completed = True

        if job.retained_keys:
            try:
                self._ctx.storage_manager.finish_read_by_owner(job.read_completion)
            except Exception:
                logger.exception(
                    "Failed to release L1 read locks for call_id=%d (req=%s)",
                    job.call_id,
                    job.request_id,
                )
        job.held_memory_objs.clear()

        if job.succeeded and job.uncovered_layers:
            self._publish_frame(
                job.instance_id,
                protocol.Frame(
                    job.call_id, protocol.DSA_READY_LEADER, job.uncovered_layers
                ),
            )

        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_RETRIEVE_END,
                session_id=job.request_id,
                metadata={
                    "retrieved_count": job.retrieved_count if job.succeeded else 0,
                    "device": job.device_str,
                    "engine_id": job.instance_id,
                    "model_name": job.model_name,
                    "cache_salt": job.cache_salt,
                    "total_bytes": job.total_bytes if job.succeeded else 0,
                    "num_tokens": job.num_tokens if job.succeeded else 0,
                    "transfer_key": job.transfer_key,
                },
            )
        )

        self._mark_call_done(job.instance_id, job.call_id, job.succeeded)
        done_leader = (
            protocol.DSA_DONE_OK_LEADER
            if job.succeeded
            else protocol.DSA_DONE_ERR_LEADER
        )
        self._publish_frame(
            job.instance_id, protocol.Frame(job.call_id, done_leader, [])
        )

        total_ms = (time.monotonic() - job.t_submit) * 1e3
        dsa_ms = job.total_dsa_ns * 1e-6
        if job.succeeded and not job.backend.logged_first_h2d:
            job.backend.logged_first_h2d = True
            logger.info(
                "First Intel DSA priority-queue H2D retrieve completed on %s "
                "via %s: %d chunk(s), %d batch(es), %d desc(s), dsa=%.2f ms, "
                "total=%.2f ms, flush=%s",
                job.device_str,
                job.wq_name,
                job.total_chunks,
                job.total_batches,
                job.total_descs,
                dsa_ms,
                total_ms,
                job.bar1_flush,
            )
        if debug.ENABLED:
            logger.info(
                "layerwise-dsa[group 0] H2D: %d chunk(s), %d batch(es), "
                "%d desc(s), dsa=%.2f ms, total=%.2f ms "
                "(wq=%s, pq=True, async_layers=%d, ok=%s)",
                job.total_chunks,
                job.total_batches,
                job.total_descs,
                dsa_ms,
                total_ms,
                job.wq_name,
                job.async_load_layers,
                job.succeeded,
            )

    def _finalize_store_job(self, job: _PriorityStoreJob) -> None:
        if job.completed:
            return
        job.completed = True

        committed_count = 0
        if job.succeeded and job.stored_count > 0:
            try:
                self._finish_write(job.l1_owners)
                committed_count = job.stored_count
            except Exception:
                logger.exception(
                    "Failed to commit L1 write for call_id=%d (req=%s)",
                    job.call_id,
                    job.request_id,
                )
                job.succeeded = False
        job.held_memory_objs.clear()

        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_STORE_END,
                session_id=job.request_id,
                metadata={
                    "stored_count": committed_count,
                    "device": job.device_str,
                    "engine_id": job.instance_id,
                    "model_name": job.model_name,
                    "total_bytes": job.total_bytes if committed_count else 0,
                    "num_tokens": job.num_tokens if committed_count else 0,
                    "transfer_key": job.transfer_key,
                },
            )
        )

        self._mark_call_done(job.instance_id, job.call_id, job.succeeded)
        done_leader = (
            protocol.DSA_DONE_OK_LEADER
            if job.succeeded
            else protocol.DSA_DONE_ERR_LEADER
        )
        self._publish_frame(
            job.instance_id, protocol.Frame(job.call_id, done_leader, [])
        )

        total_ms = (time.monotonic() - job.t_submit) * 1e3
        dsa_ms = job.total_dsa_ns * 1e-6
        if job.succeeded and not job.backend.logged_first_d2h:
            job.backend.logged_first_d2h = True
            logger.info(
                "First Intel DSA priority-queue D2H store completed on %s "
                "via %s: %d chunk(s), %d batch(es), %d desc(s), dsa=%.2f ms, "
                "total=%.2f ms",
                job.device_str,
                job.wq_name,
                job.total_chunks,
                job.total_batches,
                job.total_descs,
                dsa_ms,
                total_ms,
            )
        if debug.ENABLED:
            logger.info(
                "layerwise-dsa[group 0] D2H: %d chunk(s), %d batch(es), "
                "%d desc(s), dsa=%.2f ms, total=%.2f ms (wq=%s, pq=True, ok=%s)",
                job.total_chunks,
                job.total_batches,
                job.total_descs,
                dsa_ms,
                total_ms,
                job.wq_name,
                job.succeeded,
            )

    def probe_frames(self, instance_id: int) -> None:
        """Publish a probe frame, which reaches the instance once its
        subscription is live."""
        self._publish_frame(instance_id, protocol.Frame(protocol.PROBE_CALL_ID, -1, []))

    def _publish_frame(self, instance_id: int, frame: protocol.Frame) -> None:
        frames = self._frames
        if frames is not None:
            frames.publish(instance_id, frame)

    def _retrieve_layerwise_priority_queue(
        self,
        request: protocol.RetrieveRequest,
        entry: Any,
    ) -> protocol.RetrieveResponse | None:
        instance_id = request.instance_id
        cache_context = entry.cache_context
        model_name = entry.model_name
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        with cache_context.dsa_lock:
            if cache_context.dsa_closed:
                return protocol.RetrieveResponse(b"", False, [], queued=False)
            backend = cache_context.dsa_backend
            if backend is None or not backend.active or backend.priority_queue is None:
                dsa_fail_fast(
                    f"dsa_priority_queue=True on {cache_context.device} but "
                    "DSA priority queue backend is not attached/active"
                )

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        obj_keys_per_obj_group = self._ctx.resolve_obj_keys(
            request.key, list(range(num_object_groups))
        )
        num_chunks = len(obj_keys_per_obj_group[0])
        blocks_per_chunk: list[int] = []
        for group_idx in range(
            cache_context.kv_layer_groups_manager.num_kernel_groups
        ):
            blocks_per_chunk.append(
                cache_context.calculate_num_blocks(self._ctx.chunk_size, group_idx)
            )

        underflow = False
        for group_idx in range(len(blocks_per_chunk)):
            if len(request.gpu_block_ids[group_idx]) < (
                num_chunks * blocks_per_chunk[group_idx]
            ):
                underflow = True
                break
        if underflow:
            logger.error(
                "RETRIEVE block ID underflow for request_id=%s: each group "
                "needs num_chunks * blocks_per_chunk block IDs for %d chunks "
                "(per-group blocks_per_chunk=%s); skipping the retrieve.",
                request.key.request_id,
                num_chunks,
                blocks_per_chunk,
            )
            return protocol.RetrieveResponse(b"", False, [], queued=False)

        attn_desc = cache_context.kv_layer_groups_manager.get_attn_desc()
        skipped_groups: set[int] = set()
        for group_idx in range(len(attn_desc.group_kinds)):
            if attn_desc.group_kinds[group_idx] == "aux":
                skipped_groups.add(group_idx)
        group_skips: list[int] = []
        for window in attn_desc.num_chunks_in_sw:
            if window < 0:
                group_skips.append(0)
            else:
                group_skips.append(max(0, num_chunks - window))

        expected_retained = 0
        retained_keys: list[Any] = []
        active_group_ids: list[int] = []
        for group_idx in range(num_object_groups):
            if group_idx in skipped_groups:
                continue
            active_group_ids.append(group_idx)
            skip = group_skips[group_idx]
            expected_retained += num_chunks - skip
            retained_keys.extend(obj_keys_per_obj_group[group_idx][skip:])

        if should_fallback_to_cuda_for_groups(
            cache_context, backend, active_group_ids, is_h2d=True
        ):
            return None

        read_owners = self._ctx.get_read_owners(request.key.request_id)
        read_completion = self._ctx.storage_manager.prepare_read_completion(
            retained_keys, read_owners
        )

        t_submit = time.monotonic()
        device_str = str(cache_context.device)
        transfer_key = next_transfer_key(request.key.request_id)

        submissions: list[_PreparedGroupSubmission] = []
        held_memory_objs: list[Any] = []
        covered_layers: set[int] = set()
        prefetched_count = 0
        total_bytes = 0
        total_batches = 0
        total_chunks = 0
        sort_p0_any = False
        fallback_to_cuda = False
        retrieve_failed = False

        try:
            for obj_group_id in range(num_object_groups):
                if obj_group_id in skipped_groups:
                    continue
                skip = group_skips[obj_group_id]
                in_window_keys = obj_keys_per_obj_group[obj_group_id][skip:]
                found_keys, window_objs = self._ctx.storage_manager.unsafe_read(
                    in_window_keys, l1_owners=read_owners
                )
                if not window_objs or found_keys != in_window_keys:
                    logger.error("Some keys not found during priority retrieve!")
                    retrieve_failed = True
                    break

                held_memory_objs.extend(window_objs)
                for mo in window_objs:
                    total_bytes += mo.get_size()
                prefetched_count += len(in_window_keys)

                memory_objs: list[Any] = [None] * skip
                memory_objs.extend(window_objs)
                prepared = prepare_dsa_object_group_transfer(
                    cache_context,
                    backend,
                    memory_objs,
                    object_group_id=obj_group_id,
                    skip_first_n_tokens=request.skip_first_n_tokens,
                    is_h2d=True,
                    block_ids_host=request.gpu_block_ids,
                )
                if prepared is None:
                    fallback_to_cuda = True
                    break
                if not prepared.chunk_host_ptrs:
                    continue

                priorities, sort_p0 = _select_batch_priorities(
                    cache_context, prepared.plan, request.async_load_layers
                )
                if sort_p0:
                    sort_p0_any = True
                sort_keys: list[int] = []
                batch_group_indices: list[list[int]] = []
                batch_local_layers: list[list[int]] = []
                reg_layer_indices: list[list[int]] = []
                for batch in prepared.plan.batches:
                    sort_keys.append(batch.min_depth)
                    batch_group_indices.append(batch.batch_group_indices)
                    batch_local_layers.append(batch.batch_local_layers)
                    reg_layer_indices.append(batch.reg_layer_indices)
                    for reg_idx in batch.reg_layer_indices:
                        covered_layers.add(reg_idx)

                submissions.append(
                    _PreparedGroupSubmission(
                        prepared=prepared,
                        priorities=priorities,
                        sort_keys=sort_keys,
                        batch_group_indices=batch_group_indices,
                        batch_local_layers=batch_local_layers,
                        reg_layer_indices=reg_layer_indices,
                    )
                )
                total_batches += len(prepared.plan.batches)
                total_chunks += len(prepared.chunk_host_ptrs)
        except Exception:
            logger.exception("Cannot prepare priority retrieve due to exception")
            retrieve_failed = True

        if fallback_to_cuda:
            held_memory_objs.clear()
            return None

        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_RETRIEVE_SUBMITTED,
                session_id=request.key.request_id,
                metadata={"device": device_str},
            )
        )
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_RETRIEVE_START,
                session_id=request.key.request_id,
                metadata={
                    "device": device_str,
                    "engine_id": instance_id,
                    "model_name": model_name,
                    "transfer_key": transfer_key,
                },
            )
        )

        if retrieve_failed or total_batches == 0:
            if retained_keys:
                self._ctx.storage_manager.finish_read_by_owner(read_completion)
            held_memory_objs.clear()
            ok = not retrieve_failed
            num_tokens = (
                num_chunks * self._ctx.chunk_size
                if ok and prefetched_count == expected_retained
                else 0
            )
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_RETRIEVE_END,
                    session_id=request.key.request_id,
                    metadata={
                        "retrieved_count": prefetched_count if ok else 0,
                        "device": device_str,
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "cache_salt": request.key.cache_salt,
                        "total_bytes": total_bytes if ok else 0,
                        "num_tokens": num_tokens,
                        "transfer_key": transfer_key,
                    },
                )
            )
            leaders = (
                [protocol.DSA_READY_LEADER] * cache_context.num_layers if ok else []
            )
            return protocol.RetrieveResponse(b"", ok, leaders, queued=False)

        uncovered_layers: list[int] = []
        for layer_idx in range(cache_context.num_layers):
            if layer_idx not in covered_layers:
                uncovered_layers.append(layer_idx)

        num_tokens = (
            num_chunks * self._ctx.chunk_size
            if prefetched_count == expected_retained
            else 0
        )
        job = _PriorityRetrieveJob(
            instance_id=instance_id,
            call_id=request.call_id,
            bundle_id=request.call_id + 1,
            backend=backend,
            device_str=device_str,
            model_name=model_name,
            request_id=request.key.request_id,
            cache_salt=request.key.cache_salt,
            transfer_key=transfer_key,
            wq_name=backend.wq_name,
            bar1_flush=backend.config.bar1_flush,
            async_load_layers=request.async_load_layers,
            sort_p0=sort_p0_any,
            submissions=submissions,
            remaining_batches=total_batches,
            total_batches=total_batches,
            total_chunks=total_chunks,
            retained_keys=retained_keys,
            read_completion=read_completion,
            held_memory_objs=held_memory_objs,
            retrieved_count=prefetched_count,
            total_bytes=total_bytes,
            num_tokens=num_tokens,
            uncovered_layers=uncovered_layers,
            t_submit=t_submit,
        )

        producer_event: object | None = None
        producer_ready = True
        if request.event_ipc_handle:
            with torch_dev.device(cache_context.device):
                producer_event = event_backend.import_event(
                    request.event_ipc_handle, cache_context.device
                )
                producer_ready = bool(event_backend.query_event(producer_event))

        self._mark_call_inflight(instance_id, request.call_id)
        if producer_ready or backend.event_gate is None:
            if not producer_ready and producer_event is not None:
                with torch_dev.device(cache_context.device):
                    event_backend.synchronize_event(
                        producer_event, cache_context.device
                    )
            self._submit_job_to_priority_queue(job, is_h2d=True, promoted=False)
        else:
            assert producer_event is not None
            backend.event_gate.enqueue(
                job=job,
                bundle_id=job.bundle_id,
                is_h2d=True,
                producer_event=producer_event,
                on_ready=lambda ready_job, promoted: self._submit_job_to_priority_queue(
                    ready_job, is_h2d=True, promoted=promoted
                ),
                on_cancel=self._cancel_retrieve_job,
            )

        return protocol.RetrieveResponse(b"", True, [], queued=True)

    def _cancel_retrieve_job(self, job: _PriorityRetrieveJob) -> None:
        job.succeeded = False
        self._finalize_retrieve_job(job)

    def _cancel_store_job(self, job: _PriorityStoreJob) -> None:
        job.succeeded = False
        self._finalize_store_job(job)

    def _store_layerwise_priority_queue(
        self,
        request: protocol.StoreRequest,
        entry: Any,
    ) -> protocol.StoreResponse | None:
        instance_id = request.instance_id
        cache_context = entry.cache_context
        model_name = entry.model_name
        event_backend = entry.event_backend
        if event_backend is None:
            raise RuntimeError("Registered cache context has no event backend")

        with cache_context.dsa_lock:
            if cache_context.dsa_closed:
                return protocol.StoreResponse(b"", False, queued=False)
            backend = cache_context.dsa_backend
            if backend is None or not backend.active or backend.priority_queue is None:
                dsa_fail_fast(
                    f"dsa_priority_queue=True on {cache_context.device} but "
                    "DSA priority queue backend is not attached/active"
                )

        num_object_groups = cache_context.kv_layer_groups_manager.num_object_groups
        obj_keys_per_obj_group = self._ctx.resolve_obj_keys(
            request.key, list(range(num_object_groups))
        )
        num_chunks = len(obj_keys_per_obj_group[0])
        blocks_per_chunk: list[int] = []
        for group_idx in range(
            cache_context.kv_layer_groups_manager.num_kernel_groups
        ):
            blocks_per_chunk.append(
                cache_context.calculate_num_blocks(self._ctx.chunk_size, group_idx)
            )

        for group_idx in range(len(blocks_per_chunk)):
            if len(request.gpu_block_ids[group_idx]) < (
                num_chunks * blocks_per_chunk[group_idx]
            ):
                logger.warning(
                    "STORE block ID underflow for request_id=%s: each group "
                    "needs num_chunks * blocks_per_chunk block IDs for %d chunks "
                    "(per-group blocks_per_chunk=%s); skipping the store.",
                    request.key.request_id,
                    num_chunks,
                    blocks_per_chunk,
                )
                return protocol.StoreResponse(b"", False, queued=False)

        skipped_chunks = all_null_chunk_masks(
            request.gpu_block_ids,
            cache_context.kv_layer_groups_manager.object_groups,
            blocks_per_chunk,
            num_chunks,
            self._ctx.null_block_id,
        )

        if should_fallback_to_cuda_for_groups(
            cache_context, backend, list(range(num_object_groups)), is_h2d=False
        ):
            return None

        t_submit = time.monotonic()
        device_str = str(cache_context.device)
        transfer_key = next_transfer_key(request.key.request_id)

        all_dict: dict[Any, Any] = {}
        held_memory_objs: list[Any] = []
        submissions: list[_PreparedGroupSubmission] = []
        total_bytes = 0
        total_batches = 0
        total_chunks = 0
        fallback_to_cuda = False
        store_failed = False

        try:
            for obj_group_id in range(num_object_groups):
                obj_keys = obj_keys_per_obj_group[obj_group_id]
                skip_mask = skipped_chunks[obj_group_id]
                keys_to_reserve: list[Any] = []
                for idx in range(len(obj_keys)):
                    if not skip_mask[idx]:
                        keys_to_reserve.append(obj_keys[idx])
                layout_desc = get_layout_desc(
                    cache_context,
                    self._ctx.chunk_size,
                    object_group_id=obj_group_id,
                )
                reserved_dict = self._ctx.storage_manager.reserve_write(
                    keys_to_reserve, layout_desc
                )
                all_dict.update(reserved_dict)
                if reserved_dict:
                    first_obj = next(iter(reserved_dict.values()))
                    total_bytes += first_obj.get_size() * len(reserved_dict)
                    held_memory_objs.extend(reserved_dict.values())

                memory_objs: list[Any] = []
                for obj_key in obj_keys:
                    memory_objs.append(reserved_dict.get(obj_key))

                prepared = prepare_dsa_object_group_transfer(
                    cache_context,
                    backend,
                    memory_objs,
                    object_group_id=obj_group_id,
                    skip_first_n_tokens=0,
                    is_h2d=False,
                    block_ids_host=request.gpu_block_ids,
                )
                if prepared is None:
                    fallback_to_cuda = True
                    break
                if not prepared.chunk_host_ptrs:
                    continue

                batch_count = len(prepared.plan.batches)
                priorities = [_dsa.PRIORITY_P3] * batch_count
                sort_keys: list[int] = []
                batch_group_indices: list[list[int]] = []
                batch_local_layers: list[list[int]] = []
                reg_layer_indices: list[list[int]] = []
                for batch in prepared.plan.batches:
                    sort_keys.append(batch.min_depth)
                    batch_group_indices.append(batch.batch_group_indices)
                    batch_local_layers.append(batch.batch_local_layers)
                    reg_layer_indices.append(batch.reg_layer_indices)

                submissions.append(
                    _PreparedGroupSubmission(
                        prepared=prepared,
                        priorities=priorities,
                        sort_keys=sort_keys,
                        batch_group_indices=batch_group_indices,
                        batch_local_layers=batch_local_layers,
                        reg_layer_indices=reg_layer_indices,
                    )
                )
                total_batches += batch_count
                total_chunks += len(prepared.chunk_host_ptrs)
        except Exception:
            logger.exception("Cannot prepare priority store due to exception")
            store_failed = True

        if fallback_to_cuda:
            held_memory_objs.clear()
            return None

        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_STORE_SUBMITTED,
                session_id=request.key.request_id,
                metadata={"device": device_str},
            )
        )
        if request.key.worker_id == 0 and self._ctx.event_bus.has_subscribers(
            EventType.MP_TOKENS
        ):
            self._publish_token_bindings(request.key, obj_keys_per_obj_group[0])
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_STORE_START,
                session_id=request.key.request_id,
                metadata={
                    "device": device_str,
                    "engine_id": instance_id,
                    "model_name": model_name,
                    "transfer_key": transfer_key,
                },
            )
        )

        if store_failed or total_batches == 0:
            held_memory_objs.clear()
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_STORE_END,
                    session_id=request.key.request_id,
                    metadata={
                        "stored_count": 0,
                        "device": device_str,
                        "engine_id": instance_id,
                        "model_name": model_name,
                        "total_bytes": 0,
                        "num_tokens": 0,
                        "transfer_key": transfer_key,
                    },
                )
            )
            return protocol.StoreResponse(b"", not store_failed, queued=False)

        l1_owners = l1_owners_of(all_dict)
        job = _PriorityStoreJob(
            instance_id=instance_id,
            call_id=request.call_id,
            bundle_id=request.call_id + 1,
            backend=backend,
            device_str=device_str,
            model_name=model_name,
            request_id=request.key.request_id,
            transfer_key=transfer_key,
            wq_name=backend.wq_name,
            submissions=submissions,
            remaining_batches=total_batches,
            total_batches=total_batches,
            total_chunks=total_chunks,
            l1_owners=l1_owners,
            held_memory_objs=held_memory_objs,
            stored_count=len(all_dict),
            total_bytes=total_bytes,
            num_tokens=num_chunks * self._ctx.chunk_size,
            t_submit=t_submit,
        )

        producer_event: object | None = None
        producer_ready = True
        if request.event_ipc_handle:
            with torch_dev.device(cache_context.device):
                producer_event = event_backend.import_event(
                    request.event_ipc_handle, cache_context.device
                )
                producer_ready = bool(event_backend.query_event(producer_event))

        self._mark_call_inflight(instance_id, request.call_id)
        if producer_ready or backend.event_gate is None:
            if not producer_ready and producer_event is not None:
                with torch_dev.device(cache_context.device):
                    event_backend.synchronize_event(
                        producer_event, cache_context.device
                    )
            self._submit_job_to_priority_queue(job, is_h2d=False, promoted=False)
        else:
            assert producer_event is not None
            backend.event_gate.enqueue(
                job=job,
                bundle_id=job.bundle_id,
                is_h2d=False,
                producer_event=producer_event,
                on_ready=lambda ready_job, promoted: self._submit_job_to_priority_queue(
                    ready_job, is_h2d=False, promoted=promoted
                ),
                on_cancel=self._cancel_store_job,
            )

        return protocol.StoreResponse(b"", True, queued=True)

    def store_layerwise(self, request: protocol.StoreRequest) -> protocol.StoreResponse:
        instance_id = request.instance_id
        entry = self.get_and_touch_context_entry(instance_id)
        if entry is None:
            logger.warning(
                "Rejecting layerwise.store for unregistered GPU instance ID %d",
                instance_id,
            )
            return protocol.StoreResponse(b"", False, queued=False)

        if self.dsa_priority_queue_enabled:
            queued_response = self._store_layerwise_priority_queue(request, entry)
            if queued_response is not None:
                return queued_response

        handle, succeeded = super().store(
            request.key,
            instance_id,
            request.gpu_block_ids,
            request.event_ipc_handle,
        )
        return protocol.StoreResponse(handle, succeeded, queued=False)

    def retrieve_layerwise(
        self, request: protocol.RetrieveRequest
    ) -> protocol.RetrieveResponse:
        """Run LMCache's retrieve, signalling each layer batch as it lands.

        Each batch's leader pool event is recorded on the transfer stream
        right after the batch, and a frame is published once the batch's
        object group is enqueued. Layers no batch covered
        (aux groups, or a failure midway) are signalled once the retrieve
        returns, so a worker never waits on an event this call left stale.
        """
        instance_id = request.instance_id
        entry = self.get_and_touch_context_entry(instance_id)
        with self._layerwise_lock:
            pool = self._event_pools.get(instance_id)
        if entry is None or pool is None:
            logger.error(
                "Rejecting layerwise.retrieve for GPU instance ID %d: not "
                "registered, or layerwise.register_events was not called.",
                instance_id,
            )
            return protocol.RetrieveResponse(b"", False, [])

        if self.dsa_priority_queue_enabled:
            queued_response = self._retrieve_layerwise_priority_queue(request, entry)
            if queued_response is not None:
                return queued_response

        cache_context = entry.cache_context
        signal = _RetrieveSignal(
            pool,
            cache_context.stream,
            cache_context.num_layers,
            lambda leader, layers: self._publish_frame(
                instance_id, protocol.Frame(request.call_id, leader, layers)
            ),
        )
        self._tls.signal = signal
        try:
            handle, succeeded = super().retrieve(
                request.key,
                instance_id,
                request.gpu_block_ids,
                request.event_ipc_handle,
                request.skip_first_n_tokens,
            )
        finally:
            self._tls.signal = None

        leaders = signal.leaders
        uncovered: list[int] = []
        for idx in range(len(leaders)):
            if leaders[idx] == -1:
                uncovered.append(idx)
        if uncovered:
            with torch_dev.device(cache_context.device):
                signal(uncovered)
        return protocol.RetrieveResponse(handle, succeeded, leaders)


class LayerwiseServerModule(DiscoverableModule):
    """Serves the ``layerwise.*`` methods on a :class:`LayerwiseTransferModule`.

    Args:
        transfer: The server's transfer module.
    """

    module_name = "layerwise_server"
    module_dependencies = (LayerwiseTransferModule,)

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> "LayerwiseServerModule":
        """Build on the server's layer-wise transfer module."""
        return cls(build_ctx.require(LayerwiseTransferModule))

    def __init__(self, transfer: LayerwiseTransferModule) -> None:
        self._transfer = transfer

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._transfer.context

    def report_status(self) -> dict[str, Any]:
        """Return the layer batch size."""
        return {
            "layer_batch": self._transfer.layer_batch,
            "dsa_enabled": self._transfer.dsa_enabled,
            "dsa_priority_queue": self._transfer.dsa_priority_queue_enabled,
        }

    def close(self) -> None:
        """Nothing to release; the transfer module owns the state."""

    @server_module_handler(protocol.SET_MODEL_DEPTHS)
    def set_model_depths(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.SetModelDepthsRequest)
        self._transfer.set_model_depths(request.instance_id, request.depths)
        return b""

    @server_module_handler(protocol.REGISTER_EVENTS)
    def register_events(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.InstanceRequest)
        return protocol.encode(self._transfer.register_events(request.instance_id))

    @server_module_handler(protocol.REGISTER_DSA_BAR, requires_client_affinity=True)
    def register_dsa_bar(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.RegisterDsaBarRequest)
        return protocol.encode(self._transfer.register_dsa_bar(request))

    @server_module_handler(protocol.PROBE_FRAMES)
    def probe_frames(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.InstanceRequest)
        self._transfer.probe_frames(request.instance_id)
        return b""

    @server_module_handler(protocol.RETRIEVE, requires_client_affinity=True)
    def retrieve(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.RetrieveRequest)
        return protocol.encode(self._transfer.retrieve_layerwise(request))

    @server_module_handler(protocol.STORE, requires_client_affinity=True)
    def store(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.StoreRequest)
        return protocol.encode(self._transfer.store_layerwise(request))

    @server_module_handler(protocol.PROMOTE_BUNDLES)
    def promote_bundles(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.PromoteBundlesRequest)
        return protocol.encode(
            self._transfer.promote_bundles(request.instance_id, request.call_ids)
        )

    @server_module_handler(protocol.QUERY_CALL_STATUS)
    def query_call_status(self, payload: bytes) -> bytes:
        request = protocol.decode(payload, protocol.QueryCallStatusRequest)
        return protocol.encode(
            self._transfer.query_call_status(request.instance_id, request.call_ids)
        )
