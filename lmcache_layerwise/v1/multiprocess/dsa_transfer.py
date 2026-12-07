# SPDX-License-Identifier: Apache-2.0
"""Control-plane and data-plane helpers for cross-process Intel DSA transfers."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable, Mapping
import ctypes
import itertools
import os
import threading
import time
import traceback

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import recalculate_blocks_to_skip
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
import lmcache.lmcache_native as lmcache_native
from lmcache_layerwise import _dsa, debug
from lmcache_layerwise.v1.multiprocess import protocol
from lmcache_layerwise.v1.multiprocess.dsa_fd_channel import (
    DsaFdChannelClient,
    DsaFdChannelServer,
)
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import (
    DsaWqManager,
    dsa_fail_fast,
    pin_current_thread_to_numa,
)
from lmcache_layerwise.v1.multiprocess.layer_major_plan import kernel_group_depths

logger = init_logger(__name__)

_ENV_DSA_ENABLE = "LMCACHE_LAYERWISE_DSA_ENABLE"
_ENV_GDRDRV_DEV = "LMCACHE_LAYERWISE_GDRDRV_DEV"
_ENV_DSA_WQS = "LMCACHE_LAYERWISE_DSA_WQS"
_ENV_DSA_BAR1_FLUSH = "LMCACHE_LAYERWISE_DSA_BAR1_FLUSH"
_ENV_DSA_H2D_CROSSOVER_KB = "LMCACHE_LAYERWISE_DSA_H2D_CROSSOVER_KB"
_ENV_DSA_D2H_CROSSOVER_KB = "LMCACHE_LAYERWISE_DSA_D2H_CROSSOVER_KB"
_ENV_DSA_PIN_AFFINITY_THREADS = "LMCACHE_LAYERWISE_DSA_PIN_AFFINITY_THREADS"
_ENV_DSA_PRIORITY_QUEUE = "LMCACHE_LAYERWISE_DSA_PRIORITY_QUEUE"


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    lowered = raw.strip().lower()
    if lowered in ("1", "true", "yes", "on"):
        return True
    if lowered in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip(), 0)


def _read_bool_option(
    config: Mapping[str, Any], key: str, env_name: str, default: bool
) -> bool:
    if key in config:
        value = config[key]
        if not isinstance(value, bool):
            raise ValueError(f"{key} must be a boolean, got {value!r}")
        return value
    return _parse_bool_env(env_name, default)


def _read_str_option(
    config: Mapping[str, Any], key: str, env_name: str, default: str
) -> str:
    if key in config:
        value = config[key]
        if not isinstance(value, str):
            raise ValueError(f"{key} must be a string, got {value!r}")
        return value
    env_val = os.environ.get(env_name)
    if env_val is not None and env_val.strip():
        return env_val.strip()
    return default


def _read_non_neg_int_option(
    config: Mapping[str, Any], key: str, env_name: str, default: int
) -> int:
    if key in config:
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{key} must be an integer >= 0, got {value!r}")
        return value
    value = _parse_int_env(env_name, default)
    if value < 0:
        raise ValueError(f"{env_name} must be an integer >= 0, got {value!r}")
    return value


@dataclass(frozen=True)
class DsaConfig:
    enable: bool = False
    gdrdrv_dev: str = "/dev/gdrdrv_xproc"
    wqs: str = "auto"
    bar1_flush: bool = True
    h2d_crossover_kb: int = 0
    d2h_crossover_kb: int = 0
    pin_affinity_threads: bool = False
    priority_queue: bool = False


def parse_dsa_config(config: Mapping[str, Any]) -> DsaConfig:
    enable = _read_bool_option(config, "dsa_enable", _ENV_DSA_ENABLE, False)
    priority_queue = _read_bool_option(
        config, "dsa_priority_queue", _ENV_DSA_PRIORITY_QUEUE, False
    )
    if priority_queue and not enable:
        raise ValueError("dsa_priority_queue requires dsa_enable=True")
    return DsaConfig(
        enable=enable,
        gdrdrv_dev=_read_str_option(
            config, "gdrdrv_dev", _ENV_GDRDRV_DEV, "/dev/gdrdrv_xproc"
        ),
        wqs=_read_str_option(config, "dsa_wqs", _ENV_DSA_WQS, "auto"),
        bar1_flush=_read_bool_option(
            config, "dsa_bar1_flush", _ENV_DSA_BAR1_FLUSH, True
        ),
        h2d_crossover_kb=_read_non_neg_int_option(
            config, "dsa_h2d_crossover_kb", _ENV_DSA_H2D_CROSSOVER_KB, 0
        ),
        d2h_crossover_kb=_read_non_neg_int_option(
            config, "dsa_d2h_crossover_kb", _ENV_DSA_D2H_CROSSOVER_KB, 0
        ),
        pin_affinity_threads=_read_bool_option(
            config,
            "dsa_pin_affinity_threads",
            _ENV_DSA_PIN_AFFINITY_THREADS,
            False,
        ),
        priority_queue=priority_queue,
    )


@dataclass(frozen=True)
class DsaBarAllocation:
    bar_addr: int
    mapped_size: int


@dataclass(frozen=True)
class DsaLayerBatch:
    batch_group_indices: list[int]
    batch_local_layers: list[int]
    reg_layer_indices: list[int]
    depths: tuple[int, ...] = ()
    min_depth: int = 0


@dataclass(frozen=True)
class DsaObjectGroupPlan:
    object_group_id: int
    kernel_group_ids: list[int]
    blocks_per_chunk_by_kg: list[int]
    blocks_per_window_by_kg: list[int]
    geometries: list[Any]
    batches: list[DsaLayerBatch]
    min_block_bytes: int


@dataclass(frozen=True)
class PreparedDsaObjectGroup:
    plan: DsaObjectGroupPlan
    chunk_host_ptrs: list[int]
    chunk_nbytes: list[int]
    chunk_indices: list[int]
    group_block_ids: list[list[int]]
    chunk_skip_blocks: list[list[int]]
    bar1_flush: bool
    wq_name: str


@dataclass(frozen=True)
class _EventGateItem:
    job: Any
    bundle_id: int
    is_h2d: bool
    producer_event: object
    on_ready: Callable[[Any, bool], None]
    on_cancel: Callable[[Any], None]


class DsaEventGate:
    """Non-blocking CUDA producer-event waiter feeding a DsaPriorityQueue."""

    _H2D_POLL_S = 0.0001
    _D2H_POLL_S = 0.0005

    def __init__(
        self,
        device: Any,
        event_backend: Any,
        *,
        name: str = "dsa-event-gate",
    ) -> None:
        self._device = device
        self._event_backend = event_backend
        self._cond = threading.Condition()
        self._entries: list[_EventGateItem] = []
        self._promoted_bundles: set[int] = set()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name=name, daemon=True
        )
        self._thread.start()

    def enqueue(
        self,
        *,
        job: Any,
        bundle_id: int,
        is_h2d: bool,
        producer_event: object,
        on_ready: Callable[[Any, bool], None],
        on_cancel: Callable[[Any], None],
    ) -> None:
        item = _EventGateItem(
            job=job,
            bundle_id=bundle_id,
            is_h2d=is_h2d,
            producer_event=producer_event,
            on_ready=on_ready,
            on_cancel=on_cancel,
        )
        with self._cond:
            if self._closed:
                closed_now = True
            else:
                closed_now = False
                self._entries.append(item)
                self._cond.notify()
        if closed_now:
            item.on_cancel(item.job)

    def mark_promoted(self, bundle_ids: Sequence[int]) -> int:
        marked = 0
        if not bundle_ids:
            return marked
        target_ids = set(bundle_ids)
        with self._cond:
            for item in self._entries:
                if item.bundle_id in target_ids:
                    self._promoted_bundles.add(item.bundle_id)
                    marked += 1
        return marked

    def close(self) -> None:
        with self._cond:
            if self._closed:
                return
            self._closed = True
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join()

    def _run(self) -> None:
        cancelled: list[_EventGateItem] = []
        while True:
            with self._cond:
                while not self._closed and not self._entries:
                    self._cond.wait()
                if self._closed:
                    cancelled = list(self._entries)
                    self._entries.clear()
                    self._promoted_bundles.clear()
                    break
                snapshot = list(self._entries)

            ready_items: list[_EventGateItem] = []
            failed_items: list[_EventGateItem] = []
            with torch_dev.device(self._device):
                for item in snapshot:
                    try:
                        done = bool(
                            self._event_backend.query_event(item.producer_event)
                        )
                    except Exception:
                        logger.exception(
                            "Failed to query producer_event for bundle %d",
                            item.bundle_id,
                        )
                        failed_items.append(item)
                        continue
                    if done:
                        ready_items.append(item)

            if ready_items or failed_items:
                done_ids = set()
                for item in ready_items:
                    done_ids.add(id(item))
                for item in failed_items:
                    done_ids.add(id(item))
                promoted_by_item: dict[int, bool] = {}
                with self._cond:
                    kept: list[_EventGateItem] = []
                    for item in self._entries:
                        if id(item) in done_ids:
                            promoted_by_item[id(item)] = (
                                item.bundle_id in self._promoted_bundles
                            )
                            self._promoted_bundles.discard(item.bundle_id)
                        else:
                            kept.append(item)
                    self._entries = kept

                for item in failed_items:
                    try:
                        item.on_cancel(item.job)
                    except Exception:
                        logger.exception("Error cancelling gated DSA job")

                for item in ready_items:
                    promoted = promoted_by_item.get(id(item), False)
                    try:
                        item.on_ready(item.job, promoted)
                    except Exception:
                        logger.exception("Error dispatching gated DSA job")
                        try:
                            item.on_cancel(item.job)
                        except Exception:
                            logger.exception("Error cancelling failed DSA job")
                continue

            has_h2d = False
            for item in snapshot:
                if item.is_h2d:
                    has_h2d = True
                    break
            poll_s = self._H2D_POLL_S if has_h2d else self._D2H_POLL_S
            with self._cond:
                if not self._closed and len(self._entries) == len(snapshot):
                    self._cond.wait(poll_s)

        for item in cancelled:
            try:
                item.on_cancel(item.job)
            except Exception:
                logger.exception("Error cancelling DSA job during gate close")


class DsaBackend:
    """Server-side per-instance BAR1 mappings and dedicated Intel DSA queue."""

    def __init__(
        self,
        *,
        config: DsaConfig,
        wq_name: str,
        queue_ctx: Any,
        allocations: list[DsaBarAllocation],
        layer_bar_addrs: list[int],
        layer_bar_ends: list[int],
        layer_alloc_indices: list[int],
        release_wq: Callable[[str], None],
        numa_node: int | None = None,
    ) -> None:
        self.config = config
        self.wq_name = wq_name
        self.queue_ctx = queue_ctx
        self.allocations = allocations
        self.layer_bar_addrs = layer_bar_addrs
        self.layer_bar_ends = layer_bar_ends
        self.layer_alloc_indices = layer_alloc_indices
        self.numa_node = numa_node
        self.pinned_tids: set[int] = set()
        self.group_plans: dict[int, DsaObjectGroupPlan] = {}
        self.logged_first_d2h = False
        self.logged_first_h2d = False
        self.active = True
        self.priority_queue: Any = None
        self.event_gate: DsaEventGate | None = None
        self.notifier_thread: threading.Thread | None = None
        self.tasks_lock = threading.Lock()
        self.pending_tasks: dict[int, Any] = {}
        self._task_id_counter = itertools.count(1)
        self._release_wq = release_wq
        self._closed = False

    def next_task_ids(self, count: int) -> list[int]:
        ids: list[int] = []
        with self.tasks_lock:
            for _ in range(count):
                ids.append(next(self._task_id_counter))
        return ids

    def register_pending_tasks(self, entries: Sequence[tuple[int, Any]]) -> None:
        with self.tasks_lock:
            for task_id, ref in entries:
                self.pending_tasks[task_id] = ref

    def pop_pending_task(self, task_id: int) -> Any:
        with self.tasks_lock:
            return self.pending_tasks.pop(task_id, None)

    def stop_priority_runtime(self) -> None:
        gate = self.event_gate
        self.event_gate = None
        if gate is not None:
            gate.close()

        pq = self.priority_queue
        self.priority_queue = None
        if pq is not None:
            pq.shutdown()

        notifier = self.notifier_thread
        self.notifier_thread = None
        if notifier is not None and notifier.is_alive():
            if notifier is not threading.current_thread():
                notifier.join()

    def close_resources_locked(self) -> tuple[str, Callable[[str], None]] | None:
        if self._closed:
            return None
        self.active = False
        self._closed = True
        self.group_plans.clear()
        with self.tasks_lock:
            self.pending_tasks.clear()
        if self.queue_ctx is not None:
            self.queue_ctx.close()
            self.queue_ctx = None
        for alloc in self.allocations:
            _dsa.server_munmap_export(alloc.bar_addr, alloc.mapped_size)
        self.allocations.clear()
        self.layer_bar_addrs.clear()
        self.layer_bar_ends.clear()
        self.layer_alloc_indices.clear()
        return self.wq_name, self._release_wq


@dataclass
class WorkerDsaState:
    gdr_fd: int
    mr_handles: list[int]
    wq_name: str = ""
    num_allocs: int = 0
    closed: bool = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.gdr_fd >= 0:
            for handle in self.mr_handles:
                _dsa.worker_unpin(self.gdr_fd, handle)
            self.mr_handles.clear()
            _dsa.worker_close_device(self.gdr_fd)
            self.gdr_fd = -1


def set_cuda_sync_memops(device_ptr: int) -> None:
    from cuda.bindings import driver as cuda_driver

    flag = ctypes.c_int(1)
    result = cuda_driver.cuPointerSetAttribute(
        ctypes.addressof(flag),
        cuda_driver.CUpointer_attribute.CU_POINTER_ATTRIBUTE_SYNC_MEMOPS,
        device_ptr,
    )
    err = int(result[0])
    if err != 0:
        dsa_fail_fast(
            f"cuPointerSetAttribute(CU_POINTER_ATTRIBUTE_SYNC_MEMOPS=1) "
            f"failed for ptr=0x{device_ptr:x}: rc={err}"
        )


def _tensor_storage_span_bytes(tensor: torch.Tensor) -> int:
    if tensor.numel() == 0:
        return 0
    max_elem_offset = 0
    shape = tensor.shape
    strides = tensor.stride()
    for dim_idx in range(len(shape)):
        max_elem_offset += (shape[dim_idx] - 1) * strides[dim_idx]
    return (max_elem_offset + 1) * tensor.element_size()


def worker_export_and_register_dsa_bar(
    *,
    kv_caches: dict[str, torch.Tensor],
    instance_id: int,
    gdrdrv_dev: str,
    fd_socket_path: str,
    mq_timeout: float,
    affinity_call: Callable[[str, Any, float], bytes],
) -> WorkerDsaState:
    env_dev = os.environ.get(_ENV_GDRDRV_DEV)
    dev_path = env_dev.strip() if env_dev and env_dev.strip() else gdrdrv_dev
    if not fd_socket_path:
        dsa_fail_fast(
            f"Server enabled DSA for instance {instance_id} but returned empty "
            "dsa_fd_socket_path"
        )
    if not kv_caches:
        dsa_fail_fast(
            f"Cannot export DSA BAR1 for instance {instance_id}: kv_caches is empty"
        )

    gdr_fd = _dsa.worker_open_device(dev_path)
    mr_handles: list[int] = []
    export_ids: list[bytes] = []
    export_fds: list[int] = []
    alloc_aligned_vas: list[int] = []
    alloc_mapped_sizes: list[int] = []
    alloc_by_key: dict[tuple[int, int], int] = {}

    layer_alloc_indices: list[int] = []
    layer_bar_offsets: list[int] = []
    layer_nbytes: list[int] = []

    try:
        for layer_idx, tensor in enumerate(kv_caches.values()):
            storage = tensor.untyped_storage()
            storage_ptr = int(storage.data_ptr())
            storage_nbytes = int(storage.nbytes())
            if storage_ptr == 0 or storage_nbytes <= 0:
                dsa_fail_fast(
                    f"Invalid storage for layer {layer_idx}: "
                    f"ptr=0x{storage_ptr:x}, nbytes={storage_nbytes}"
                )
            storage_key = (storage_ptr, storage_nbytes)
            alloc_idx = alloc_by_key.get(storage_key)
            if alloc_idx is None:
                set_cuda_sync_memops(storage_ptr)
                mr_handle, export_fd, aligned_va, mapped_size = _dsa.worker_pin_export(
                    gdr_fd, storage_ptr, storage_nbytes
                )
                alloc_idx = len(mr_handles)
                alloc_by_key[storage_key] = alloc_idx
                mr_handles.append(mr_handle)
                export_ids.append(os.urandom(16))
                export_fds.append(export_fd)
                alloc_aligned_vas.append(aligned_va)
                alloc_mapped_sizes.append(mapped_size)

            aligned_va = alloc_aligned_vas[alloc_idx]
            mapped_size = alloc_mapped_sizes[alloc_idx]
            tensor_ptr = int(tensor.data_ptr())
            bar_offset = tensor_ptr - aligned_va
            span_bytes = _tensor_storage_span_bytes(tensor)
            if bar_offset < 0 or span_bytes <= 0 or bar_offset + span_bytes > mapped_size:
                dsa_fail_fast(
                    f"Layer {layer_idx} BAR1 offset out of bounds: "
                    f"tensor_ptr=0x{tensor_ptr:x} aligned_va=0x{aligned_va:x} "
                    f"offset={bar_offset} span={span_bytes} mapped_size={mapped_size}"
                )
            layer_alloc_indices.append(alloc_idx)
            layer_bar_offsets.append(bar_offset)
            layer_nbytes.append(span_bytes)

        with DsaFdChannelClient(fd_socket_path, timeout=mq_timeout) as fd_client:
            for idx in range(len(export_fds)):
                fd_to_send = export_fds[idx]
                export_fds[idx] = -1
                try:
                    fd_client.send(export_ids[idx], fd_to_send)
                finally:
                    os.close(fd_to_send)

            request = protocol.RegisterDsaBarRequest(
                instance_id=instance_id,
                export_ids=export_ids,
                alloc_mapped_sizes=alloc_mapped_sizes,
                layer_alloc_indices=layer_alloc_indices,
                layer_bar_offsets=layer_bar_offsets,
                layer_nbytes=layer_nbytes,
            )
            payload = affinity_call(protocol.REGISTER_DSA_BAR, request, mq_timeout)
            response = protocol.decode(payload, protocol.RegisterDsaBarResponse)
            if not response.enabled:
                dsa_fail_fast(
                    f"Server returned RegisterDsaBarResponse(enabled=False) "
                    f"for instance {instance_id}"
                )
            logger.info(
                "Registered DSA BAR1 for instance %d: %d unique alloc(s), "
                "%d layer(s), server WQ=%s",
                instance_id,
                response.num_allocs,
                len(layer_alloc_indices),
                response.wq_name,
            )
            return WorkerDsaState(
                gdr_fd=gdr_fd,
                mr_handles=mr_handles,
                wq_name=response.wq_name,
                num_allocs=response.num_allocs,
            )
    except BaseException as exc:
        for fd_left in export_fds:
            if fd_left >= 0:
                os.close(fd_left)
        dsa_fail_fast(
            f"Worker DSA BAR1 export/registration failed for instance "
            f"{instance_id}: {exc}\n{traceback.format_exc()}"
        )


def _required_layer_span_bytes(engine_kv_format_int: int, shape_desc: Any) -> int:
    elem = int(shape_desc.element_size)
    tight = int(shape_desc.bs) * int(shape_desc.nh) * int(shape_desc.hs) * elem
    block_stride_elems = int(shape_desc.block_stride_elems)
    blk = block_stride_elems * elem if block_stride_elems > 0 else tight
    kv_size = int(shape_desc.kv_size)
    nb = int(shape_desc.nb)

    if engine_kv_format_int in (1, 6, 15):
        kv_stride = nb * blk
        block_stride = blk
        per_plane_layer = False
    elif engine_kv_format_int in (2, 7, 19):
        kv_stride = blk
        block_stride = kv_size * blk
        per_plane_layer = False
    elif engine_kv_format_int in (3, 5, 10, 11, 12, 13, 18):
        kv_stride = 0
        block_stride = blk
        per_plane_layer = False
    elif engine_kv_format_int in (4, 9):
        kv_stride = 0
        block_stride = blk
        per_plane_layer = True
    else:
        dsa_fail_fast(
            f"Unsupported EngineKVFormat={engine_kv_format_int} for Intel DSA"
        )

    max_kv_offset = 0 if per_plane_layer else (kv_size - 1) * kv_stride
    return max_kv_offset + (nb - 1) * block_stride + tight


def _verify_layer_bar_geometry(
    cache_context: Any,
    alloc_mapped_sizes: list[int],
    layer_alloc_indices: list[int],
    layer_bar_offsets: list[int],
    layer_nbytes: list[int],
) -> None:
    num_layers = int(cache_context.num_layers)
    if (
        len(layer_alloc_indices) != num_layers
        or len(layer_bar_offsets) != num_layers
        or len(layer_nbytes) != num_layers
    ):
        dsa_fail_fast(
            f"DSA BAR1 layer count mismatch: num_layers={num_layers}, "
            f"alloc_indices={len(layer_alloc_indices)}, "
            f"bar_offsets={len(layer_bar_offsets)}, nbytes={len(layer_nbytes)}"
        )

    num_allocs = len(alloc_mapped_sizes)
    for layer_idx in range(num_layers):
        alloc_idx = layer_alloc_indices[layer_idx]
        bar_offset = layer_bar_offsets[layer_idx]
        nbytes = layer_nbytes[layer_idx]
        if alloc_idx < 0 or alloc_idx >= num_allocs:
            dsa_fail_fast(
                f"Layer {layer_idx} alloc_idx={alloc_idx} out of range [0, {num_allocs})"
            )
        mapped_size = alloc_mapped_sizes[alloc_idx]
        if bar_offset < 0 or nbytes <= 0 or bar_offset + nbytes > mapped_size:
            dsa_fail_fast(
                f"Layer {layer_idx} BAR1 range invalid: offset={bar_offset} "
                f"nbytes={nbytes} mapped_size={mapped_size}"
            )

    kv_groups_manager = cache_context.kv_layer_groups_manager
    for kg_idx in range(kv_groups_manager.num_kernel_groups):
        group = kv_groups_manager.kernel_groups[kg_idx]
        engine_kv_format = cache_context.get_engine_kv_format(kg_idx)
        fmt_int = int(engine_kv_format)
        shape_desc = cache_context.get_shape_desc(kg_idx)
        if not _dsa.is_format_supported(fmt_int, int(shape_desc.nh)):
            dsa_fail_fast(
                f"Kernel group {kg_idx} format={engine_kv_format} "
                f"(nh={shape_desc.nh}) is not supported by Intel DSA"
            )
        required_span = _required_layer_span_bytes(fmt_int, shape_desc)
        server_ptrs = cache_context.get_kernel_group_kv_pointer_list(kg_idx)
        layer_indices = list(group.layer_indices)
        if len(server_ptrs) != len(layer_indices):
            dsa_fail_fast(
                f"Kernel group {kg_idx} server_ptrs count {len(server_ptrs)} != "
                f"layer_indices count {len(layer_indices)} (format={engine_kv_format})"
            )

        anchor_by_alloc: dict[int, tuple[int, int]] = {}
        for local_idx in range(len(layer_indices)):
            reg_idx = layer_indices[local_idx]
            alloc_idx = layer_alloc_indices[reg_idx]
            bar_offset = layer_bar_offsets[reg_idx]
            nbytes = layer_nbytes[reg_idx]
            mapped_size = alloc_mapped_sizes[alloc_idx]
            if nbytes < required_span:
                dsa_fail_fast(
                    f"Kernel group {kg_idx} layer {reg_idx} nbytes={nbytes} < "
                    f"required_span={required_span}"
                )
            if bar_offset + required_span > mapped_size:
                dsa_fail_fast(
                    f"Kernel group {kg_idx} layer {reg_idx} offset+required_span="
                    f"{bar_offset + required_span} > mapped_size={mapped_size}"
                )
            anchor = anchor_by_alloc.get(alloc_idx)
            if anchor is None:
                anchor_by_alloc[alloc_idx] = (local_idx, reg_idx)
            else:
                anchor_local, anchor_reg = anchor
                worker_delta = bar_offset - layer_bar_offsets[anchor_reg]
                server_delta = int(server_ptrs[local_idx]) - int(
                    server_ptrs[anchor_local]
                )
                if worker_delta != server_delta:
                    dsa_fail_fast(
                        f"Pointer delta mismatch in kernel group {kg_idx} "
                        f"(alloc {alloc_idx}, anchor layer {anchor_reg} vs layer "
                        f"{reg_idx}): worker_delta={worker_delta} != "
                        f"server_delta={server_delta}"
                    )


def server_attach_dsa_bar(
    *,
    cache_context: Any,
    request: protocol.RegisterDsaBarRequest,
    fd_server: DsaFdChannelServer,
    wq_manager: DsaWqManager,
    dsa_config: DsaConfig,
    on_backend_created: Callable[[DsaBackend], None] | None = None,
) -> protocol.RegisterDsaBarResponse:
    if (
        not request.export_ids
        or len(request.export_ids) != len(request.alloc_mapped_sizes)
    ):
        dsa_fail_fast(
            f"Invalid RegisterDsaBarRequest for instance {request.instance_id}: "
            f"export_ids={len(request.export_ids)} "
            f"alloc_mapped_sizes={len(request.alloc_mapped_sizes)}"
        )

    _verify_layer_bar_geometry(
        cache_context,
        request.alloc_mapped_sizes,
        request.layer_alloc_indices,
        request.layer_bar_offsets,
        request.layer_nbytes,
    )

    allocations: list[DsaBarAllocation] = []
    for idx in range(len(request.export_ids)):
        mapped_size = request.alloc_mapped_sizes[idx]
        try:
            export_fd = fd_server.take(request.export_ids[idx])
        except BaseException as exc:
            dsa_fail_fast(
                f"Failed to claim export_fd[{idx}] for instance "
                f"{request.instance_id}: {exc}"
            )
        try:
            bar_addr = _dsa.server_mmap_export(export_fd, mapped_size)
        finally:
            os.close(export_fd)
        allocations.append(DsaBarAllocation(bar_addr=bar_addr, mapped_size=mapped_size))

    layer_bar_addrs: list[int] = []
    layer_bar_ends: list[int] = []
    for layer_idx in range(len(request.layer_alloc_indices)):
        alloc_idx = request.layer_alloc_indices[layer_idx]
        alloc = allocations[alloc_idx]
        bar_start = alloc.bar_addr + request.layer_bar_offsets[layer_idx]
        bar_end = bar_start + request.layer_nbytes[layer_idx]
        layer_bar_addrs.append(bar_start)
        layer_bar_ends.append(bar_end)

    cache_context.release_dsa_backend()
    device_index = int(cache_context.device.index)
    numa_node: int | None = None
    if dsa_config.pin_affinity_threads:
        numa_node = wq_manager.resolve_gpu_numa(device_index)
    wq_name, queue_ctx = wq_manager.acquire(device_index)
    backend = DsaBackend(
        config=dsa_config,
        wq_name=wq_name,
        queue_ctx=queue_ctx,
        allocations=allocations,
        layer_bar_addrs=layer_bar_addrs,
        layer_bar_ends=layer_bar_ends,
        layer_alloc_indices=list(request.layer_alloc_indices),
        release_wq=wq_manager.release,
        numa_node=numa_node,
    )
    if dsa_config.pin_affinity_threads:
        _pin_current_affinity_thread(backend, device_index)
    if on_backend_created is not None:
        on_backend_created(backend)
    cache_context.attach_dsa_backend(backend)
    logger.info(
        "Attached DSA BAR1 backend for instance %d (cuda:%d, wq=%s, "
        "%d alloc(s), %d layer(s), pin_affinity_threads=%s, priority_queue=%s)",
        request.instance_id,
        device_index,
        wq_name,
        len(allocations),
        len(layer_bar_addrs),
        dsa_config.pin_affinity_threads,
        dsa_config.priority_queue,
    )
    return protocol.RegisterDsaBarResponse(
        enabled=True,
        wq_name=wq_name,
        num_allocs=len(allocations),
    )


def _pin_current_affinity_thread(backend: DsaBackend, device_index: int) -> None:
    tid = threading.get_native_id()
    if tid in backend.pinned_tids:
        return
    if backend.numa_node is None:
        dsa_fail_fast(
            f"pin_affinity_threads=True on cuda:{device_index} but numa_node is None"
        )
    try:
        pinned_cpus = pin_current_thread_to_numa(backend.numa_node)
    except BaseException as exc:
        dsa_fail_fast(
            f"Failed to pin affinity thread {threading.current_thread().name} "
            f"(tid={tid}) for cuda:{device_index} to NUMA {backend.numa_node}: {exc}"
        )
    backend.pinned_tids.add(tid)
    logger.info(
        "Pinned affinity thread %s (tid=%d) for cuda:%d to NUMA %d (%d CPUs)",
        threading.current_thread().name,
        tid,
        device_index,
        backend.numa_node,
        len(pinned_cpus),
    )


def _num_objects_to_skip(
    cache_context: Any,
    object_group_id: int,
    num_objects: int,
    is_h2d: bool,
) -> int:
    attn_desc = cache_context.kv_layer_groups_manager.get_attn_desc()
    if not is_h2d or attn_desc.is_full_attention(object_group_id):
        return 0
    return max(0, num_objects - attn_desc.num_chunks_in_sw[object_group_id])


def _blocks_per_chunk_and_window(
    cache_context: Any, kernel_group_id: int
) -> tuple[int, int]:
    chunk_size = cache_context.lmcache_tokens_per_chunk
    tokens_per_window = min(
        chunk_size,
        cache_context.kv_layer_groups_manager.get_subchunk_sw_size_tokens(
            kernel_group_id
        ),
    )
    return (
        cache_context.calculate_num_blocks(chunk_size, kernel_group_id),
        cache_context.calculate_num_blocks(tokens_per_window, kernel_group_id),
    )


def build_dsa_object_group_plan(
    cache_context: Any,
    object_group_id: int,
    backend: DsaBackend,
) -> DsaObjectGroupPlan:
    kv_groups_manager = cache_context.kv_layer_groups_manager
    object_group = kv_groups_manager.object_groups[object_group_id]
    kernel_group_ids = list(object_group.kernel_group_indices)
    if not kernel_group_ids:
        dsa_fail_fast(f"Object group {object_group_id} has no kernel groups")

    blocks_per_chunk_by_kg: list[int] = []
    blocks_per_window_by_kg: list[int] = []
    geometries: list[Any] = []
    depths_by_kg: list[list[int]] = []
    reg_indices_by_kg: list[list[int]] = []
    min_block_bytes: int | None = None

    for kg_id in kernel_group_ids:
        group = kv_groups_manager.kernel_groups[kg_id]
        engine_kv_format = cache_context.get_engine_kv_format(kg_id)
        fmt_int = int(engine_kv_format)
        shape_desc = cache_context.get_shape_desc(kg_id)
        if not _dsa.is_format_supported(fmt_int, int(shape_desc.nh)):
            dsa_fail_fast(
                f"Object group {object_group_id} kernel group {kg_id} format="
                f"{engine_kv_format} (nh={shape_desc.nh}) is unsupported by Intel DSA"
            )

        bpc, bpw = _blocks_per_chunk_and_window(cache_context, kg_id)
        slots_per_chunk = int(cache_context.get_slots_per_chunk_in_sw(kg_id))
        layer_indices = list(group.layer_indices)
        layer_bar_addrs: list[int] = []
        layer_bar_ends: list[int] = []
        layer_offsets: list[int] = []
        for local_idx in range(len(layer_indices)):
            reg_idx = layer_indices[local_idx]
            layer_bar_addrs.append(backend.layer_bar_addrs[reg_idx])
            layer_bar_ends.append(backend.layer_bar_ends[reg_idx])
            layer_offsets.append(
                int(
                    cache_context.get_layer_offset_in_object(
                        object_group_id, kg_id, local_idx
                    )
                )
            )

        geo = _dsa.DsaGroupGeometry(
            fmt_int,
            int(shape_desc.kv_size),
            int(group.num_layers),
            int(shape_desc.nb),
            int(shape_desc.bs),
            int(shape_desc.nh),
            int(shape_desc.hs),
            int(shape_desc.element_size),
            int(shape_desc.block_stride_elems),
            slots_per_chunk,
            bpw,
            layer_bar_addrs,
            layer_bar_ends,
            layer_offsets,
        )
        geo_block_bytes = int(geo.block_bytes)
        if min_block_bytes is None or geo_block_bytes < min_block_bytes:
            min_block_bytes = geo_block_bytes

        blocks_per_chunk_by_kg.append(bpc)
        blocks_per_window_by_kg.append(bpw)
        geometries.append(geo)
        reg_indices_by_kg.append(layer_indices)
        depths_by_kg.append(
            kernel_group_depths(kv_groups_manager, kg_id, cache_context.model_depths)
        )

    assert min_block_bytes is not None
    entries: list[tuple[int, int, int]] = []
    for kg_pos in range(len(kernel_group_ids)):
        kg_depths = depths_by_kg[kg_pos]
        for local_idx in range(len(kg_depths)):
            entries.append((kg_depths[local_idx], kg_pos, local_idx))
    entries.sort()

    layer_batch = int(cache_context.layer_batch)
    batches: list[DsaLayerBatch] = []
    batch_start = 0
    while batch_start < len(entries):
        batch_end = batch_start
        seen_depths: set[int] = set()
        while batch_end < len(entries):
            depth = entries[batch_end][0]
            if depth not in seen_depths and len(seen_depths) == layer_batch:
                break
            seen_depths.add(depth)
            batch_end += 1

        batch_group_indices: list[int] = []
        batch_local_layers: list[int] = []
        reg_layer_indices: list[int] = []
        for idx in range(batch_start, batch_end):
            _depth, kg_pos, local_idx = entries[idx]
            batch_group_indices.append(kg_pos)
            batch_local_layers.append(local_idx)
            reg_layer_indices.append(reg_indices_by_kg[kg_pos][local_idx])
        sorted_batch_depths = tuple(sorted(seen_depths))
        batches.append(
            DsaLayerBatch(
                batch_group_indices=batch_group_indices,
                batch_local_layers=batch_local_layers,
                reg_layer_indices=reg_layer_indices,
                depths=sorted_batch_depths,
                min_depth=sorted_batch_depths[0],
            )
        )
        batch_start = batch_end

    return DsaObjectGroupPlan(
        object_group_id=object_group_id,
        kernel_group_ids=kernel_group_ids,
        blocks_per_chunk_by_kg=blocks_per_chunk_by_kg,
        blocks_per_window_by_kg=blocks_per_window_by_kg,
        geometries=geometries,
        batches=batches,
        min_block_bytes=min_block_bytes,
    )


def _should_use_crossover_fallback(
    plan: DsaObjectGroupPlan, config: DsaConfig, is_h2d: bool
) -> bool:
    crossover_kb = config.h2d_crossover_kb if is_h2d else config.d2h_crossover_kb
    if crossover_kb <= 0:
        return False
    return plan.min_block_bytes >= crossover_kb * 1024


def _collect_transfer_chunks(
    cache_context: Any,
    plan: DsaObjectGroupPlan,
    memory_objs: Sequence[MemoryObj | None],
    skip_first_n_tokens: int,
    is_h2d: bool,
) -> tuple[list[int], list[int], list[int], list[list[int]]]:
    chunk_size = int(cache_context.lmcache_tokens_per_chunk)
    skip_objs = _num_objects_to_skip(
        cache_context, plan.object_group_id, len(memory_objs), is_h2d
    )

    chunk_host_ptrs: list[int] = []
    chunk_nbytes: list[int] = []
    chunk_indices: list[int] = []
    chunk_skip_blocks: list[list[int]] = []

    for chunk_idx in range(skip_objs, len(memory_objs)):
        mo = memory_objs[chunk_idx]
        if isinstance(mo, GDSMemoryObject):
            dsa_fail_fast(
                f"GDSMemoryObject at chunk {chunk_idx} in object group "
                f"{plan.object_group_id} is unsupported by Intel DSA"
            )
        if mo is None:
            if is_h2d:
                dsa_fail_fast(
                    f"MemoryObj is None at chunk {chunk_idx} during Intel DSA H2D "
                    f"(object group {plan.object_group_id})"
                )
            continue
        if mo.raw_tensor is None:
            dsa_fail_fast(
                f"MemoryObj.raw_tensor is None at chunk {chunk_idx} "
                f"(object group {plan.object_group_id})"
            )

        chunk_start_token = chunk_idx * chunk_size
        chunk_end_token = chunk_start_token + chunk_size
        effective_start = max(chunk_start_token, skip_first_n_tokens)
        if effective_start >= chunk_end_token:
            continue

        skip_tokens_in_chunk = effective_start - chunk_start_token
        per_group_skips: list[int] = []
        for kg_pos in range(len(plan.kernel_group_ids)):
            kg_id = plan.kernel_group_ids[kg_pos]
            orig_skip = cache_context.calculate_num_blocks(
                skip_tokens_in_chunk, kg_id
            )
            per_group_skips.append(
                recalculate_blocks_to_skip(
                    plan.blocks_per_chunk_by_kg[kg_pos],
                    plan.blocks_per_window_by_kg[kg_pos],
                    orig_skip,
                )
            )
        chunk_host_ptrs.append(int(mo.data_ptr))
        chunk_nbytes.append(int(mo.get_size()))
        chunk_indices.append(chunk_idx)
        chunk_skip_blocks.append(per_group_skips)

    return chunk_host_ptrs, chunk_nbytes, chunk_indices, chunk_skip_blocks


def _synchronize_producer_event(cache_context: Any) -> float:
    producer_event = cache_context.consume_pending_producer_event()
    if producer_event is None:
        return 0.0
    t0 = time.monotonic()
    event_backend = get_event_ipc_backend(cache_context.device)
    event_backend.synchronize_event(producer_event, cache_context.device)
    return time.monotonic() - t0


def should_fallback_to_cuda_for_groups(
    cache_context: Any,
    backend: DsaBackend,
    object_group_ids: Sequence[int],
    is_h2d: bool,
) -> bool:
    with cache_context.dsa_lock:
        if (
            cache_context.dsa_closed
            or cache_context.dsa_backend is not backend
            or not backend.active
        ):
            raise RuntimeError("GPULayerwiseCacheContext was closed during DSA check")
        for obj_group_id in object_group_ids:
            plan = backend.group_plans.get(obj_group_id)
            if plan is None:
                plan = build_dsa_object_group_plan(cache_context, obj_group_id, backend)
                backend.group_plans[obj_group_id] = plan
            if _should_use_crossover_fallback(plan, backend.config, is_h2d):
                return True
    return False


def prepare_dsa_object_group_transfer(
    cache_context: Any,
    backend: DsaBackend,
    memory_objs: Sequence[MemoryObj | None],
    *,
    object_group_id: int,
    skip_first_n_tokens: int,
    is_h2d: bool,
    block_ids_host: Sequence[Sequence[int]],
) -> PreparedDsaObjectGroup | None:
    with cache_context.dsa_lock:
        if (
            cache_context.dsa_closed
            or cache_context.dsa_backend is not backend
            or not backend.active
        ):
            raise RuntimeError("GPULayerwiseCacheContext was closed during DSA prepare")
        if backend.config.pin_affinity_threads:
            _pin_current_affinity_thread(backend, int(cache_context.device.index))
        plan = backend.group_plans.get(object_group_id)
        if plan is None:
            plan = build_dsa_object_group_plan(cache_context, object_group_id, backend)
            backend.group_plans[object_group_id] = plan
        if _should_use_crossover_fallback(plan, backend.config, is_h2d):
            return None
        bar1_flush = backend.config.bar1_flush
        wq_name = backend.wq_name

    if not block_ids_host:
        dsa_fail_fast(
            f"Intel DSA transfer requires non-empty block_ids_host "
            f"(object_group_id={object_group_id}, is_h2d={is_h2d})"
        )

    group_block_ids: list[list[int]] = []
    for kg_id in plan.kernel_group_ids:
        if kg_id >= len(block_ids_host):
            dsa_fail_fast(
                f"block_ids_host length {len(block_ids_host)} missing kernel "
                f"group {kg_id}"
            )
        group_block_ids.append(list(block_ids_host[kg_id]))

    chunk_host_ptrs, chunk_nbytes, chunk_indices, chunk_skip_blocks = (
        _collect_transfer_chunks(
            cache_context, plan, memory_objs, skip_first_n_tokens, is_h2d
        )
    )
    return PreparedDsaObjectGroup(
        plan=plan,
        chunk_host_ptrs=chunk_host_ptrs,
        chunk_nbytes=chunk_nbytes,
        chunk_indices=chunk_indices,
        group_block_ids=group_block_ids,
        chunk_skip_blocks=chunk_skip_blocks,
        bar1_flush=bar1_flush,
        wq_name=wq_name,
    )


def execute_dsa_object_group_transfer(
    cache_context: Any,
    memory_objs: Sequence[MemoryObj | None],
    *,
    object_group_id: int,
    skip_first_n_tokens: int,
    direction: lmcache_native.TransferDirection,
    block_ids_host: Sequence[Sequence[int]],
    signal: Any,
) -> bool:
    is_h2d = direction == lmcache_native.TransferDirection.H2D

    with cache_context.dsa_lock:
        if cache_context.dsa_closed:
            raise RuntimeError("GPULayerwiseCacheContext was closed during DSA transfer")
        backend = cache_context.dsa_backend
        if backend is None or not backend.active:
            dsa_fail_fast(
                f"dsa_enable=True on {cache_context.device} but DSA BAR1 backend "
                f"is not attached/active (object_group_id={object_group_id})"
            )
        if backend.config.pin_affinity_threads:
            _pin_current_affinity_thread(backend, int(cache_context.device.index))
        plan = backend.group_plans.get(object_group_id)
        if plan is None:
            plan = build_dsa_object_group_plan(cache_context, object_group_id, backend)
            backend.group_plans[object_group_id] = plan
        if _should_use_crossover_fallback(plan, backend.config, is_h2d):
            return False
        bar1_flush = backend.config.bar1_flush
        wq_name = backend.wq_name

    if not block_ids_host:
        dsa_fail_fast(
            f"Intel DSA transfer requires non-empty block_ids_host "
            f"(object_group_id={object_group_id}, direction={direction})"
        )

    group_block_ids: list[list[int]] = []
    for kg_id in plan.kernel_group_ids:
        if kg_id >= len(block_ids_host):
            dsa_fail_fast(
                f"block_ids_host length {len(block_ids_host)} missing kernel "
                f"group {kg_id}"
            )
        group_block_ids.append(list(block_ids_host[kg_id]))

    chunk_host_ptrs, chunk_nbytes, chunk_indices, chunk_skip_blocks = (
        _collect_transfer_chunks(
            cache_context, plan, memory_objs, skip_first_n_tokens, is_h2d
        )
    )
    if not chunk_host_ptrs:
        return True

    if is_h2d:
        if signal is None or not hasattr(signal, "mark_dsa_ready"):
            dsa_fail_fast(
                f"Intel DSA H2D requires a LayerSignal with mark_dsa_ready "
                f"(object_group_id={object_group_id}, signal={signal!r})"
            )

    t_start = time.monotonic()
    sync_s = _synchronize_producer_event(cache_context)

    if not is_h2d:
        with cache_context.dsa_lock:
            if (
                cache_context.dsa_closed
                or cache_context.dsa_backend is not backend
                or not backend.active
            ):
                raise RuntimeError(
                    "GPULayerwiseCacheContext was closed before DSA D2H submit"
                )
            t_dsa0 = time.monotonic()
            total_descs = int(
                _dsa.execute_dsa_layer_major_d2h(
                    backend.queue_ctx,
                    plan.geometries,
                    chunk_host_ptrs,
                    chunk_nbytes,
                    chunk_indices,
                    group_block_ids,
                    chunk_skip_blocks,
                )
            )
            dsa_s = time.monotonic() - t_dsa0

        total_s = time.monotonic() - t_start
        if not backend.logged_first_d2h:
            backend.logged_first_d2h = True
            logger.info(
                "First Intel DSA D2H store completed on %s via %s: "
                "%d chunk(s), %d desc(s), sync=%.2f ms, dsa=%.2f ms",
                cache_context.device,
                wq_name,
                len(chunk_host_ptrs),
                total_descs,
                sync_s * 1e3,
                dsa_s * 1e3,
            )
        if debug.ENABLED:
            logger.info(
                "layerwise-dsa[group %d] D2H: %d chunk(s), %d desc(s), "
                "sync=%.2f ms, dsa=%.2f ms, total=%.2f ms (wq=%s)",
                object_group_id,
                len(chunk_host_ptrs),
                total_descs,
                sync_s * 1e3,
                dsa_s * 1e3,
                total_s * 1e3,
                wq_name,
            )
        return True

    total_descs = 0
    dsa_total_s = 0.0
    gap_count = 0
    gap_total_s = 0.0
    gap_max_s = 0.0
    t_prev_after = 0.0

    for batch_idx in range(len(plan.batches)):
        batch = plan.batches[batch_idx]
        t_before = time.monotonic()
        if batch_idx > 0:
            gap_s = t_before - t_prev_after
            gap_count += 1
            gap_total_s += gap_s
            if gap_s > gap_max_s:
                gap_max_s = gap_s

        with cache_context.dsa_lock:
            if (
                cache_context.dsa_closed
                or cache_context.dsa_backend is not backend
                or not backend.active
            ):
                raise RuntimeError(
                    "GPULayerwiseCacheContext was closed during DSA H2D batches"
                )
            descs = int(
                _dsa.execute_dsa_layer_batch_h2d(
                    backend.queue_ctx,
                    plan.geometries,
                    batch.batch_group_indices,
                    batch.batch_local_layers,
                    chunk_host_ptrs,
                    chunk_nbytes,
                    chunk_indices,
                    group_block_ids,
                    chunk_skip_blocks,
                    bar1_flush,
                )
            )
        t_after = time.monotonic()
        dsa_total_s += t_after - t_before
        total_descs += descs
        t_prev_after = t_after

        signal.mark_dsa_ready(batch.reg_layer_indices)

    total_s = time.monotonic() - t_start
    if not backend.logged_first_h2d:
        backend.logged_first_h2d = True
        logger.info(
            "First Intel DSA H2D layerwise retrieve completed on %s via %s: "
            "%d chunk(s), %d batch(es), %d desc(s), sync=%.2f ms, dsa=%.2f ms, "
            "flush=%s",
            cache_context.device,
            wq_name,
            len(chunk_host_ptrs),
            len(plan.batches),
            total_descs,
            sync_s * 1e3,
            dsa_total_s * 1e3,
            bar1_flush,
        )
    if debug.ENABLED:
        logger.info(
            "layerwise-dsa[group %d] H2D: %d chunk(s), %d batch(es), %d desc(s), "
            "sync=%.2f ms, dsa=%.2f ms, total=%.2f ms, "
            "inter-batch-python-gap: count=%d sum=%.3f ms max=%.3f ms "
            "(wq=%s, flush=%s)",
            object_group_id,
            len(chunk_host_ptrs),
            len(plan.batches),
            total_descs,
            sync_s * 1e3,
            dsa_total_s * 1e3,
            total_s * 1e3,
            gap_count,
            gap_total_s * 1e3,
            gap_max_s * 1e3,
            wq_name,
            bar1_flush,
        )
    return True
