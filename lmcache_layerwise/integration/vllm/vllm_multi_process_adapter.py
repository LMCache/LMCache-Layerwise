# SPDX-License-Identifier: Apache-2.0
"""Worker adapter for the layer-wise KV retrieve.

LMCache's worker adapter with a :class:`LayerwiseTransferContext`, a
per-layer wait for vLLM, and no retrieve completion reports (the connector
loads synchronously).
"""

# Standard
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any
import re

# First Party
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPWorkerAdapter,
    LoadStoreOp,
    _IpcEvent,
)
from lmcache.logging import init_logger
from lmcache.v1.client.worker_transfer import TransferContext
from lmcache.v1.mp_observability.errors import LMCacheTimeoutError
from lmcache.v1.platform.fd_channel import fd_channel_path_for_url

# First Party
from lmcache_layerwise import debug
from lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer import (
    LayerwiseRetrieveFuture,
    LayerwiseTransferContext,
)

logger = init_logger(__name__)

# The model depth in vLLM layer names such as "model.layers.5.self_attn.attn".
_LAYER_RE = re.compile(r"model\.layers\.(\d+)")


def model_depths(layer_names: Iterable[str]) -> list[int]:
    """Model depth of each KV cache, from its vLLM layer name.

    Args:
        layer_names: Names of the KV caches, in registration order.

    Raises:
        RuntimeError: If a name has no model depth. vLLM waits per layer
            name, so such a cache could not be ordered against the compute
            that reads it.
    """
    names = list(layer_names)
    depths: list[int] = []
    unmatched: list[str] = []
    for name in names:
        match = _LAYER_RE.search(name)
        if match is None:
            unmatched.append(name)
        else:
            depths.append(int(match.group(1)))
    if unmatched:
        raise RuntimeError(
            "Layer-wise KV loading is not supported for this model: "
            f"{len(unmatched)} of {len(names)} KV cache name(s) do not match "
            f"{_LAYER_RE.pattern!r}, e.g. {unmatched[:3]}. Use LMCache's "
            "LMCacheMPConnector instead."
        )
    return depths


def _log_kv_cache_layout(kv_caches: dict, depths: list[int]) -> None:
    """Log each KV cache's registration index and model depth, and which
    caches share one allocation (``LMCACHE_LAYERWISE_DEBUG``).

    The server orders each object, and so each signalled batch, by model
    depth; a depth whose caches are spread over the registration order costs
    more copy launches, not more waiting.
    """
    logger.info(
        "Layer-wise KV caches in registration order (name@depth), %d: %s",
        len(kv_caches),
        [f"{name}@{depth}" for name, depth in zip(kv_caches, depths, strict=True)],
    )
    pools: dict[int, list[str]] = {}
    for name, cache in kv_caches.items():
        try:
            data_ptr = cache.untyped_storage().data_ptr()
        except AttributeError:
            data_ptr = -1
        pools.setdefault(data_ptr, []).append(name)
    logger.info(
        "Layer-wise KV caches occupy %d allocation(s): %s",
        len(pools),
        [f"{len(names)} cache(s), e.g. {names[:2]}" for names in pools.values()],
    )


def server_host(server_url: str) -> str:
    """The host a request server URL reaches, which also serves the frame
    channel; loopback for URLs without one, such as ``ipc://``."""
    scheme, sep, target = server_url.strip().partition("://")
    if not sep:
        scheme, target = "tcp", scheme
    if scheme.lower() not in ("tcp", "grpc"):
        return "127.0.0.1"
    return target.rsplit(":", 1)[0] or "127.0.0.1"


@dataclass(frozen=True)
class _EarlyRetrieveEntry:
    """In-flight retrieve eligible for early promotion after leading layers."""

    future: LayerwiseRetrieveFuture
    block_ids: list[int]
    async_load_layers: int
    wait_indices: tuple[int, ...]


class LMCacheLayerwiseMPWorkerAdapter(LMCacheMPWorkerAdapter):
    """Worker adapter that loads KV cache one layer batch at a time."""

    def __init__(self, server_url: str, *args: Any, **kwargs: Any) -> None:
        self._frames_host = server_host(server_url)
        self._async_retrieve_req_ids: set[str] = set()
        self._pending_early_futures: dict[str, _EarlyRetrieveEntry] = {}
        self._early_promoted_futures: dict[str, _EarlyRetrieveEntry] = {}
        self._active_promoted_futures: dict[str, _EarlyRetrieveEntry] = {}
        self._draining_promoted_futures: dict[str, _EarlyRetrieveEntry] = {}
        self._deferred_engine_finished_req_ids: set[str] = set()
        self._sorted_depths: list[int] | None = None
        super().__init__(server_url, *args, **kwargs)

    # Set once vLLM calls wait_for_layer_load() for a known layer. Until then
    # each retrieve is waited for in full before it is handed back, so KV is
    # never read in flight by a model whose attention does not call it.
    _gate_verified: bool = False
    _drain_warned: bool = False

    # Model depth -> registration indices of its KV caches. A signalled
    # batch covers whole depths of one object group only; with separate
    # object groups a depth spans several, each signalled on its own.
    _depth_wait_idx: dict[int, list[int]] | None = None

    def _async_req_ids(self) -> set[str]:
        req_ids = self.__dict__.get("_async_retrieve_req_ids")
        if req_ids is None:
            req_ids = set()
            self._async_retrieve_req_ids = req_ids
        return req_ids

    def _pending_early_map(self) -> dict[str, _EarlyRetrieveEntry]:
        entries = self.__dict__.get("_pending_early_futures")
        if entries is None:
            entries = {}
            self._pending_early_futures = entries
        return entries

    def _early_promoted_map(self) -> dict[str, _EarlyRetrieveEntry]:
        entries = self.__dict__.get("_early_promoted_futures")
        if entries is None:
            entries = {}
            self._early_promoted_futures = entries
        return entries

    def _active_promoted_map(self) -> dict[str, _EarlyRetrieveEntry]:
        entries = self.__dict__.get("_active_promoted_futures")
        if entries is None:
            entries = {}
            self._active_promoted_futures = entries
        return entries

    def _draining_promoted_map(self) -> dict[str, _EarlyRetrieveEntry]:
        entries = self.__dict__.get("_draining_promoted_futures")
        if entries is None:
            entries = {}
            self._draining_promoted_futures = entries
        return entries

    def _deferred_engine_finished_set(self) -> set[str]:
        req_ids = self.__dict__.get("_deferred_engine_finished_req_ids")
        if req_ids is None:
            req_ids = set()
            self._deferred_engine_finished_req_ids = req_ids
        return req_ids

    def _failed_req_ids_set(self) -> set[str]:
        req_ids = self.__dict__.get("_failed_request_ids")
        if req_ids is None:
            req_ids = set()
            self._failed_request_ids = req_ids
        return req_ids

    def _returned_finished_set(self) -> set[str]:
        req_ids = self.__dict__.get("_returned_finished")
        if req_ids is None:
            req_ids = set()
            self._returned_finished = req_ids
        return req_ids

    def _is_server_healthy(self) -> bool:
        health_event = self.__dict__.get("_health_event")
        if health_event is None:
            return True
        return bool(health_event.is_set())

    def _first_n_layer_wait_indices(self, async_load_layers: int) -> tuple[int, ...]:
        if self._depth_wait_idx is None:
            raise RuntimeError("KV caches must be registered before early promotion")
        sorted_depths = self.__dict__.get("_sorted_depths")
        if sorted_depths is None:
            sorted_depths = sorted(self._depth_wait_idx)
            self._sorted_depths = sorted_depths
        if not 1 <= async_load_layers < len(sorted_depths):
            raise ValueError(
                f"async_load_layers must be in [1, {len(sorted_depths)}), "
                f"got {async_load_layers}"
            )
        wait_indices: list[int] = []
        for depth_index in range(async_load_layers):
            depth = sorted_depths[depth_index]
            wait_indices.extend(self._depth_wait_idx[depth])
        return tuple(wait_indices)

    def _drain_stale_draining_entry(self, request_id: str) -> None:
        stale_entry = self._draining_promoted_map().pop(request_id, None)
        if stale_entry is not None:
            stale_entry.future.wait()
            self.retrieve_events.pop(request_id, None)

    def _filter_async_finished_retrieves(
        self, finished_retrieves: set[str] | None
    ) -> set[str] | None:
        if not finished_retrieves:
            return None
        async_req_ids = self._async_req_ids()
        async_finished: set[str] = set()
        for request_id in finished_retrieves:
            if request_id in async_req_ids:
                async_req_ids.discard(request_id)
                async_finished.add(request_id)
        if not async_finished:
            return None
        return async_finished

    def _reap_completed_early_entry(
        self, request_id: str, entry: _EarlyRetrieveEntry
    ) -> None:
        self.retrieve_events.pop(request_id, None)
        succeeded = entry.future.result(timeout=60)
        if not succeeded:
            self.error_block_ids.update(entry.block_ids)
            self._failed_req_ids_set().add(request_id)
            logger.error(
                "Something went wrong when processing the early-promoted "
                "retrieve request for request_id=%s, result=%s",
                request_id,
                succeeded,
            )

    def _retire_active_promoted_to_draining(self) -> None:
        active_promoted = self._active_promoted_map()
        if not active_promoted:
            return
        draining_promoted = self._draining_promoted_map()
        for request_id, entry in active_promoted.items():
            draining_promoted[request_id] = entry
        active_promoted.clear()

    def _drain_early_buckets_unhealthy(self) -> set[str]:
        early_finished_recving: set[str] = set()
        pending_early = self._pending_early_map()
        failed_req_ids = self._failed_req_ids_set()
        for request_id, entry in pending_early.items():
            early_finished_recving.add(request_id)
            self.error_block_ids.update(entry.block_ids)
            failed_req_ids.add(request_id)
            self.retrieve_events.pop(request_id, None)
        pending_early.clear()

        for bucket in (
            self._early_promoted_map(),
            self._active_promoted_map(),
            self._draining_promoted_map(),
        ):
            for request_id, entry in bucket.items():
                self.error_block_ids.update(entry.block_ids)
                failed_req_ids.add(request_id)
                self.retrieve_events.pop(request_id, None)
            bucket.clear()
        return early_finished_recving

    def _poll_early_buckets_healthy(
        self, deferred_engine_finished: set[str]
    ) -> set[str]:
        self._retire_active_promoted_to_draining()

        early_finished_recving: set[str] = set()
        pending_early = self._pending_early_map()
        early_promoted = self._early_promoted_map()
        draining_promoted = self._draining_promoted_map()

        for request_id in list(pending_early):
            entry = pending_early[request_id]
            if entry.future.query():
                pending_early.pop(request_id)
                self._reap_completed_early_entry(request_id, entry)
                if request_id not in deferred_engine_finished:
                    early_finished_recving.add(request_id)
                continue
            if request_id in deferred_engine_finished:
                continue
            if entry.future.is_layers_ready(entry.wait_indices):
                pending_early.pop(request_id)
                early_promoted[request_id] = entry
                early_finished_recving.add(request_id)
                if debug.ENABLED:
                    logger.info(
                        "layerwise-early-promote: req=%s layers=%d",
                        request_id,
                        entry.async_load_layers,
                    )

        for request_id in list(early_promoted):
            entry = early_promoted[request_id]
            if entry.future.query():
                early_promoted.pop(request_id)
                self._reap_completed_early_entry(request_id, entry)

        for request_id in list(draining_promoted):
            entry = draining_promoted[request_id]
            if entry.future.query():
                draining_promoted.pop(request_id)
                self._reap_completed_early_entry(request_id, entry)

        return early_finished_recving

    def _create_transfer_context(self, kv_caches: dict) -> TransferContext:
        """Build a layer-wise transfer context.

        A previous context (re-registration after a server restart) is
        closed, which stops its frame reader.

        Raises:
            RuntimeError: If a KV cache name has no model depth.
        """
        depths = model_depths(kv_caches)
        if debug.ENABLED:
            _log_kv_cache_layout(kv_caches, depths)
        wait_map: dict[int, list[int]] = {}
        for idx, depth in enumerate(depths):
            wait_map.setdefault(depth, []).append(idx)
        self._depth_wait_idx = wait_map
        self._sorted_depths = sorted(wait_map)
        previous = self.transfer_ctx
        if isinstance(previous, LayerwiseTransferContext):
            previous.close()
        return LayerwiseTransferContext(
            self.instance_id,
            self.req_client,
            model_depths=depths,
            frames_host=self._frames_host,
            fd_channel_path=fd_channel_path_for_url(self._server_url),
        )

    def activate_promoted_requests(self, scheduled_req_ids: set[str]) -> list[str]:
        """Move scheduled early-promoted retrieves into the active layer-wait
        bucket before the forward pass."""
        activated: list[str] = []
        if not scheduled_req_ids:
            return activated
        early_promoted = self._early_promoted_map()
        if not early_promoted:
            return activated
        active_promoted = self._active_promoted_map()
        promote_call_ids: list[int] = []
        for request_id in list(early_promoted):
            if request_id not in scheduled_req_ids:
                continue
            if request_id in active_promoted:
                raise RuntimeError(
                    f"Duplicate promoted retrieve for request_id={request_id}"
                )
            entry = early_promoted.pop(request_id)
            active_promoted[request_id] = entry
            activated.append(request_id)
            call_id = getattr(entry.future, "call_id", None)
            if call_id is not None and not entry.future.query():
                promote_call_ids.append(call_id)
        if promote_call_ids and isinstance(
            self.transfer_ctx, LayerwiseTransferContext
        ):
            self.transfer_ctx.promote_bundles(promote_call_ids)
        return activated

    def get_finished(
        self, finished_req_ids_from_engine: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        """Report finished stores and completed asynchronous retrieves."""
        deferred = self._deferred_engine_finished_set()

        if not self._is_server_healthy():
            early_recving = self._drain_early_buckets_unhealthy()
            engine_finished = set(finished_req_ids_from_engine)
            engine_finished.update(deferred)
            deferred.clear()
            finished_stores, base_retrieves = super().get_finished(engine_finished)
            async_retrieves = self._filter_async_finished_retrieves(base_retrieves)
            combined_retrieves: set[str] = set()
            if async_retrieves:
                combined_retrieves.update(async_retrieves)
            combined_retrieves.update(early_recving)
            if finished_stores and combined_retrieves:
                finished_stores = finished_stores - combined_retrieves
            return finished_stores, (combined_retrieves or None)

        pending_early = self._pending_early_map()
        early_promoted = self._early_promoted_map()
        active_promoted = self._active_promoted_map()
        draining_promoted = self._draining_promoted_map()
        async_req_ids = self._async_req_ids()

        ready_engine_finished: set[str] = set()
        for request_id in finished_req_ids_from_engine:
            if (
                request_id in pending_early
                or request_id in early_promoted
                or request_id in active_promoted
                or request_id in draining_promoted
            ):
                deferred.add(request_id)
            elif request_id in self.retrieve_futures:
                future = self.retrieve_futures[request_id][0]
                if request_id in async_req_ids or not future.query():
                    deferred.add(request_id)
                else:
                    ready_engine_finished.add(request_id)
            else:
                ready_engine_finished.add(request_id)

        early_recving = self._poll_early_buckets_healthy(deferred)

        for request_id in list(deferred):
            if (
                request_id in pending_early
                or request_id in early_promoted
                or request_id in active_promoted
                or request_id in draining_promoted
            ):
                continue
            if request_id in self.retrieve_futures:
                future = self.retrieve_futures[request_id][0]
                if request_id in async_req_ids or not future.query():
                    continue
            deferred.discard(request_id)
            ready_engine_finished.add(request_id)

        finished_stores, base_retrieves = super().get_finished(ready_engine_finished)
        async_retrieves = self._filter_async_finished_retrieves(base_retrieves)
        if async_retrieves:
            returned_finished = self._returned_finished_set()
            for request_id in async_retrieves:
                if request_id in deferred:
                    deferred.discard(request_id)
                    returned_finished.add(request_id)

        combined_retrieves = set()
        if async_retrieves:
            combined_retrieves.update(async_retrieves)
        combined_retrieves.update(early_recving)
        if finished_stores and combined_retrieves:
            finished_stores = finished_stores - combined_retrieves
        return finished_stores, (combined_retrieves or None)

    def get_finished_with_lazy_offload(
        self,
    ) -> tuple[set[str] | None, set[str] | None]:
        """As :meth:`get_finished`, for lazy offload."""
        if not self._is_server_healthy():
            early_recving = self._drain_early_buckets_unhealthy()
        else:
            early_recving = self._poll_early_buckets_healthy(set())

        finished_stores, base_retrieves = super().get_finished_with_lazy_offload()
        async_retrieves = self._filter_async_finished_retrieves(base_retrieves)
        combined_retrieves: set[str] = set()
        if async_retrieves:
            combined_retrieves.update(async_retrieves)
        combined_retrieves.update(early_recving)
        return finished_stores, (combined_retrieves or None)

    def _submit_retrieve_with_layers(
        self,
        request_id: str,
        op: LoadStoreOp,
        event: _IpcEvent | None,
        cache_salt: str,
        request_configs: dict[str, Any] | None,
        async_load_layers: int,
    ) -> None:
        if isinstance(self.transfer_ctx, LayerwiseTransferContext):
            with self.transfer_ctx.retrieve_layers_scope(async_load_layers):
                super().submit_retrieve_request(
                    request_id, op, event, cache_salt, request_configs
                )
        else:
            super().submit_retrieve_request(
                request_id, op, event, cache_salt, request_configs
            )

    def submit_retrieve_request(
        self,
        request_id: str,
        op: LoadStoreOp,
        event: _IpcEvent | None,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
    ) -> None:
        """Submit a synchronous retrieve; wait for it in full until vLLM is
        seen calling :meth:`wait_for_layer_load`."""
        self._drain_stale_draining_entry(request_id)
        self._async_req_ids().discard(request_id)
        self._submit_retrieve_with_layers(
            request_id, op, event, cache_salt, request_configs, 0
        )
        if self._gate_verified:
            return
        entry = self.retrieve_futures.get(request_id)
        if entry is None or not isinstance(entry[0], LayerwiseRetrieveFuture):
            return
        if not self._drain_warned:
            self._drain_warned = True
            logger.warning(
                "Waiting for layer-wise retrieves in full until vLLM calls "
                "wait_for_layer_load(). If this model's attention never "
                "calls it, loads stay at per-chunk speed."
            )
        entry[0].wait()

    def submit_async_retrieve_request(
        self,
        request_id: str,
        op: LoadStoreOp,
        event: _IpcEvent | None,
        cache_salt: str = "",
        request_configs: dict[str, Any] | None = None,
        async_load_layers: int = -1,
    ) -> None:
        """Submit an asynchronous retrieve polled in :meth:`get_finished`."""
        if async_load_layers != -1 and async_load_layers < 1:
            raise ValueError(
                f"async_load_layers must be -1 or >= 1, got {async_load_layers}"
            )
        self._drain_stale_draining_entry(request_id)

        if async_load_layers == -1 or not self._gate_verified:
            if async_load_layers > 0 and not self._gate_verified and not self._drain_warned:
                self._drain_warned = True
                logger.warning(
                    "Downgrading early-promoted async retrieves to wait-all "
                    "until vLLM calls wait_for_layer_load()."
                )
            self._async_req_ids().add(request_id)
            self._submit_retrieve_with_layers(
                request_id, op, event, cache_salt, request_configs, -1
            )
            return

        wait_indices = self._first_n_layer_wait_indices(async_load_layers)
        self._async_req_ids().discard(request_id)
        self._submit_retrieve_with_layers(
            request_id, op, event, cache_salt, request_configs, async_load_layers
        )
        entry = self.retrieve_futures.pop(request_id, None)
        if entry is None:
            self._async_req_ids().add(request_id)
            return
        future, block_ids = entry
        if not isinstance(future, LayerwiseRetrieveFuture):
            self.retrieve_futures[request_id] = entry
            self._async_req_ids().add(request_id)
            return
        self._pending_early_map()[request_id] = _EarlyRetrieveEntry(
            future=future,
            block_ids=block_ids,
            async_load_layers=async_load_layers,
            wait_indices=wait_indices,
        )

    def batched_submit_async_retrieve_requests(
        self,
        request_ids: list[str],
        ops: list[LoadStoreOp],
        event: _IpcEvent | None,
        cache_salts: list[str] | None = None,
        request_configs_list: list[dict[str, Any] | None] | None = None,
        async_load_layers_list: list[int] | None = None,
    ) -> None:
        resolved_salts: list[str]
        if cache_salts is None:
            resolved_salts = [""] * len(request_ids)
        else:
            resolved_salts = cache_salts

        resolved_configs: list[dict[str, Any] | None]
        if request_configs_list is None:
            resolved_configs = [None] * len(request_ids)
        else:
            resolved_configs = request_configs_list

        resolved_layers: list[int]
        if async_load_layers_list is None:
            resolved_layers = [-1] * len(request_ids)
        else:
            resolved_layers = async_load_layers_list

        if not (
            len(request_ids)
            == len(ops)
            == len(resolved_salts)
            == len(resolved_configs)
            == len(resolved_layers)
        ):
            raise ValueError(
                "request_ids, ops, cache_salts, request_configs_list, and "
                "async_load_layers_list must have the same length"
            )
        for index in range(len(request_ids)):
            self.submit_async_retrieve_request(
                request_ids[index],
                ops[index],
                event,
                cache_salt=resolved_salts[index],
                request_configs=resolved_configs[index],
                async_load_layers=resolved_layers[index],
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Make the current stream wait for ``layer_name``'s KV in every
        pending synchronous retrieve and active early-promoted retrieve.

        A retrieve that times out is retired and its blocks are reported for
        recomputation.

        Args:
            layer_name: vLLM layer name, e.g. ``"model.layers.5.self_attn"``.
        """
        wait_map = self._depth_wait_idx
        if wait_map is None or not isinstance(
            self.transfer_ctx, LayerwiseTransferContext
        ):
            return
        match = _LAYER_RE.search(layer_name)
        if match is None:
            return
        wait_indices = wait_map.get(int(match.group(1)))
        if wait_indices is None:
            # A layer without KV cache, such as a draft layer.
            return
        if not self._gate_verified:
            self._gate_verified = True
            logger.info("Layer-wise loads overlap with compute from %r on.", layer_name)

        async_req_ids = self._async_req_ids()
        for request_id in list(self.retrieve_futures):
            if request_id in async_req_ids:
                continue
            entry = self.retrieve_futures.get(request_id)
            if entry is None:
                continue
            future, block_ids = entry
            if not isinstance(future, LayerwiseRetrieveFuture):
                continue
            try:
                for wait_idx in wait_indices:
                    future.wait_for_layer(wait_idx)
            except LMCacheTimeoutError:
                logger.error(
                    "Layer-wise retrieve for request_id=%s timed out at %r; "
                    "recomputing %d block(s)",
                    request_id,
                    layer_name,
                    len(block_ids),
                )
                self.error_block_ids.update(block_ids)
                self.retrieve_futures.pop(request_id, None)
                self.retrieve_events.pop(request_id, None)

        active_promoted = self._active_promoted_map()
        draining_promoted = self._draining_promoted_map()
        for request_id in list(active_promoted):
            promoted_entry = active_promoted.get(request_id)
            if promoted_entry is None:
                continue
            try:
                for wait_idx in wait_indices:
                    promoted_entry.future.wait_for_layer(wait_idx)
            except LMCacheTimeoutError:
                logger.error(
                    "Early-promoted layer-wise retrieve for request_id=%s "
                    "timed out at %r; recomputing %d block(s)",
                    request_id,
                    layer_name,
                    len(promoted_entry.block_ids),
                )
                self.error_block_ids.update(promoted_entry.block_ids)
                self._failed_req_ids_set().add(request_id)
                active_promoted.pop(request_id, None)
                draining_promoted[request_id] = promoted_entry
