# SPDX-License-Identifier: Apache-2.0
"""vLLM connector for the layer-wise KV retrieve.

Select it with::

    --kv-transfer-config '{
      "kv_connector": "LMCacheLayerwiseMPConnector",
      "kv_connector_module_path":
        "lmcache_layerwise.integration.vllm.lmcache_mp_connector",
      "kv_role": "kv_both"
    }'

Everything else is LMCache's ``LMCacheMPConnector``.
"""

# Standard
from typing import TYPE_CHECKING, Any

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorRole,
)

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
)
from lmcache.logging import init_logger

# First Party
from lmcache_layerwise.integration.vllm.async_load_config import (
    DEFAULT_ASYNC_LOAD_THRESHOLD,
    AsyncLoadLayerConfig,
    build_config_from_threshold,
    parse_async_load_config,
    parse_async_load_threshold,
)
from lmcache_layerwise.integration.vllm.vllm_multi_process_adapter import (
    LMCacheLayerwiseMPWorkerAdapter,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

__all__ = [
    "LMCacheLayerwiseMPConnector",
    "LMCacheLayerwiseMPConnectorMetadata",
    "parse_async_load_config",
    "parse_async_load_threshold",
]


class LMCacheLayerwiseMPConnectorMetadata(LMCacheMPConnectorMetadata):
    """Connector metadata carrying per-request async layer counts and
    scheduled request IDs."""

    def __init__(
        self,
        requests: list[LMCacheMPRequestMetadata],
        need_flush_before_forward: bool,
        async_retrieve_layers: dict[str, int] | None = None,
        scheduled_req_ids: set[str] | None = None,
        async_retrieve_req_ids: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.requests = list(requests)
        self.need_flush_before_forward = need_flush_before_forward
        layers_map: dict[str, int] = {}
        if async_retrieve_req_ids:
            for req_id in async_retrieve_req_ids:
                layers_map[req_id] = -1
        if async_retrieve_layers:
            for req_id, layers in async_retrieve_layers.items():
                layers_map[req_id] = layers
        self.async_retrieve_layers: dict[str, int] = layers_map
        self.scheduled_req_ids: set[str] = (
            set(scheduled_req_ids) if scheduled_req_ids else set()
        )

    @property
    def async_retrieve_req_ids(self) -> set[str]:
        return set(self.async_retrieve_layers.keys())


class LMCacheLayerwiseMPConnector(LMCacheMPConnector):
    """LMCache MP connector that loads KV cache layer by layer."""

    _async_load_threshold: int = DEFAULT_ASYNC_LOAD_THRESHOLD

    def __init__(
        self,
        vllm_config: "VllmConfig",
        role: KVConnectorRole,
        kv_cache_config: "KVCacheConfig | None" = None,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        config = parse_async_load_config(vllm_config)
        if config.uses_early_promotion:
            downgrade_reasons: list[str] = []
            cache_config = getattr(vllm_config, "cache_config", None)
            if cache_config is not None and bool(
                getattr(cache_config, "enable_prefix_caching", False)
            ):
                downgrade_reasons.append("enable_prefix_caching=True")
            if self.lazy_offload:
                downgrade_reasons.append("lazy_offload=True")
            if self._report_request_errors:
                downgrade_reasons.append("multi_kv_cache_groups=True")
            if downgrade_reasons:
                original_rules = config.format_rules()
                config = config.downgrade_early_promotion_to_wait_all()
                if role == KVConnectorRole.SCHEDULER:
                    logger.warning(
                        "Downgrading layer-wise early promotion (%s -> %s) "
                        "because %s",
                        original_rules,
                        config.format_rules(),
                        ", ".join(downgrade_reasons),
                    )
        self._async_load_config: AsyncLoadLayerConfig = config
        self._delay_free_for_early_promotion: bool = (
            not self.lazy_offload
        ) and config.uses_early_promotion
        self._pending_async_layers: dict[str, int] = {}
        self._inflight_async_layers: dict[str, int] = {}
        self._early_promoted_unscheduled: set[str] = set()
        if role == KVConnectorRole.SCHEDULER:
            logger.info(
                "LMCacheLayerwiseMPConnector initialized with "
                "async_load_config=%s (source=%s)",
                self._async_load_config.format_rules(),
                self._async_load_config.source,
            )

    def _effective_async_load_config(self) -> AsyncLoadLayerConfig:
        config = self.__dict__.get("_async_load_config")
        if config is not None:
            return config
        return build_config_from_threshold(self._async_load_threshold)

    def _pending_async_map(self) -> dict[str, int]:
        pending = self.__dict__.get("_pending_async_layers")
        if pending is None:
            pending = {}
            self._pending_async_layers = pending
        return pending

    def _inflight_async_map(self) -> dict[str, int]:
        inflight = self.__dict__.get("_inflight_async_layers")
        if inflight is None:
            inflight = {}
            self._inflight_async_layers = inflight
        return inflight

    def _early_promoted_unscheduled_set(self) -> set[str]:
        unscheduled = self.__dict__.get("_early_promoted_unscheduled")
        if unscheduled is None:
            unscheduled = set()
            self._early_promoted_unscheduled = unscheduled
        return unscheduled

    def _select_async_load_layers(self) -> int:
        config = self._effective_async_load_config()
        if not config.has_async_rules:
            return 0
        trackers = self.__dict__.get("request_trackers")
        concurrency = 0 if trackers is None else len(trackers)
        selected_layers = config.select(concurrency)
        if selected_layers == 0 and len(self._inflight_async_map()) > 0:
            return config.fallback_async_layers()
        return selected_layers

    def create_lmcache_mp_worker_adapter(
        self, **adapter_kwargs: Any
    ) -> LMCacheLayerwiseMPWorkerAdapter:
        """Build the layer-wise worker adapter."""
        return LMCacheLayerwiseMPWorkerAdapter(**adapter_kwargs)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        """Report hits as synchronous at low concurrency and asynchronous at
        high concurrency."""
        num_tokens, load_async = super().get_num_new_matched_tokens(
            request, num_computed_tokens
        )
        if num_tokens is None or not load_async or num_tokens == 0:
            if request is not None:
                self._pending_async_map().pop(request.request_id, None)
            return num_tokens, load_async

        selected_layers = self._select_async_load_layers()
        use_async = selected_layers != 0
        if request is not None:
            pending = self._pending_async_map()
            if use_async:
                pending[request.request_id] = selected_layers
            else:
                pending.pop(request.request_id, None)
        return num_tokens, use_async

    def update_state_after_alloc(
        self, request: "Request", blocks: "KVCacheBlocks", num_external_tokens: int
    ) -> None:
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if num_external_tokens == 0:
            self._pending_async_map().pop(request.request_id, None)

    def build_connector_meta(
        self, scheduler_output: "SchedulerOutput"
    ) -> KVConnectorMetadata:
        base_meta = super().build_connector_meta(scheduler_output)
        assert isinstance(base_meta, LMCacheMPConnectorMetadata)

        pending = self._pending_async_map()
        inflight = self._inflight_async_map()
        early_unscheduled = self._early_promoted_unscheduled_set()

        scheduled_req_ids = set(scheduler_output.num_scheduled_tokens.keys())
        has_scheduled_early_promoted = False
        for scheduled_req_id in scheduled_req_ids:
            inflight.pop(scheduled_req_id, None)
            if scheduled_req_id in early_unscheduled:
                early_unscheduled.discard(scheduled_req_id)
                has_scheduled_early_promoted = True

        async_retrieve_layers: dict[str, int] = {}
        for req_meta in base_meta.requests:
            if req_meta.direction != "RETRIEVE":
                continue
            selected_layers = pending.pop(req_meta.request_id, None)
            if selected_layers is not None:
                async_retrieve_layers[req_meta.request_id] = selected_layers
                inflight[req_meta.request_id] = selected_layers
                if selected_layers > 0:
                    early_unscheduled.add(req_meta.request_id)

        if async_retrieve_layers or has_scheduled_early_promoted:
            scheduler_output.has_sync_kv_loads = True

        return LMCacheLayerwiseMPConnectorMetadata(
            requests=base_meta.requests,
            need_flush_before_forward=base_meta.need_flush_before_forward,
            async_retrieve_layers=async_retrieve_layers,
            scheduled_req_ids=scheduled_req_ids,
        )

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        super().update_connector_output(connector_output)
        inflight = self._inflight_async_map()
        early_unscheduled = self._early_promoted_unscheduled_set()
        if connector_output.finished_recving:
            for req_id in connector_output.finished_recving:
                if inflight.get(req_id) == -1:
                    inflight.pop(req_id, None)
        if connector_output.failed_recving:
            for req_id in connector_output.failed_recving:
                inflight.pop(req_id, None)
                early_unscheduled.discard(req_id)

    def request_finished(
        self,
        request: "Request",
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._pending_async_map().pop(request.request_id, None)
        self._inflight_async_map().pop(request.request_id, None)
        self._early_promoted_unscheduled_set().discard(request.request_id)
        delay_free, return_params = super().request_finished(request, block_ids)
        if self.__dict__.get("_delay_free_for_early_promotion", False):
            return True, return_params
        return delay_free, return_params

    def get_finished(
        self, finished_req_ids: set[str]
    ) -> tuple[set[str] | None, set[str] | None]:
        if self.lazy_offload:
            return self.worker_adapter.get_finished_with_lazy_offload()
        delay_free_for_early = self.__dict__.get(
            "_delay_free_for_early_promotion", False
        )
        if self._can_store or delay_free_for_early:
            return self.worker_adapter.get_finished(finished_req_ids)
        return self.worker_adapter.get_finished(set())

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, LMCacheMPConnectorMetadata)

        async_layers_map: dict[str, int] = {}
        scheduled_req_ids: set[str] = set()
        if isinstance(metadata, LMCacheLayerwiseMPConnectorMetadata):
            async_layers_map = metadata.async_retrieve_layers
            scheduled_req_ids = metadata.scheduled_req_ids

        sync_request_ids: list[str] = []
        sync_ops: list[Any] = []
        sync_cache_salts: list[str] = []
        sync_request_configs: list[dict[str, Any] | None] = []

        async_request_ids: list[str] = []
        async_ops: list[Any] = []
        async_cache_salts: list[str] = []
        async_request_configs: list[dict[str, Any] | None] = []
        async_layers_list: list[int] = []

        for meta in metadata.requests:
            if meta.direction != "RETRIEVE":
                continue
            selected_layers = async_layers_map.get(meta.request_id)
            if selected_layers is not None:
                async_request_ids.append(meta.request_id)
                async_ops.append(meta.op)
                async_cache_salts.append(meta.cache_salt)
                async_request_configs.append(meta.request_configs)
                async_layers_list.append(selected_layers)
            else:
                sync_request_ids.append(meta.request_id)
                sync_ops.append(meta.op)
                sync_cache_salts.append(meta.cache_salt)
                sync_request_configs.append(meta.request_configs)

        is_forward_step = (
            forward_context is None
            or getattr(forward_context, "attn_metadata", None) is not None
        )
        adapter = self.worker_adapter
        assert isinstance(adapter, LMCacheLayerwiseMPWorkerAdapter)

        event: Any = None
        if sync_request_ids or async_request_ids:
            event = self.worker_adapter.create_recorded_event()

        if sync_request_ids:
            adapter.batched_submit_retrieve_requests(
                sync_request_ids,
                sync_ops,
                event,
                cache_salts=sync_cache_salts,
                request_configs_list=sync_request_configs,
            )

        if is_forward_step and scheduled_req_ids:
            adapter.activate_promoted_requests(scheduled_req_ids)

        if async_request_ids:
            adapter.batched_submit_async_retrieve_requests(
                async_request_ids,
                async_ops,
                event,
                cache_salts=async_cache_salts,
                request_configs_list=async_request_configs,
                async_load_layers_list=async_layers_list,
            )

    def wait_for_layer_load(self, layer_name: str) -> None:
        """Make the current stream wait for ``layer_name``'s KV."""
        adapter = self.worker_adapter
        assert isinstance(adapter, LMCacheLayerwiseMPWorkerAdapter)
        adapter.wait_for_layer_load(layer_name)
