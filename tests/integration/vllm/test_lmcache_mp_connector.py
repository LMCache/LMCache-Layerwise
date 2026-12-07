# SPDX-License-Identifier: Apache-2.0
"""The layer-wise connector's overrides."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import pickle

# Third Party
import pytest

pytest.importorskip("vllm", reason="Requires vLLM")

from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)

# First Party
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
)
from lmcache_layerwise.integration.vllm.async_load_config import (  # noqa: E402
    EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP,
    parse_async_load_config,
)
from lmcache_layerwise.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheLayerwiseMPConnector,
    LMCacheLayerwiseMPConnectorMetadata,
    parse_async_load_threshold,
)
from lmcache_layerwise.integration.vllm.vllm_multi_process_adapter import (  # noqa: E402
    LMCacheLayerwiseMPWorkerAdapter,
)


def test_the_connector_uses_the_layerwise_adapter(monkeypatch):
    # First Party
    from lmcache_layerwise.integration.vllm import (
        lmcache_mp_connector as connector_mod,
    )

    built = MagicMock()
    monkeypatch.setattr(connector_mod, "LMCacheLayerwiseMPWorkerAdapter", built)
    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    adapter = connector.create_lmcache_mp_worker_adapter(server_url="u", x=1)
    built.assert_called_once_with(server_url="u", x=1)
    assert adapter is built.return_value


@pytest.mark.parametrize(
    "base,expected", [((None, True), (None, True)), ((32, True), (32, False))]
)
def test_hits_load_synchronously(monkeypatch, base, expected):
    monkeypatch.setattr(
        LMCacheMPConnector, "get_num_new_matched_tokens", lambda self, r, n: base
    )
    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    assert connector.get_num_new_matched_tokens(None, 0) == expected


def test_parse_async_load_threshold(monkeypatch):
    monkeypatch.delenv("LMCACHE_LAYERWISE_ASYNC_LOAD_THRESHOLD", raising=False)

    def make_cfg(value):
        return SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                get_from_extra_config=lambda key, default=None: (
                    value if value is not None else default
                )
            )
        )

    assert parse_async_load_threshold(make_cfg(None)) == 3
    assert parse_async_load_threshold(make_cfg(-1)) == -1
    assert parse_async_load_threshold(make_cfg(0)) == 0
    assert parse_async_load_threshold(make_cfg("6")) == 6

    monkeypatch.setenv("LMCACHE_LAYERWISE_ASYNC_LOAD_THRESHOLD", "5")
    assert parse_async_load_threshold(make_cfg(None)) == 5
    assert parse_async_load_threshold(make_cfg(2)) == 2

    for bad in (True, False, -2, "-3", "abc", 1.5):
        with pytest.raises(ValueError):
            parse_async_load_threshold(make_cfg(bad))


def test_dynamic_async_load_threshold_and_metadata_flow(monkeypatch):
    monkeypatch.setattr(
        LMCacheMPConnector,
        "get_num_new_matched_tokens",
        lambda self, req, n: (256, True),
    )

    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    connector._async_load_threshold = 2
    connector.request_trackers = {"r1": object(), "r2": object()}
    connector._pending_async_layers = {}
    connector._inflight_async_layers = {}
    connector._early_promoted_unscheduled = set()

    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r1"), 0) == (
        256,
        False,
    )
    assert "r1" not in connector._pending_async_layers

    connector.request_trackers["r3"] = object()
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r3"), 0) == (
        256,
        True,
    )
    assert connector._pending_async_layers == {"r3": -1}

    base_meta = LMCacheMPConnectorMetadata()
    base_meta.add_request_metadata(
        LMCacheMPRequestMetadata(request_id="r1", direction="RETRIEVE", op=object())
    )
    base_meta.add_request_metadata(
        LMCacheMPRequestMetadata(request_id="r3", direction="RETRIEVE", op=object())
    )
    monkeypatch.setattr(
        LMCacheMPConnector, "build_connector_meta", lambda self, out: base_meta
    )

    sched_out = SimpleNamespace(num_scheduled_tokens={"r1": 16}, has_sync_kv_loads=False)
    meta = connector.build_connector_meta(sched_out)
    assert isinstance(meta, LMCacheLayerwiseMPConnectorMetadata)
    assert meta.async_retrieve_req_ids == {"r3"}
    assert meta.async_retrieve_layers == {"r3": -1}
    assert meta.scheduled_req_ids == {"r1"}
    assert sched_out.has_sync_kv_loads is True
    assert connector._pending_async_layers == {}
    assert connector._inflight_async_layers == {"r3": -1}

    connector.request_trackers = {"r4": object()}
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r4"), 0) == (
        256,
        True,
    )

    monkeypatch.setattr(
        LMCacheMPConnector, "update_connector_output", lambda self, out: None
    )
    connector.update_connector_output(
        SimpleNamespace(finished_recving={"r3"}, failed_recving=set())
    )
    assert connector._inflight_async_layers == {}
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r4"), 0) == (
        256,
        False,
    )


def test_dynamic_layer_map_early_promotion_and_scheduling(monkeypatch):
    monkeypatch.setattr(
        LMCacheMPConnector,
        "get_num_new_matched_tokens",
        lambda self, req, n: (512, True),
    )
    cfg = parse_async_load_config(
        SimpleNamespace(
            kv_transfer_config=SimpleNamespace(
                get_from_extra_config=lambda key, default=None: (
                    "0-1:0,2-3:8,4-:16"
                    if key == EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP
                    else default
                )
            ),
            model_config=SimpleNamespace(get_num_layers=lambda pc: 64),
            parallel_config=SimpleNamespace(),
        )
    )

    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    connector._async_load_config = cfg
    connector._pending_async_layers = {}
    connector._inflight_async_layers = {}
    connector._early_promoted_unscheduled = set()
    connector.request_trackers = {"r1": object()}

    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r1"), 0) == (
        512,
        False,
    )

    connector.request_trackers["r2"] = object()
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r2"), 0) == (
        512,
        True,
    )
    assert connector._pending_async_layers == {"r2": 8}

    connector.request_trackers["r3"] = object()
    connector.request_trackers["r4"] = object()
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r4"), 0) == (
        512,
        True,
    )
    assert connector._pending_async_layers == {"r2": 8, "r4": 16}

    base_meta = LMCacheMPConnectorMetadata()
    base_meta.add_request_metadata(
        LMCacheMPRequestMetadata(request_id="r2", direction="RETRIEVE", op=object())
    )
    base_meta.add_request_metadata(
        LMCacheMPRequestMetadata(request_id="r4", direction="RETRIEVE", op=object())
    )
    monkeypatch.setattr(
        LMCacheMPConnector, "build_connector_meta", lambda self, out: base_meta
    )
    sched_out = SimpleNamespace(num_scheduled_tokens={}, has_sync_kv_loads=False)
    meta = connector.build_connector_meta(sched_out)
    assert isinstance(meta, LMCacheLayerwiseMPConnectorMetadata)
    assert meta.async_retrieve_layers == {"r2": 8, "r4": 16}
    assert sched_out.has_sync_kv_loads is True
    assert connector._early_promoted_unscheduled == {"r2", "r4"}

    monkeypatch.setattr(
        LMCacheMPConnector, "update_connector_output", lambda self, out: None
    )
    connector.update_connector_output(
        SimpleNamespace(finished_recving={"r2"}, failed_recving=set())
    )
    assert "r2" in connector._inflight_async_layers
    connector.request_trackers = {"r5": object()}
    assert connector.get_num_new_matched_tokens(SimpleNamespace(request_id="r5"), 0) == (
        512,
        True,
    )
    assert connector._pending_async_layers == {"r5": 8}

    empty_base = LMCacheMPConnectorMetadata()
    monkeypatch.setattr(
        LMCacheMPConnector, "build_connector_meta", lambda self, out: empty_base
    )
    sched_promote = SimpleNamespace(
        num_scheduled_tokens={"r2": 1}, has_sync_kv_loads=False
    )
    meta_promote = connector.build_connector_meta(sched_promote)
    assert isinstance(meta_promote, LMCacheLayerwiseMPConnectorMetadata)
    assert meta_promote.scheduled_req_ids == {"r2"}
    assert sched_promote.has_sync_kv_loads is True
    assert "r2" not in connector._early_promoted_unscheduled
    assert "r2" not in connector._inflight_async_layers


def test_metadata_pickle_and_start_load_kv_order_and_noforward():
    meta = LMCacheLayerwiseMPConnectorMetadata(
        requests=[
            LMCacheMPRequestMetadata(request_id="sync-1", direction="RETRIEVE", op="op-s"),
            LMCacheMPRequestMetadata(request_id="async-1", direction="RETRIEVE", op="op-a"),
            LMCacheMPRequestMetadata(request_id="store-1", direction="STORE", op="op-w"),
        ],
        need_flush_before_forward=False,
        async_retrieve_layers={"async-1": 16},
        scheduled_req_ids={"promoted-1"},
    )
    restored = pickle.loads(pickle.dumps(meta))
    assert restored.async_retrieve_req_ids == {"async-1"}
    assert restored.async_retrieve_layers == {"async-1": 16}
    assert restored.scheduled_req_ids == {"promoted-1"}

    calls: list[tuple[str, object]] = []
    adapter = LMCacheLayerwiseMPWorkerAdapter.__new__(LMCacheLayerwiseMPWorkerAdapter)
    adapter.create_recorded_event = lambda: "ev"
    adapter.batched_submit_retrieve_requests = (
        lambda req_ids, ops, ev, **kw: calls.append(("sync", list(req_ids)))
    )
    adapter.activate_promoted_requests = lambda scheduled: calls.append(
        ("activate", set(scheduled))
    )
    adapter.batched_submit_async_retrieve_requests = (
        lambda req_ids, ops, ev, **kw: calls.append(
            ("async", (list(req_ids), list(kw["async_load_layers_list"])))
        )
    )

    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    connector.worker_adapter = adapter
    connector._connector_metadata = restored
    connector.start_load_kv(SimpleNamespace(attn_metadata=object()))
    assert calls == [
        ("sync", ["sync-1"]),
        ("activate", {"promoted-1"}),
        ("async", (["async-1"], [16])),
    ]

    calls.clear()
    connector.start_load_kv(SimpleNamespace(attn_metadata=None))
    assert calls == [
        ("sync", ["sync-1"]),
        ("async", (["async-1"], [16])),
    ]

    calls.clear()
    event_created = []
    adapter.create_recorded_event = lambda: event_created.append(1) or "ev"
    connector._connector_metadata = LMCacheLayerwiseMPConnectorMetadata(
        requests=[],
        need_flush_before_forward=False,
        scheduled_req_ids={"promoted-2"},
    )
    connector.start_load_kv(SimpleNamespace(attn_metadata=object()))
    assert event_created == []
    assert calls == [("activate", {"promoted-2"})]


@pytest.mark.parametrize(
    "enable_apc,lazy_offload,report_req_errors,expect_early",
    [
        (False, False, False, True),
        (True, False, False, False),
        (False, True, False, False),
        (False, False, True, False),
    ],
)
def test_init_guardrails_and_consumer_delayed_free(
    monkeypatch, enable_apc, lazy_offload, report_req_errors, expect_early
):
    def fake_super_init(self, vllm_config, role, kv_cache_config=None):
        self._role = role
        self.lazy_offload = lazy_offload
        self._report_request_errors = report_req_errors
        self._can_store = False

    monkeypatch.setattr(LMCacheMPConnector, "__init__", fake_super_init)
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            get_from_extra_config=lambda key, default=None: (
                "0-3:0,4-:16"
                if key == EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP
                else default
            )
        ),
        cache_config=SimpleNamespace(enable_prefix_caching=enable_apc),
        model_config=SimpleNamespace(get_num_layers=lambda pc: 64),
        parallel_config=SimpleNamespace(),
    )

    connector = LMCacheLayerwiseMPConnector(vllm_config, KVConnectorRole.SCHEDULER)
    assert connector._async_load_config.uses_early_promotion is expect_early
    assert connector._delay_free_for_early_promotion is expect_early

    monkeypatch.setattr(
        LMCacheMPConnector, "request_finished", lambda self, req, blocks: (False, None)
    )
    delay_free, params = connector.request_finished(SimpleNamespace(request_id="r1"), [])
    assert delay_free is expect_early
    assert params is None

    seen_finished: list[set[str]] = []
    connector.worker_adapter = SimpleNamespace(
        get_finished=lambda ids: (seen_finished.append(set(ids)) or None, None),
        get_finished_with_lazy_offload=lambda: (None, None),
    )
    connector.get_finished({"r1"})
    if lazy_offload:
        assert seen_finished == []
    elif expect_early:
        assert seen_finished == [{"r1"}]
    else:
        assert seen_finished == [set()]


def test_layer_waits_reach_the_adapter():
    adapter = LMCacheLayerwiseMPWorkerAdapter.__new__(LMCacheLayerwiseMPWorkerAdapter)
    seen = []
    adapter.wait_for_layer_load = seen.append
    connector = LMCacheLayerwiseMPConnector.__new__(LMCacheLayerwiseMPConnector)
    connector.worker_adapter = adapter
    connector.wait_for_layer_load("model.layers.0.attn")
    assert seen == ["model.layers.0.attn"]
