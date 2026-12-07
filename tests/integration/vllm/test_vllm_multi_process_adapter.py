# SPDX-License-Identifier: Apache-2.0
"""The layer-wise worker adapter's own logic, on an adapter built without
vLLM or a server."""

# Standard
from types import SimpleNamespace
import threading

# Third Party
import pytest

# First Party
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPWorkerAdapter,
)
from lmcache.v1.mp_observability.errors import LMCacheTimeoutError
from lmcache.v1.platform.fd_channel import fd_channel_path_for_url
from lmcache_layerwise import debug
from lmcache_layerwise.integration.vllm import vllm_multi_process_adapter as mod
from lmcache_layerwise.integration.vllm.vllm_multi_process_adapter import (
    LMCacheLayerwiseMPWorkerAdapter,
    model_depths,
)


class _Future(mod.LayerwiseRetrieveFuture):
    def __init__(self, timeout_at=None, *, succeeded=True, call_id=None):
        self.waited = []
        self.drained = False
        self._timeout_at = timeout_at
        self._succeeded = succeeded
        self._call_id = call_id
        self.ready_layers: set[int] = set()
        self.completed = False
        self.result_calls = 0

    @property
    def call_id(self):
        return self._call_id

    def wait_for_layer(self, layer):
        if layer == self._timeout_at:
            raise LMCacheTimeoutError("stalled")
        self.waited.append(layer)

    def is_layers_ready(self, layers):
        for layer in layers:
            if layer not in self.ready_layers:
                return False
        return True

    def query(self):
        return self.completed

    def result(self, timeout=None):
        self.result_calls += 1
        return self._succeeded

    def wait(self, timeout=None):
        self.drained = True
        return True


class _Ctx(mod.LayerwiseTransferContext):
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def _adapter(names=("model.layers.0.a", "model.layers.0.b", "model.layers.1.a")):
    adapter = LMCacheLayerwiseMPWorkerAdapter.__new__(LMCacheLayerwiseMPWorkerAdapter)
    adapter.transfer_ctx = None
    adapter.instance_id = 9
    adapter.req_client = object()
    adapter._frames_host = "server"
    adapter._server_url = "tcp://server:5555"
    adapter.retrieve_futures = {}
    adapter.retrieve_events = {}
    adapter.error_block_ids = set()
    adapter.transfer_ctx = adapter._create_transfer_context(dict.fromkeys(names))
    return adapter


def test_model_depths_come_from_the_layer_names():
    names = ["model.layers.3.self_attn.attn", "language_model.model.layers.10.x"]
    assert model_depths(names) == [3, 10]


def test_a_name_without_a_depth_is_rejected():
    with pytest.raises(RuntimeError, match="1 of 2"):
        model_depths(["model.layers.0.attn", "lm_head"])


@pytest.mark.parametrize(
    "url, host",
    [
        ("localhost:5555", "localhost"),
        ("tcp://10.0.0.2:5555", "10.0.0.2"),
        ("grpc://lmcache-server:5555", "lmcache-server"),
        ("ipc:///tmp/lmcache.sock", "127.0.0.1"),
    ],
)
def test_the_frame_channel_host_is_the_request_servers(url, host):
    assert mod.server_host(url) == host


def test_the_context_reports_the_depths_and_replaces_the_previous_one():
    adapter = _adapter()
    ctx = adapter.transfer_ctx
    assert isinstance(ctx, mod.LayerwiseTransferContext)
    assert ctx._model_depths == [0, 0, 1]
    assert ctx._instance_id == 9
    assert ctx._frames_host == "server"
    assert ctx._fd_channel_path == fd_channel_path_for_url("tcp://server:5555")

    previous = _Ctx()
    adapter.transfer_ctx = previous
    adapter._create_transfer_context({"model.layers.0.a": None})
    assert previous.closed


def test_wait_for_layer_load_waits_every_pending_retrieve_on_its_depth():
    adapter = _adapter()
    a, b = _Future(), _Future()
    adapter.retrieve_futures = {"a": (a, [1]), "b": (b, [2]), "c": (object(), [3])}

    adapter.wait_for_layer_load("model.layers.0.self_attn")
    adapter.wait_for_layer_load("model.layers.1.self_attn")
    adapter.wait_for_layer_load("model.layers.7.self_attn")  # no KV cache
    adapter.wait_for_layer_load("lm_head")

    assert a.waited == b.waited == [0, 1, 2]
    assert adapter._gate_verified


def test_wait_for_layer_load_waits_every_kv_cache_of_the_depth():
    # Separate object groups signal a depth's caches in separate batches, so
    # one cache landing says nothing about the others.
    adapter = _adapter(
        ("model.layers.0.a", "model.layers.1.a", "model.layers.1.b", "model.layers.0.c")
    )
    future = _Future()
    adapter.retrieve_futures = {"r": (future, [1])}

    adapter.wait_for_layer_load("model.layers.0.attn")
    adapter.wait_for_layer_load("model.layers.1.attn")

    assert future.waited == [0, 3, 1, 2]


def test_a_stalled_retrieve_is_retired_for_recomputation():
    adapter = _adapter()
    stalled, healthy = _Future(timeout_at=2), _Future()
    adapter.retrieve_futures = {"s": (stalled, [4, 5]), "h": (healthy, [6])}
    adapter.retrieve_events = {"s": object()}

    adapter.wait_for_layer_load("model.layers.1.attn")

    assert adapter.error_block_ids == {4, 5}
    assert list(adapter.retrieve_futures) == ["h"]
    assert adapter.retrieve_events == {}
    assert healthy.waited == [2]


def test_retrieves_are_drained_until_vllm_waits_per_layer(monkeypatch):
    adapter = _adapter()
    futures = iter([_Future(), _Future()])

    def submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (next(futures), [])

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", submit)

    adapter.submit_retrieve_request("a", None, None)
    assert adapter.retrieve_futures["a"][0].drained

    adapter.wait_for_layer_load("model.layers.0.attn")
    adapter.submit_retrieve_request("b", None, None)
    assert not adapter.retrieve_futures["b"][0].drained


def test_finished_retrieves_are_not_reported(monkeypatch):
    adapter = _adapter()
    monkeypatch.setattr(
        LMCacheMPWorkerAdapter, "get_finished", lambda self, ids: ({"s"}, {"r"})
    )
    monkeypatch.setattr(
        LMCacheMPWorkerAdapter,
        "get_finished_with_lazy_offload",
        lambda self: ({"s"}, {"r"}),
    )
    assert adapter.get_finished(set()) == ({"s"}, None)
    assert adapter.get_finished_with_lazy_offload() == ({"s"}, None)


def test_async_retrieve_skips_layer_wait_and_reports_completion(monkeypatch):
    adapter = _adapter()
    sync_future = _Future()
    async_future = _Future()
    futures_by_id = {"sync-req": sync_future, "async-req": async_future}

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (futures_by_id[request_id], [10])

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_async_retrieve_request("async-req", None, None)
    assert not async_future.drained

    adapter.submit_retrieve_request("sync-req", None, None)
    assert sync_future.drained

    adapter.wait_for_layer_load("model.layers.0.attn")
    assert sync_future.waited == [0, 1]
    assert async_future.waited == []

    monkeypatch.setattr(
        LMCacheMPWorkerAdapter,
        "get_finished",
        lambda self, ids: ({"store-req"}, {"sync-req", "async-req"}),
    )
    assert adapter.get_finished(set()) == ({"store-req"}, {"async-req"})
    assert adapter.get_finished(set()) == ({"store-req"}, None)


def test_batched_submit_async_retrieve_requests(monkeypatch):
    adapter = _adapter()
    recorded: list[tuple[str, object, object, str, object, int]] = []

    def fake_async_submit(
        request_id,
        op,
        event,
        cache_salt="",
        request_configs=None,
        async_load_layers=-1,
    ):
        recorded.append(
            (request_id, op, event, cache_salt, request_configs, async_load_layers)
        )

    adapter.submit_async_retrieve_request = fake_async_submit
    adapter.batched_submit_async_retrieve_requests(
        ["r1", "r2"],
        ["op1", "op2"],
        "ev",
        cache_salts=["s1", "s2"],
        async_load_layers_list=[8, -1],
    )
    assert recorded == [
        ("r1", "op1", "ev", "s1", None, 8),
        ("r2", "op2", "ev", "s2", None, -1),
    ]

    with pytest.raises(ValueError, match="same length"):
        adapter.batched_submit_async_retrieve_requests(["r1"], ["op1", "op2"], "ev")


def _adapter_with_poll_state(
    names=("model.layers.0.a", "model.layers.1.a", "model.layers.2.a"),
):
    adapter = _adapter(names)
    adapter.model_name = "test-model"
    adapter.parallel_strategy = SimpleNamespace(kv_world_size=1, kv_worker_id=0)
    adapter.store_futures = {}
    adapter.store_events = {}
    adapter.finished_stores = set()
    adapter.previously_finished = set()
    adapter._returned_finished = set()
    adapter._failed_request_ids = set()
    adapter._dropped_retrieves = set()
    adapter._pending_store_kv_events = {}
    adapter.dispatcher = None
    adapter.request_telemetry = SimpleNamespace(
        on_request_store_finished=lambda **kw: None
    )
    adapter._health_event = threading.Event()
    adapter._health_event.set()
    adapter._gate_verified = True
    return adapter


def test_early_promotion_full_lifecycle(monkeypatch):
    adapter = _adapter_with_poll_state(
        ("model.layers.0.a", "model.layers.0.b", "model.layers.1.a", "model.layers.2.a")
    )

    future = _Future()

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (future, [10, 11])
        self.retrieve_events[request_id] = "ev-r1"

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_async_retrieve_request("r1", None, None, async_load_layers=1)
    assert "r1" not in adapter.retrieve_futures
    assert "r1" in adapter._pending_early_map()
    assert adapter._pending_early_map()["r1"].wait_indices == (0, 1)

    assert adapter.get_finished(set()) == (set(), None)

    future.ready_layers.add(0)
    assert adapter.get_finished(set()) == (set(), None)

    future.ready_layers.add(1)
    assert adapter.get_finished(set()) == (set(), {"r1"})
    assert "r1" not in adapter._pending_early_map()
    assert "r1" in adapter._early_promoted_map()

    assert adapter.activate_promoted_requests({"other"}) == []
    assert adapter.activate_promoted_requests({"r1"}) == ["r1"]
    assert "r1" in adapter._active_promoted_map()

    adapter.wait_for_layer_load("model.layers.0.attn")
    adapter.wait_for_layer_load("model.layers.1.attn")
    adapter.wait_for_layer_load("model.layers.2.attn")
    assert future.waited == [0, 1, 2, 3]

    assert adapter.get_finished(set()) == (set(), None)
    assert adapter._active_promoted_map() == {}
    assert "r1" in adapter._draining_promoted_map()
    assert "r1" in adapter.retrieve_events

    assert adapter.get_finished({"r1"}) == (set(), None)
    assert "r1" in adapter._deferred_engine_finished_set()

    future.completed = True
    assert adapter.get_finished(set()) == ({"r1"}, None)
    assert adapter._draining_promoted_map() == {}
    assert adapter._deferred_engine_finished_set() == set()
    assert "r1" not in adapter.retrieve_events
    assert future.result_calls == 1


def test_early_promotion_downgraded_before_gate_verified(monkeypatch):
    adapter = _adapter()
    future = _Future()

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (future, [1])

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_async_retrieve_request("r1", None, None, async_load_layers=1)
    assert "r1" in adapter.retrieve_futures
    assert "r1" in adapter._async_req_ids()
    assert adapter._pending_early_map() == {}

    adapter._gate_verified = True
    with pytest.raises(ValueError, match="async_load_layers"):
        adapter.submit_async_retrieve_request("r2", None, None, async_load_layers=2)
    with pytest.raises(ValueError, match="async_load_layers"):
        adapter.submit_async_retrieve_request("r3", None, None, async_load_layers=0)


def test_early_promotion_abort_protection_and_failure_paths(monkeypatch):
    adapter = _adapter_with_poll_state()

    aborted_pending = _Future()
    aborted_promoted = _Future()
    failed_early = _Future(succeeded=False)
    wait_all_aborted = _Future()
    futures_by_id = {
        "abort-pending": aborted_pending,
        "abort-promoted": aborted_promoted,
        "failed-early": failed_early,
        "wait-all-aborted": wait_all_aborted,
    }

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (futures_by_id[request_id], [99])
        self.retrieve_events[request_id] = f"ev-{request_id}"

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_async_retrieve_request(
        "abort-pending", None, None, async_load_layers=1
    )
    adapter.submit_async_retrieve_request(
        "abort-promoted", None, None, async_load_layers=1
    )
    adapter.submit_async_retrieve_request(
        "failed-early", None, None, async_load_layers=1
    )
    adapter.submit_async_retrieve_request(
        "wait-all-aborted", None, None, async_load_layers=-1
    )

    aborted_promoted.ready_layers.add(0)
    failed_early.completed = True
    stores, recvs = adapter.get_finished({"abort-pending", "wait-all-aborted"})
    assert stores == set()
    assert recvs == {"abort-promoted", "failed-early"}
    assert adapter.error_block_ids == {99}
    assert "failed-early" in adapter._failed_request_ids

    aborted_pending.ready_layers.add(0)
    stores, recvs = adapter.get_finished({"abort-promoted"})
    assert stores == set()
    assert recvs is None

    aborted_pending.completed = True
    aborted_promoted.completed = True
    wait_all_aborted.completed = True
    stores, recvs = adapter.get_finished(set())
    assert stores == {"abort-pending", "abort-promoted"}
    assert recvs == {"wait-all-aborted"}
    assert "wait-all-aborted" in adapter._returned_finished

    assert adapter.get_finished({"wait-all-aborted"}) == (set(), None)


def test_active_promoted_timeout_and_unhealthy_drain(monkeypatch):
    adapter = _adapter_with_poll_state()

    stalled = _Future(timeout_at=1)
    still_pending = _Future()
    futures_by_id = {"stalled": stalled, "still-pending": still_pending}

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        self.retrieve_futures[request_id] = (futures_by_id[request_id], [7, 8])
        self.retrieve_events[request_id] = f"ev-{request_id}"

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_async_retrieve_request("stalled", None, None, async_load_layers=1)
    adapter.submit_async_retrieve_request(
        "still-pending", None, None, async_load_layers=1
    )
    stalled.ready_layers.add(0)
    assert adapter.get_finished(set()) == (set(), {"stalled"})
    assert adapter.activate_promoted_requests({"stalled"}) == ["stalled"]

    adapter.wait_for_layer_load("model.layers.1.attn")
    assert adapter.error_block_ids == {7, 8}
    assert "stalled" in adapter._failed_request_ids
    assert "stalled" not in adapter._active_promoted_map()
    assert "stalled" in adapter._draining_promoted_map()

    adapter._health_event.clear()
    stores, recvs = adapter.get_finished({"stalled", "still-pending"})
    assert recvs == {"still-pending"}
    assert stores == {"stalled"}
    assert adapter._pending_early_map() == {}
    assert adapter._draining_promoted_map() == {}


def test_adapter_forwards_priority_layers_and_promotes_bundles(monkeypatch):
    adapter = _adapter_with_poll_state()
    promoted: list[list[int]] = []
    seen_layers: list[int] = []

    monkeypatch.setattr(
        adapter.transfer_ctx,
        "promote_bundles",
        lambda call_ids: promoted.append(list(call_ids)),
    )

    futures_by_id = {
        "sync-r": _Future(call_id=10),
        "early-r": _Future(call_id=11),
        "waitall-r": _Future(call_id=12),
    }

    def fake_submit(self, request_id, op, event, cache_salt="", request_configs=None):
        seen_layers.append(getattr(self.transfer_ctx._tls, "async_load_layers", 0))
        self.retrieve_futures[request_id] = (futures_by_id[request_id], [1])

    monkeypatch.setattr(LMCacheMPWorkerAdapter, "submit_retrieve_request", fake_submit)

    adapter.submit_retrieve_request("sync-r", None, None)
    adapter.submit_async_retrieve_request("early-r", None, None, async_load_layers=1)
    adapter.submit_async_retrieve_request("waitall-r", None, None, async_load_layers=-1)
    assert seen_layers == [0, 1, -1]
    assert getattr(adapter.transfer_ctx._tls, "async_load_layers", 0) == 0

    futures_by_id["early-r"].ready_layers.add(0)
    assert adapter.get_finished(set()) == (set(), {"early-r"})
    assert adapter.activate_promoted_requests({"early-r"}) == ["early-r"]
    assert promoted == [[11]]


def test_debug_logs_the_kv_cache_layout(monkeypatch):
    monkeypatch.setattr(debug, "ENABLED", True)
    logs = []
    monkeypatch.setattr(mod.logger, "info", lambda msg, *args: logs.append(msg % args))
    _adapter()
    assert "model.layers.0.b@0" in logs[0]
    assert "model.layers.1.a@1" in logs[0]
    assert "1 allocation(s)" in logs[1]
