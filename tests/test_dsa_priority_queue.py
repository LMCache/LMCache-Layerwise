# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Step 3 C++ DsaPriorityQueue, DsaEventGate, and
non-blocking server/worker priority-queue retrieve/store/promote flows."""

# Standard
from types import SimpleNamespace
import contextlib
import threading
import time

# Third Party
import pytest
import torch
import zmq

# First Party
from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
from lmcache.v1.multiprocess.ext_server_module import build_server_module_router
from lmcache.v1.multiprocess.futures import MessagingFuture
from lmcache.v1.client import worker_transfer as core
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.protocols.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)
from lmcache.v1.multiprocess.token_codec import pack_token_ids
from lmcache_layerwise import _dsa
from lmcache_layerwise.v1.multiprocess import protocol
from lmcache_layerwise.v1.multiprocess.dsa_transfer import (
    DsaBackend,
    DsaConfig,
    DsaEventGate,
    DsaLayerBatch,
    DsaObjectGroupPlan,
    parse_dsa_config,
)
from lmcache_layerwise.v1.multiprocess.modules import layerwise_transfer
from lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer import (
    LayerwiseServerModule,
    LayerwiseTransferModule,
)
from lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer import (
    LayerwiseRetrieveFuture,
    LayerwiseStoreFuture,
    LayerwiseTransferContext,
)
from lmcache_layerwise.v1.platform.base import event_pool


def _make_cpu_geometry(
    num_layers: int = 4,
    num_blocks: int = 16,
    block_size: int = 4,
    num_heads: int = 1,
    head_size: int = 16,
    element_size: int = 2,
    slots_per_chunk: int = 8,
):
    blocks_per_window = slots_per_chunk // block_size
    layer_chunk_bytes = slots_per_chunk * num_heads * head_size * element_size
    paged = torch.randint(
        0,
        255,
        (num_layers, num_blocks, block_size, num_heads, head_size * element_size),
        dtype=torch.uint8,
    )
    bar_addrs: list[int] = []
    bar_ends: list[int] = []
    layer_offsets: list[int] = []
    for layer_idx in range(num_layers):
        t = paged[layer_idx]
        bar_addrs.append(t.data_ptr())
        bar_ends.append(t.data_ptr() + t.nbytes)
        layer_offsets.append(layer_idx * layer_chunk_bytes)

    geo = _dsa.DsaGroupGeometry(
        engine_kv_format=13,
        kv_size=1,
        num_layers=num_layers,
        num_blocks=num_blocks,
        block_size=block_size,
        num_heads=num_heads,
        head_size=head_size,
        element_size=element_size,
        block_stride_elems=block_size * num_heads * head_size,
        slots_per_chunk=slots_per_chunk,
        blocks_per_window=blocks_per_window,
        layer_bar_addrs=bar_addrs,
        layer_bar_ends=bar_ends,
        layer_offsets_in_object=layer_offsets,
    )
    obj_nbytes = num_layers * layer_chunk_bytes
    return paged, geo, obj_nbytes, blocks_per_window


def _wait_until(predicate, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    raise AssertionError("condition not reached before timeout")


def test_parse_dsa_priority_queue_config(monkeypatch):
    monkeypatch.delenv("LMCACHE_LAYERWISE_DSA_ENABLE", raising=False)
    monkeypatch.delenv("LMCACHE_LAYERWISE_DSA_PRIORITY_QUEUE", raising=False)

    cfg = parse_dsa_config({"dsa_enable": True, "dsa_priority_queue": True})
    assert cfg.enable is True
    assert cfg.priority_queue is True

    with pytest.raises(ValueError, match="dsa_priority_queue requires dsa_enable=True"):
        parse_dsa_config({"dsa_enable": False, "dsa_priority_queue": True})

    monkeypatch.setenv("LMCACHE_LAYERWISE_DSA_ENABLE", "1")
    monkeypatch.setenv("LMCACHE_LAYERWISE_DSA_PRIORITY_QUEUE", "true")
    cfg_env = parse_dsa_config({})
    assert cfg_env.enable is True
    assert cfg_env.priority_queue is True


def test_cpp_priority_queue_strict_four_level_order_and_p1_fifo():
    paged, geo, obj_nbytes, _bpw = _make_cpu_geometry(num_layers=4)
    host_buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
    block_ids = [[0, 1]]

    pq = _dsa.DsaPriorityQueue.create_cpu_test("test-4lvl", simulate_copy=False)
    try:
        pq.set_paused(True)

        # P3 store: tasks 300..303
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            False,
            False,
            30,
            [300, 301, 302, 303],
            [_dsa.PRIORITY_P3] * 4,
            [0, 1, 2, 3],
            [[0], [0], [0], [0]],
            [[0], [1], [2], [3]],
            False,
        )

        # Async reqA: P1 layers 0..1 (100, 101), P2 layers 2..3 (102, 103)
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            10,
            [100, 101, 102, 103],
            [_dsa.PRIORITY_P1, _dsa.PRIORITY_P1, _dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [0, 1, 2, 3],
            [[0], [0], [0], [0]],
            [[0], [1], [2], [3]],
            False,
        )

        # Async reqB: P1 layers 0..1 (200, 201), P2 layers 2..3 (202, 203)
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            20,
            [200, 201, 202, 203],
            [_dsa.PRIORITY_P1, _dsa.PRIORITY_P1, _dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [0, 1, 2, 3],
            [[0], [0], [0], [0]],
            [[0], [1], [2], [3]],
            False,
        )

        # Sync reqC: P0 layers 0..3 (1, 2, 3, 4)
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            1,
            [1, 2, 3, 4],
            [_dsa.PRIORITY_P0] * 4,
            [0, 1, 2, 3],
            [[0], [0], [0], [0]],
            [[0], [1], [2], [3]],
            True,
        )

        assert list(pq.queue_depths()) == [4, 4, 4, 4]
        pq.set_paused(False)

        order: list[int] = []
        while len(order) < 16:
            batch = pq.pop_completed_batch(64)
            assert batch
            for task_id, desc_count, _elapsed_ns, cancelled in batch:
                assert not cancelled
                assert desc_count == 2
                order.append(task_id)

        assert order == [
            1,
            2,
            3,
            4,
            100,
            101,
            200,
            201,
            102,
            103,
            202,
            203,
            300,
            301,
            302,
            303,
        ]
    finally:
        pq.shutdown()
    del paged


def test_cpp_priority_queue_promote_bundles_interleaves_p0_by_layer():
    paged, geo, obj_nbytes, _bpw = _make_cpu_geometry(num_layers=4)
    host_buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
    block_ids = [[0, 1]]

    pq = _dsa.DsaPriorityQueue.create_cpu_test("test-promote", simulate_copy=False)
    try:
        pq.set_paused(True)

        # reqA P2 remaining layers 2,3
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            101,
            [1002, 1003],
            [_dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [2, 3],
            [[0], [0]],
            [[2], [3]],
            False,
        )
        # reqB P2 remaining layers 2,3
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            102,
            [2002, 2003],
            [_dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [2, 3],
            [[0], [0]],
            [[2], [3]],
            False,
        )
        # Unpromoted reqC P2 remaining layers 2,3
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            103,
            [3002, 3003],
            [_dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [2, 3],
            [[0], [0]],
            [[2], [3]],
            False,
        )
        # Sync reqS P0 layers 0,1,2,3
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            100,
            [500, 501, 502, 503],
            [_dsa.PRIORITY_P0] * 4,
            [0, 1, 2, 3],
            [[0], [0], [0], [0]],
            [[0], [1], [2], [3]],
            True,
        )

        moved = pq.promote_bundles([101, 102], _dsa.PRIORITY_P0, True)
        assert moved == 4
        assert list(pq.queue_depths()) == [8, 0, 2, 0]

        pq.set_paused(False)
        order: list[int] = []
        while len(order) < 10:
            batch = pq.pop_completed_batch(64)
            for task_id, _desc, _ns, cancelled in batch:
                assert not cancelled
                order.append(task_id)

        assert order == [
            500,
            501,
            502,
            1002,
            2002,
            503,
            1003,
            2003,
            3002,
            3003,
        ]
    finally:
        pq.shutdown()
    del paged


def test_cpp_priority_queue_cpu_copy_roundtrip_and_shutdown_cancel():
    paged, geo, obj_nbytes, _bpw = _make_cpu_geometry(num_layers=4)
    ref = paged.clone()
    host_buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
    block_ids = [[3, 7]]

    pq = _dsa.DsaPriorityQueue.create_cpu_test("test-copy", simulate_copy=True)
    try:
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            False,
            False,
            1,
            [10, 11],
            [_dsa.PRIORITY_P3, _dsa.PRIORITY_P3],
            [0, 2],
            [[0, 0], [0, 0]],
            [[0, 1], [2, 3]],
            False,
        )
        done_ids: list[int] = []
        while len(done_ids) < 2:
            for tid, _d, _ns, cancelled in pq.pop_completed_batch(16):
                assert not cancelled
                done_ids.append(tid)
        assert done_ids == [10, 11]

        paged.zero_()
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            2,
            [20, 21],
            [_dsa.PRIORITY_P1, _dsa.PRIORITY_P2],
            [0, 2],
            [[0, 0], [0, 0]],
            [[0, 1], [2, 3]],
            False,
        )
        done_ids.clear()
        while len(done_ids) < 2:
            for tid, _d, _ns, cancelled in pq.pop_completed_batch(16):
                assert not cancelled
                done_ids.append(tid)
        assert done_ids == [20, 21]

        for layer_idx in range(4):
            for bid in (3, 7):
                assert torch.equal(paged[layer_idx, bid], ref[layer_idx, bid])

        pq.set_paused(True)
        pq.submit_batches(
            [geo],
            [host_buf.data_ptr()],
            [obj_nbytes],
            [0],
            block_ids,
            [[0]],
            True,
            True,
            3,
            [30, 31],
            [_dsa.PRIORITY_P2, _dsa.PRIORITY_P2],
            [0, 2],
            [[0, 0], [0, 0]],
            [[0, 1], [2, 3]],
            False,
        )
        pq.shutdown()
        cancelled_items = pq.pop_completed_batch(16)
        assert [(tid, cancelled) for tid, _d, _ns, cancelled in cancelled_items] == [
            (30, True),
            (31, True),
        ]
        assert pq.pop_completed_batch(16) == []
    finally:
        pq.shutdown()


def test_event_gate_promotion_and_cancel_on_close(monkeypatch):
    no_guard = SimpleNamespace(device=lambda _device: contextlib.nullcontext())
    monkeypatch.setattr(
        "lmcache_layerwise.v1.multiprocess.dsa_transfer.torch_dev", no_guard
    )
    ready_events: set[str] = set()
    backend = SimpleNamespace(query_event=lambda ev: ev in ready_events)
    gate = DsaEventGate(torch.device("cpu"), backend, name="test-gate")

    dispatched: list[tuple[str, bool]] = []
    cancelled: list[str] = []
    try:
        gate.enqueue(
            job="job-1",
            bundle_id=11,
            is_h2d=True,
            producer_event="ev-1",
            on_ready=lambda job, promoted: dispatched.append((job, promoted)),
            on_cancel=lambda job: cancelled.append(job),
        )
        gate.enqueue(
            job="job-2",
            bundle_id=12,
            is_h2d=False,
            producer_event="ev-2",
            on_ready=lambda job, promoted: dispatched.append((job, promoted)),
            on_cancel=lambda job: cancelled.append(job),
        )
        assert gate.mark_promoted([11]) == 1
        assert dispatched == []

        ready_events.add("ev-1")
        _wait_until(lambda: len(dispatched) == 1)
        assert dispatched == [("job-1", True)]
    finally:
        gate.close()

    assert cancelled == ["job-2"]


class _FakeMemoryObj:
    def __init__(self, tensor: torch.Tensor) -> None:
        self.raw_tensor = tensor
        self.data_ptr = tensor.data_ptr()
        self._size = tensor.nbytes

    def get_size(self) -> int:
        return self._size


class _FakeEventBackend:
    def __init__(self) -> None:
        self.ready_events: set[str] = set()
        self.created = 0

    def check_event_support(self, device):
        return None

    def create_event(self, device):
        self.created += 1
        return f"pool-ev-{self.created - 1}"

    def export_event(self, event, device):
        return f"ipc:{event}".encode()

    def import_event(self, handle, device):
        return handle.decode()

    def record_event(self, event, stream):
        return None

    def wait_event(self, event, stream):
        return None

    def query_event(self, event):
        return event in self.ready_events

    def synchronize_event(self, event, device):
        self.ready_events.add(event)


class _RouterClient:
    """In-process RequestClient bridging LayerwiseTransferContext to
    LayerwiseServerModule."""

    def __init__(self, router) -> None:
        self._router = router
        self.promote_calls = 0
        self.query_status_calls = 0

    def register_kv_cache(self, *args):
        fut = MessagingFuture()
        fut.set_result(None)
        return fut

    def server_module_call(self, request: ServerModuleCallRequest):
        if request.method == protocol.PROMOTE_BUNDLES:
            self.promote_calls += 1
        elif request.method == protocol.QUERY_CALL_STATUS:
            self.query_status_calls += 1
        resp = self._router.server_module_call(request)
        fut: MessagingFuture[ServerModuleCallResponse] = MessagingFuture()
        fut.set_result(resp)
        return fut

    def server_module_affinity_call(self, request: ServerModuleCallRequest):
        resp = self._router.server_module_affinity_call(request)
        fut: MessagingFuture[ServerModuleCallResponse] = MessagingFuture()
        fut.set_result(resp)
        return fut


def _build_priority_server_and_worker(monkeypatch, *, num_layers: int = 4, batch_layers: int = 2):
    def fake_base_init(self, ctx):
        self._ctx = ctx
        self._cache_contexts = {}
        self._lock = threading.Lock()
        self._device_host_func_dispatcher = SimpleNamespace(stop=lambda: None)

    monkeypatch.setattr(LMCacheDrivenTransferModule, "__init__", fake_base_init)
    no_guard = SimpleNamespace(device=lambda _device: contextlib.nullcontext())
    monkeypatch.setattr(event_pool, "torch_dev", no_guard)
    monkeypatch.setattr(layerwise_transfer, "torch_dev", no_guard)
    monkeypatch.setattr(
        "lmcache_layerwise.v1.multiprocess.dsa_transfer.torch_dev", no_guard
    )

    paged, geo, obj_nbytes, bpw = _make_cpu_geometry(num_layers=num_layers)
    storage: dict[object, _FakeMemoryObj] = {}
    committed_writes: list[dict[object, int]] = []
    finished_reads: list[object] = []
    bus_events: list[object] = []
    missing_on_read = {"flag": False}

    def reserve_write(keys, layout_desc):
        reserved = {}
        for k in keys:
            if k not in storage:
                buf = torch.zeros(obj_nbytes, dtype=torch.uint8)
                reserved[k] = _FakeMemoryObj(buf)
                storage[k] = reserved[k]
        return reserved

    def finish_write(keys, l1_owners=None):
        committed_writes.append(dict(l1_owners or {}))

    def prepare_read_completion(retained_keys, read_owners):
        return ("read-completion", list(retained_keys))

    def unsafe_read(keys, l1_owners=None):
        if missing_on_read["flag"]:
            return [], []
        found = []
        objs = []
        for k in keys:
            if k in storage:
                found.append(k)
                objs.append(storage[k])
        return found, objs

    def finish_read_by_owner(completion):
        finished_reads.append(completion)

    storage_manager = SimpleNamespace(
        reserve_write=reserve_write,
        finish_write=finish_write,
        prepare_read_completion=prepare_read_completion,
        unsafe_read=unsafe_read,
        finish_read_by_owner=finish_read_by_owner,
    )
    event_bus = SimpleNamespace(
        publish=lambda ev: bus_events.append(ev),
        has_subscribers=lambda _t: False,
    )
    server_ctx = SimpleNamespace(
        chunk_size=8,
        null_block_id=999,
        storage_manager=storage_manager,
        event_bus=event_bus,
        layout_desc_registry=SimpleNamespace(unregister=lambda _m, _w: None),
        resolve_obj_keys=lambda key, group_ids: [
            [(gid, key.start, key.end)] for gid in group_ids
        ],
        get_read_owners=lambda req_id: {},
    )

    monkeypatch.setattr(
        layerwise_transfer,
        "get_layout_desc",
        lambda cache_ctx, chunk_size, object_group_id=0: "layout",
    )
    monkeypatch.setattr(
        layerwise_transfer,
        "l1_owners_of",
        lambda objs: {k: 0 for k in objs},
    )

    dsa_cfg = DsaConfig(enable=True, priority_queue=True, bar1_flush=True)
    module = LayerwiseTransferModule(
        server_ctx,
        layer_batch=batch_layers,
        dsa_config=dsa_cfg,
        dsa_fd_socket_path=f"/dev/shm/test_pq_fd_{time.monotonic_ns()}.sock",
        dsa_wq_manager=SimpleNamespace(),
    )

    evt_backend = _FakeEventBackend()
    pq = _dsa.DsaPriorityQueue.create_cpu_test("e2e-pq", simulate_copy=True)
    gate = DsaEventGate(torch.device("cpu"), evt_backend, name="e2e-gate")

    batches: list[DsaLayerBatch] = []
    for start in range(0, num_layers, batch_layers):
        end = min(num_layers, start + batch_layers)
        local = list(range(start, end))
        batches.append(
            DsaLayerBatch(
                batch_group_indices=[0] * len(local),
                batch_local_layers=local,
                reg_layer_indices=local,
                depths=tuple(local),
                min_depth=start,
            )
        )
    plan = DsaObjectGroupPlan(
        object_group_id=0,
        kernel_group_ids=[0],
        blocks_per_chunk_by_kg=[bpw],
        blocks_per_window_by_kg=[bpw],
        geometries=[geo],
        batches=batches,
        min_block_bytes=geo.block_bytes,
    )
    backend = DsaBackend(
        config=dsa_cfg,
        wq_name="wq0.0",
        queue_ctx=None,
        allocations=[],
        layer_bar_addrs=[],
        layer_bar_ends=[],
        layer_alloc_indices=[],
        release_wq=lambda _w: None,
    )
    backend.group_plans[0] = plan
    backend.priority_queue = pq
    backend.event_gate = gate
    notifier = threading.Thread(
        target=module._run_priority_notifier,
        args=(7, backend, pq),
        name="e2e-notify",
        daemon=True,
    )
    backend.notifier_thread = notifier
    notifier.start()

    attn_desc = SimpleNamespace(
        group_kinds=["full"],
        num_chunks_in_sw=[-1],
        is_full_attention=lambda _og: True,
    )
    kv_mgr = SimpleNamespace(
        num_object_groups=1,
        num_kernel_groups=1,
        object_groups=[SimpleNamespace(kernel_group_indices=[0])],
        get_attn_desc=lambda: attn_desc,
    )
    cache_context = SimpleNamespace(
        device=torch.device("cpu"),
        stream="stream",
        num_layers=num_layers,
        lmcache_tokens_per_chunk=8,
        model_depths=list(range(num_layers)),
        kv_layer_groups_manager=kv_mgr,
        dsa_lock=threading.Lock(),
        dsa_closed=False,
        dsa_backend=backend,
        calculate_num_blocks=lambda tokens, kg: tokens // 4,
        close=lambda: None,
    )
    module._cache_contexts[7] = SimpleNamespace(
        cache_context=cache_context,
        model_name="test-model",
        world_size=1,
        event_backend=evt_backend,
        last_seen=0.0,
    )
    module.register_events(7)

    router = build_server_module_router(
        server_ctx, [LayerwiseServerModule(module)]
    )
    client = _RouterClient(router)
    monkeypatch.setattr(core, "get_event_ipc_backend", lambda device: evt_backend)
    monkeypatch.setattr(core, "wrap_kv_caches", lambda kv_caches: [])
    monkeypatch.setattr(
        "lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer.worker_export_and_register_dsa_bar",
        lambda **kw: SimpleNamespace(close=lambda: None),
    )

    worker_ctx = LayerwiseTransferContext(7, client, model_depths=list(range(num_layers)))
    kv_caches = {f"model.layers.{i}.attn": torch.zeros(1) for i in range(num_layers)}
    worker_ctx.register(kv_caches, "test-model", 1, bpw, 5.0)
    assert worker_ctx.dsa_priority_queue is True

    return {
        "module": module,
        "backend": backend,
        "pq": pq,
        "evt_backend": evt_backend,
        "paged": paged,
        "worker_ctx": worker_ctx,
        "client": client,
        "committed_writes": committed_writes,
        "finished_reads": finished_reads,
        "bus_events": bus_events,
        "missing_on_read": missing_on_read,
    }


def _make_key(req_id: str) -> IPCCacheServerKey:
    return IPCCacheServerKey("test-model", 1, 0, pack_token_ids([1, 2, 3, 4]), 0, 8, req_id)


def test_e2e_priority_store_early_promote_retrieve_and_lock_release(monkeypatch):
    env = _build_priority_server_and_worker(monkeypatch, num_layers=4, batch_layers=2)
    worker_ctx = env["worker_ctx"]
    evt_backend = env["evt_backend"]
    pq = env["pq"]
    paged = env["paged"]
    ref = paged.clone()

    try:
        # 1. Non-blocking P3 store gated on producer_event
        store_future = worker_ctx.submit_store(
            "req-store", _make_key("req-store"), {}, [[2, 5]], "prod-store", 2
        )
        assert isinstance(store_future, LayerwiseStoreFuture)
        assert store_future.query() is False
        assert env["committed_writes"] == []

        evt_backend.ready_events.add("ipc:prod-store")
        _wait_until(lambda: store_future.query())
        assert store_future.result() is True
        assert len(env["committed_writes"]) == 1

        # 2. Early-promote retrieve (async_load_layers=2 -> B0 in P1, B1 in P2)
        paged.zero_()
        evt_backend.ready_events.add("ipc:prod-ret")
        pq.set_paused(True)
        with worker_ctx.retrieve_layers_scope(2):
            ret_future = worker_ctx.submit_retrieve(
                "req-ret", _make_key("req-ret"), {}, [[2, 5]], "prod-ret", 2
            )
        assert isinstance(ret_future, LayerwiseRetrieveFuture)
        assert ret_future.query() is False
        assert list(pq.queue_depths()) == [0, 1, 1, 0]
        assert env["finished_reads"] == []

        # Promote bundle from P1/P2 -> P0 before unpausing
        worker_ctx.promote_bundles([ret_future.call_id])
        assert env["client"].promote_calls == 1
        assert list(pq.queue_depths()) == [2, 0, 0, 0]

        pq.set_paused(False)
        _wait_until(lambda: ret_future.is_layers_ready([0, 1]))
        _wait_until(lambda: ret_future.query())
        assert ret_future.result() is True
        assert len(env["finished_reads"]) == 1

        for layer_idx in range(4):
            for bid in (2, 5):
                assert torch.equal(paged[layer_idx, bid], ref[layer_idx, bid])

        # 3. Missing key in unsafe_read releases L1 read locks immediately
        env["missing_on_read"]["flag"] = True
        with worker_ctx.retrieve_layers_scope(0):
            miss_future = worker_ctx.submit_retrieve(
                "req-miss", _make_key("req-miss"), {}, [[2, 5]], "prod-ret", 2
            )
        assert miss_future.query() is True
        assert miss_future.result() is False
        assert len(env["finished_reads"]) == 2
    finally:
        worker_ctx.close()
        env["backend"].stop_priority_runtime()
        env["module"].close()


def test_e2e_dropped_frame_falls_back_to_query_call_status(monkeypatch):
    env = _build_priority_server_and_worker(monkeypatch, num_layers=4, batch_layers=2)
    worker_ctx = env["worker_ctx"]
    evt_backend = env["evt_backend"]
    module = env["module"]

    try:
        evt_backend.ready_events.add("ipc:prod-1")
        # Drop every frame published by server to simulate ZMQ PUB drop
        monkeypatch.setattr(module, "_publish_frame", lambda _inst, _frame: None)

        store_future = worker_ctx.submit_store(
            "req-s", _make_key("req-s"), {}, [[1, 4]], "prod-1", 2
        )
        store_future._status_poll_interval = 0.02
        _wait_until(lambda: store_future.query())
        assert store_future.result() is True
        assert env["client"].query_status_calls >= 1

        with worker_ctx.retrieve_layers_scope(0):
            ret_future = worker_ctx.submit_retrieve(
                "req-r", _make_key("req-r"), {}, [[1, 4]], "prod-1", 2
            )
        ret_future._status_poll_interval = 0.02
        ret_future.wait_for_layer(3)
        assert ret_future.query() is True
        assert ret_future.result() is True
        assert env["client"].query_status_calls >= 2
    finally:
        worker_ctx.close()
        env["backend"].stop_priority_runtime()
        env["module"].close()


def test_e2e_flush_inflight_stores_promotes_p3_and_shutdown_releases_locks(monkeypatch):
    env = _build_priority_server_and_worker(monkeypatch, num_layers=4, batch_layers=2)
    worker_ctx = env["worker_ctx"]
    evt_backend = env["evt_backend"]
    pq = env["pq"]

    try:
        evt_backend.ready_events.add("ipc:prod-ok")
        pq.set_paused(True)
        store_future = worker_ctx.submit_store(
            "req-s", _make_key("req-s"), {}, [[1, 4]], "prod-ok", 2
        )
        assert list(pq.queue_depths()) == [0, 0, 0, 2]

        def unpause_shortly():
            time.sleep(0.03)
            pq.set_paused(False)

        threading.Thread(target=unpause_shortly, daemon=True).start()
        worker_ctx.flush_inflight_stores()
        assert env["client"].promote_calls == 1
        assert store_future.query() is True
        assert store_future.result() is True

        # Now queue a gated retrieve (producer_event never fires) + shutdown -> locks released!
        with worker_ctx.retrieve_layers_scope(2):
            gated_ret = worker_ctx.submit_retrieve(
                "req-gated", _make_key("req-gated"), {}, [[1, 4]], "never-ready", 2
            )
        assert env["finished_reads"] == []
        env["backend"].stop_priority_runtime()
        _wait_until(lambda: len(env["finished_reads"]) == 1)
        assert gated_ret.result(timeout=2.0) is False
    finally:
        worker_ctx.close()
        env["backend"].stop_priority_runtime()
        env["module"].close()
