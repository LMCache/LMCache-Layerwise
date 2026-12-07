# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import random
import socket
import time

import torch

from lmcache_layerwise.v1.multiprocess import protocol


def _find_free_tcp_port() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
    finally:
        sock.close()


def _read_proc_counts() -> tuple[int, int]:
    nv_ref = -1
    exp_cnt = -1
    with open("/proc/driver/gdrdrv_xproc/params", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("nv_get_pages_refcount:"):
                nv_ref = int(line.split(":", 1)[1].strip())
            elif line.startswith("active_export_count:"):
                exp_cnt = int(line.split(":", 1)[1].strip())
    return nv_ref, exp_cnt


def test_dsa_ready_leader_future_unit() -> None:
    from lmcache.v1.multiprocess.futures import MessagingFuture
    from lmcache.v1.multiprocess.protocols.server_module import ServerModuleCallResponse
    from lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer import (
        LayerwiseRetrieveFuture,
        _Call,
    )

    class _FakePool:
        def __init__(self) -> None:
            self.waits: list[int] = []

        def wait(self, index: int, stream: object) -> None:
            self.waits.append(index)

    class _FakeEventBackend:
        def import_event(self, handle: bytes, device: object) -> object:
            return ("imported", handle)

        def query_event(self, event: object) -> bool:
            return True

        def synchronize_event(self, event: object, device: object) -> None:
            return None

        def wait_event(self, event: object, stream: object) -> None:
            return None

    # Case 1: frames arrive with DSA_READY_LEADER = -2 -> zero pool.wait calls
    call = _Call()
    raw: MessagingFuture[ServerModuleCallResponse] = MessagingFuture()
    pool = _FakePool()
    fut = LayerwiseRetrieveFuture(
        call,
        raw,
        device=torch.device("cpu"),
        event_backend=_FakeEventBackend(),  # type: ignore[arg-type]
        pool=pool,  # type: ignore[arg-type]
    )
    call.add(protocol.Frame(0, protocol.DSA_READY_LEADER, [0, 1]))
    call.add(protocol.Frame(0, protocol.DSA_READY_LEADER, [2, 3]))
    for layer_idx in range(4):
        assert fut._wait_for_layer(layer_idx) is False
    assert pool.waits == []

    # Case 2: dropped frame -> falls back to RetrieveResponse.leaders containing -2
    call2 = _Call()
    raw2: MessagingFuture[ServerModuleCallResponse] = MessagingFuture()
    resp = protocol.RetrieveResponse(
        b"", True, [protocol.DSA_READY_LEADER, protocol.DSA_READY_LEADER, 2, 2]
    )
    raw2.set_result(
        ServerModuleCallResponse(success=True, payload=protocol.encode(resp), error="")
    )
    pool2 = _FakePool()
    fut2 = LayerwiseRetrieveFuture(
        call2,
        raw2,
        device=torch.device("cpu"),
        event_backend=_FakeEventBackend(),  # type: ignore[arg-type]
        pool=pool2,  # type: ignore[arg-type]
    )
    assert fut2._wait_for_layer(0) is False
    assert fut2._wait_for_layer(1) is False
    assert fut2._wait_for_layer(2) is True
    assert fut2._wait_for_layer(3) is False
    assert pool2.waits == [2]

    # Case 3: uncovered sentinel -1 still raises RuntimeError
    call3 = _Call()
    raw3: MessagingFuture[ServerModuleCallResponse] = MessagingFuture()
    resp3 = protocol.RetrieveResponse(b"", True, [protocol.DSA_READY_LEADER, -1])
    raw3.set_result(
        ServerModuleCallResponse(success=True, payload=protocol.encode(resp3), error="")
    )
    fut3 = LayerwiseRetrieveFuture(
        call3,
        raw3,
        device=torch.device("cpu"),
        event_backend=_FakeEventBackend(),  # type: ignore[arg-type]
        pool=_FakePool(),  # type: ignore[arg-type]
    )
    assert fut3._wait_for_layer(0) is False
    raised = False
    try:
        fut3._wait_for_layer(1)
    except RuntimeError:
        raised = True
    assert raised, "Expected RuntimeError for uncovered sentinel -1"
    print("[PASS] test_dsa_ready_leader_future_unit")


def _server_proc(
    port: int,
    dev_path: str,
    batch_layers: int,
    cmd_conn,
) -> None:
    os.environ["LMCACHE_LAYERWISE_DEBUG"] = "1"
    from lmcache.v1.distributed.config import (
        EvictionConfig,
        L1ManagerConfig,
        L1MemoryManagerConfig,
        StorageManagerConfig,
    )
    from lmcache.v1.mp_observability.config import ObservabilityConfig
    from lmcache.v1.multiprocess.config import MPServerConfig
    from lmcache.v1.multiprocess.ext_server_module import parse_server_module_specs
    from lmcache.v1.multiprocess.server import run_cache_server
    from lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer import (
        LayerwiseTransferModule,
    )

    spec_dict = {
        "module_path": "lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer",
        "config": {
            "batch_layers": batch_layers,
            "dsa_enable": True,
            "gdrdrv_dev": dev_path,
            "dsa_wqs": "auto",
            "dsa_bar1_flush": True,
        },
    }
    mp_config = MPServerConfig(
        host="127.0.0.1",
        port=port,
        chunk_size=256,
        max_gpu_workers=2,
        supported_transfer_mode="lmcache_driven",
        server_modules=parse_server_module_specs([json.dumps(spec_dict)]),
    )
    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=512 << 20,
                use_lazy=True,
                init_size_in_bytes=256 << 20,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=600,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    req_server, engine = run_cache_server(
        mp_config,
        storage_config,
        ObservabilityConfig(),
        return_engine=True,
        start_prometheus_http_server=False,
    )

    transfer_mod = None
    for mod in engine._modules:
        if isinstance(mod, LayerwiseTransferModule):
            transfer_mod = mod
            break
    assert transfer_mod is not None
    cmd_conn.send({"status": "READY"})

    while True:
        cmd = cmd_conn.recv()
        if cmd["op"] == "SHUTDOWN":
            req_server.close()
            engine.close()
            cmd_conn.send({"status": "CLOSED"})
            return


def _worker_proc(
    server_url: str,
    gpu_idx: int,
    instance_id: int,
    cmd_conn,
) -> None:
    os.environ["LMCACHE_LAYERWISE_DEBUG"] = "1"
    from lmcache.v1.multiprocess.custom_types import IPCCacheServerKey
    from lmcache.v1.multiprocess.transport.zmq_impl import create_request_client
    from lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer import (
        LayerwiseTransferContext,
    )

    torch.cuda.set_device(gpu_idx)
    num_layers = 64
    num_blocks = 256
    block_size = 16
    num_heads = 1
    head_size = 256
    chunk_tokens = 256
    blocks_per_chunk = chunk_tokens // block_size
    num_chunks = 4
    total_tokens = num_chunks * chunk_tokens
    layer_elems = num_blocks * block_size * num_heads * head_size

    backing = torch.zeros(
        num_layers * layer_elems, dtype=torch.bfloat16, device=f"cuda:{gpu_idx}"
    )
    kv_caches: dict[str, torch.Tensor] = {}
    depths: list[int] = []
    for layer_idx in range(num_layers):
        start = layer_idx * layer_elems
        layer_tensor = backing[start : start + layer_elems].view(
            num_blocks, block_size, num_heads, head_size
        )
        kv_caches[f"model.layers.{layer_idx}.self_attn.attn"] = layer_tensor
        depths.append(layer_idx)

    # Populate random KV data via GPU stream before recording producer event
    rng = random.Random(20261201)
    store_block_ids = rng.sample(range(num_blocks), num_chunks * blocks_per_chunk)
    torch.manual_seed(42)
    expected_by_layer: list[torch.Tensor] = []
    block_bytes = block_size * num_heads * head_size * 2
    for layer_idx in range(num_layers):
        layer_u8 = (
            kv_caches[f"model.layers.{layer_idx}.self_attn.attn"]
            .view(torch.uint8)
            .view(num_blocks, block_bytes)
        )
        ref = torch.randint(
            0, 256, (len(store_block_ids), block_bytes), dtype=torch.uint8
        )
        expected_by_layer.append(ref)
        ref_gpu = ref.to(device=f"cuda:{gpu_idx}", non_blocking=True)
        idx_gpu = torch.tensor(store_block_ids, dtype=torch.long, device=f"cuda:{gpu_idx}")
        layer_u8.index_copy_(0, idx_gpu, ref_gpu)

    client = create_request_client(server_url)
    ctx = LayerwiseTransferContext(
        instance_id=instance_id,
        req_client=client,
        model_depths=depths,
        frames_host="127.0.0.1",
    )
    ctx.register(
        kv_caches,
        model_name="qwen3-32b-dataplane",
        world_size=1,
        _blocks_in_chunk=blocks_per_chunk,
        mq_timeout=30.0,
    )

    tokens = list(range(100, 100 + total_tokens))
    store_key = IPCCacheServerKey.from_token_ids(
        model_name="qwen3-32b-dataplane",
        world_size=1,
        worker_id=0,
        token_ids=tokens,
        start=0,
        end=total_tokens,
        request_id="req-store-1",
    )
    producer_ev = ctx.create_recorded_event()
    store_fut = ctx.submit_store(
        "req-store-1",
        store_key,
        kv_caches,
        [list(store_block_ids)],
        producer_ev,
        blocks_per_chunk,
    )
    assert store_fut.result(timeout=30.0) is True
    client.end_session("req-store-1").result(timeout=15.0)
    # Wait briefly for finish_write stream callback (5ms drain interval)
    time.sleep(0.05)

    # Round 1: full retrieve into DIFFERENT random blocks + GPU kernel verification (no cudaMemcpy before check)
    retrieve_block_ids = rng.sample(range(num_blocks), num_chunks * blocks_per_chunk)
    backing.view(torch.uint8).fill_(0x5A)
    ret_ev = ctx.create_recorded_event()

    lookup_key = IPCCacheServerKey.from_token_ids(
        model_name="qwen3-32b-dataplane",
        world_size=1,
        worker_id=None,
        token_ids=tokens,
        start=0,
        end=total_tokens,
        request_id="req-ret-1",
        num_kv_readers=1,
    )
    client.lookup(lookup_key, 1).result(timeout=15.0)
    hit_chunks = client.wait_prefetch_status("req-ret-1", 15.0).result(timeout=20.0)
    assert hit_chunks == num_chunks, f"Expected {num_chunks} hit chunks, got {hit_chunks}"

    ret_key = IPCCacheServerKey.from_token_ids(
        model_name="qwen3-32b-dataplane",
        world_size=1,
        worker_id=0,
        token_ids=tokens,
        start=0,
        end=total_tokens,
        request_id="req-ret-1",
    )
    ret_fut = ctx.submit_retrieve(
        "req-ret-1",
        ret_key,
        kv_caches,
        [list(retrieve_block_ids)],
        ret_ev,
        blocks_per_chunk,
        skip_first_n_tokens=0,
    )

    idx_ret_gpu = torch.tensor(retrieve_block_ids, dtype=torch.long, device=f"cuda:{gpu_idx}")
    for layer_idx in range(num_layers):
        ret_fut.wait_for_layer(layer_idx)
        layer_u8 = (
            kv_caches[f"model.layers.{layer_idx}.self_attn.attn"]
            .view(torch.uint8)
            .view(num_blocks, block_bytes)
        )
        got_gpu = layer_u8.index_select(0, idx_ret_gpu)
        ref_gpu = expected_by_layer[layer_idx].to(device=f"cuda:{gpu_idx}")
        if not torch.equal(got_gpu, ref_gpu):
            raise AssertionError(f"Round 1 GPU mismatch at layer {layer_idx}")

    assert ret_fut.result(timeout=30.0) is True
    assert ret_fut._stats is not None
    assert ret_fut._stats.stream_waits == 0, (
        f"Expected 0 GPU stream waits on DSA path, got {ret_fut._stats.stream_waits}"
    )
    assert ret_fut._response is not None
    assert ret_fut._response.leaders == [protocol.DSA_READY_LEADER] * num_layers
    client.end_session("req-ret-1").result(timeout=15.0)

    # Round 2: retrieve with skip_first_n_tokens = 48 (first 3 blocks of chunk 0 must stay sentinel 0x3C)
    skip_tokens = 48
    skip_blocks = skip_tokens // block_size
    backing.view(torch.uint8).fill_(0x3C)
    ret_ev2 = ctx.create_recorded_event()

    lookup_key2 = IPCCacheServerKey.from_token_ids(
        model_name="qwen3-32b-dataplane",
        world_size=1,
        worker_id=None,
        token_ids=tokens,
        start=0,
        end=total_tokens,
        request_id="req-ret-2",
        num_kv_readers=1,
    )
    client.lookup(lookup_key2, 1).result(timeout=15.0)
    hit_chunks2 = client.wait_prefetch_status("req-ret-2", 15.0).result(timeout=20.0)
    assert hit_chunks2 == num_chunks

    ret_key2 = IPCCacheServerKey.from_token_ids(
        model_name="qwen3-32b-dataplane",
        world_size=1,
        worker_id=0,
        token_ids=tokens,
        start=0,
        end=total_tokens,
        request_id="req-ret-2",
    )
    ret_fut2 = ctx.submit_retrieve(
        "req-ret-2",
        ret_key2,
        kv_caches,
        [list(retrieve_block_ids)],
        ret_ev2,
        blocks_per_chunk,
        skip_first_n_tokens=skip_tokens,
    )
    sentinel_gpu = torch.full(
        (skip_blocks, block_bytes), 0x3C, dtype=torch.uint8, device=f"cuda:{gpu_idx}"
    )
    for layer_idx in range(num_layers):
        ret_fut2.wait_for_layer(layer_idx)
        layer_u8 = (
            kv_caches[f"model.layers.{layer_idx}.self_attn.attn"]
            .view(torch.uint8)
            .view(num_blocks, block_bytes)
        )
        got_gpu = layer_u8.index_select(0, idx_ret_gpu)
        ref_gpu = expected_by_layer[layer_idx].to(device=f"cuda:{gpu_idx}")
        if not torch.equal(got_gpu[:skip_blocks], sentinel_gpu):
            raise AssertionError(f"Round 2 skipped prefix overwritten at layer {layer_idx}")
        if not torch.equal(got_gpu[skip_blocks:], ref_gpu[skip_blocks:]):
            raise AssertionError(f"Round 2 suffix mismatch at layer {layer_idx}")

    assert ret_fut2.result(timeout=30.0) is True
    assert ret_fut2._stats is not None and ret_fut2._stats.stream_waits == 0
    client.end_session("req-ret-2").result(timeout=15.0)

    unreg_fut = ctx.unregister()
    if unreg_fut is not None:
        unreg_fut.result(timeout=15.0)
    ctx.close()
    client.close()
    del kv_caches
    del backing
    torch.cuda.empty_cache()

    cmd_conn.send(
        {
            "ok": True,
            "round1_stream_waits": ret_fut._stats.stream_waits,
            "round1_frames": len(ret_fut._call.arrivals or ()),
            "round2_stream_waits": ret_fut2._stats.stream_waits,
            "round2_frames": len(ret_fut2._call.arrivals or ()),
        }
    )


def run_hw_data_plane(dev_path: str, gpu_idx: int) -> None:
    ctx = mp.get_context("spawn")
    port = _find_free_tcp_port()
    server_url = f"tcp://127.0.0.1:{port}"

    srv_parent, srv_child = ctx.Pipe()
    srv_proc = ctx.Process(target=_server_proc, args=(port, dev_path, 4, srv_child))
    srv_proc.start()
    assert srv_parent.recv()["status"] == "READY"

    try:
        w_parent, w_child = ctx.Pipe()
        w_proc = ctx.Process(
            target=_worker_proc,
            args=(server_url, gpu_idx, 3001, w_child),
        )
        w_proc.start()
        deadline = time.monotonic() + 60.0
        while not w_parent.poll(0.2):
            if not w_proc.is_alive():
                raise AssertionError(f"Worker died early with exitcode={w_proc.exitcode}")
            if time.monotonic() > deadline:
                w_proc.kill()
                raise TimeoutError("Timed out waiting for worker")
        res = w_parent.recv()
        w_proc.join(timeout=30)
        assert w_proc.exitcode == 0, f"Worker exited with {w_proc.exitcode}"
        assert res["ok"] is True
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0, f"Expected (0,0), got ({nv_ref},{exp_cnt})"
        print(
            f"[PASS] hw_full_store_lookup_retrieve_dsa: "
            f"round1(stream_waits={res['round1_stream_waits']}, frames={res['round1_frames']}), "
            f"round2_skip48(stream_waits={res['round2_stream_waits']}, frames={res['round2_frames']}), "
            f"counts=(0,0)"
        )
    finally:
        srv_parent.send({"op": "SHUTDOWN"})
        assert srv_parent.recv()["status"] == "CLOSED"
        srv_proc.join(timeout=20)
        assert srv_proc.exitcode == 0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu-only", "full"], default="cpu-only")
    parser.add_argument("--dev-path", default="/dev/gdrdrv_xproc")
    parser.add_argument("--gpu", type=int, default=6)
    args = parser.parse_args()

    test_dsa_ready_leader_future_unit()
    if args.mode == "cpu-only":
        print("ALL CPU-ONLY SUB-STEP 3.3 DATA-PLANE CHECKS PASSED")
        return

    run_hw_data_plane(args.dev_path, args.gpu)
    print("ALL FULL HARDWARE SUB-STEP 3.3 DATA-PLANE CHECKS PASSED")


if __name__ == "__main__":
    main()
