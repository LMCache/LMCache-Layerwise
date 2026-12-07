# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import torch

from lmcache_layerwise import _dsa
from lmcache_layerwise.v1.multiprocess import protocol
from lmcache_layerwise.v1.multiprocess.dsa_fd_channel import (
    DsaFdChannelClient,
    DsaFdChannelServer,
    dsa_fd_channel_path,
)
from lmcache_layerwise.v1.multiprocess.dsa_transfer import (
    DsaConfig,
    parse_dsa_config,
)
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import (
    DsaWqManager,
    discover_dedicated_dsa_wqs,
)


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


def _make_mock_dsa_sysfs(root: str) -> None:
    layout = [
        (0, 0),
        (2, 0),
        (4, 0),
        (6, 0),
        (8, 1),
        (10, 1),
        (12, 1),
        (14, 1),
    ]
    for dsa_id, numa in layout:
        dsa_dir = os.path.join(root, f"dsa{dsa_id}")
        os.makedirs(dsa_dir, exist_ok=True)
        with open(os.path.join(dsa_dir, "numa_node"), "w", encoding="utf-8") as f:
            f.write(f"{numa}\n")
        wq_dir = os.path.join(root, f"wq{dsa_id}.0")
        os.makedirs(wq_dir, exist_ok=True)
        attrs = {
            "type": "user",
            "state": "enabled",
            "mode": "dedicated",
            "block_on_fault": "1",
        }
        for key, val in attrs.items():
            with open(os.path.join(wq_dir, key), "w", encoding="utf-8") as f:
                f.write(f"{val}\n")


def test_dsa_config_parsing() -> None:
    saved = {}
    env_keys = [
        "LMCACHE_LAYERWISE_DSA_ENABLE",
        "LMCACHE_LAYERWISE_GDRDRV_DEV",
        "LMCACHE_LAYERWISE_DSA_WQS",
        "LMCACHE_LAYERWISE_DSA_BAR1_FLUSH",
        "LMCACHE_LAYERWISE_DSA_H2D_CROSSOVER_KB",
        "LMCACHE_LAYERWISE_DSA_D2H_CROSSOVER_KB",
    ]
    for key in env_keys:
        saved[key] = os.environ.pop(key, None)

    try:
        cfg_default = parse_dsa_config({})
        assert cfg_default == DsaConfig(
            enable=False,
            gdrdrv_dev="/dev/gdrdrv_xproc",
            wqs="auto",
            bar1_flush=True,
            h2d_crossover_kb=0,
            d2h_crossover_kb=0,
        )

        os.environ["LMCACHE_LAYERWISE_DSA_ENABLE"] = "true"
        os.environ["LMCACHE_LAYERWISE_DSA_WQS"] = "0:wq0.0"
        os.environ["LMCACHE_LAYERWISE_DSA_BAR1_FLUSH"] = "0"
        os.environ["LMCACHE_LAYERWISE_DSA_H2D_CROSSOVER_KB"] = "64"
        cfg_env = parse_dsa_config({})
        assert cfg_env.enable is True
        assert cfg_env.wqs == "0:wq0.0"
        assert cfg_env.bar1_flush is False
        assert cfg_env.h2d_crossover_kb == 64

        cfg_override = parse_dsa_config({"dsa_enable": False, "dsa_bar1_flush": True})
        assert cfg_override.enable is False
        assert cfg_override.bar1_flush is True

        for bad in ({"dsa_enable": "yes"}, {"dsa_h2d_crossover_kb": -1}, {"dsa_d2h_crossover_kb": True}):
            raised = False
            try:
                parse_dsa_config(bad)
            except ValueError:
                raised = True
            assert raised, f"Expected ValueError for {bad}"
    finally:
        for key, val in saved.items():
            if val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = val

    print("[PASS] test_dsa_config_parsing")


def test_dsa_fd_channel_roundtrip_and_unclaimed_cleanup() -> None:
    sock_path = os.path.join(
        "/dev/shm", f"test_dsa_fd_{os.getpid()}_{time.monotonic_ns()}.sock"
    )
    srv = DsaFdChannelServer(sock_path)
    try:
        mode = stat.S_IMODE(os.stat(sock_path).st_mode)
        assert mode == 0o600, f"Expected 0o600, got {oct(mode)}"

        id_claimed = os.urandom(16)
        id_unclaimed = os.urandom(16)
        r1, w1 = os.pipe()
        r2, w2 = os.pipe()
        try:
            with DsaFdChannelClient(sock_path, timeout=5.0) as client:
                client.send(id_claimed, r1)
                client.send(id_unclaimed, r2)
                assert srv.pending_count() == 2
                taken_fd = srv.take(id_claimed)
                try:
                    os.write(w1, b"ok")
                    assert os.read(taken_fd, 2) == b"ok"
                finally:
                    os.close(taken_fd)
                assert srv.pending_count() == 1

            deadline = time.monotonic() + 2.0
            while srv.pending_count() != 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            assert srv.pending_count() == 0, "Unclaimed fd was not cleaned up on disconnect"
        finally:
            os.close(r1)
            os.close(w1)
            os.close(r2)
            os.close(w2)
    finally:
        srv.close()
    assert not os.path.exists(sock_path)
    print("[PASS] test_dsa_fd_channel_roundtrip_and_unclaimed_cleanup")


def test_dsa_wq_manager_numa_spread_and_ebusy_failover() -> None:
    tmp_sysfs = tempfile.mkdtemp(prefix="mock_dsa_sysfs_")
    _make_mock_dsa_sysfs(tmp_sysfs)

    discovered = discover_dedicated_dsa_wqs(tmp_sysfs)
    assert len(discovered) == 8

    busy_set = {"wq4.0"}
    opened: list[str] = []

    def fake_open(wq_name: str):
        if wq_name in busy_set:
            return None
        opened.append(wq_name)
        return SimpleNamespace(wq_name=wq_name)

    def fake_gpu_numa(gpu_idx: int) -> int:
        return 0 if gpu_idx < 4 else 1

    mgr = DsaWqManager(
        "auto",
        sysfs_root=tmp_sysfs,
        gpu_numa_resolver=fake_gpu_numa,
        open_wq_fn=fake_open,
    )

    w0, _ = mgr.acquire(0)
    w1, _ = mgr.acquire(1)
    w2, _ = mgr.acquire(2)
    assert w0 == "wq0.0"
    assert w1 == "wq2.0"
    assert w2 == "wq6.0"  # wq4.0 was EBUSY, skipped to wq6.0 on NUMA 0

    w6, _ = mgr.acquire(6)
    assert w6 == "wq8.0"  # NUMA 1

    mgr.release(w0)
    w3, _ = mgr.acquire(3)
    assert w3 == "wq0.0"

    # Exhaust NUMA 0 (wq0.0, wq2.0, wq6.0 in use, wq4.0 EBUSY) while NUMA 1 has free WQs -> must SIGABRT (no cross-NUMA fallback)
    snippet = f"""
from types import SimpleNamespace
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import DsaWqManager
busy = {{"wq4.0"}}
mgr = DsaWqManager(
    "auto",
    sysfs_root={tmp_sysfs!r},
    gpu_numa_resolver=lambda idx: 0 if idx < 4 else 1,
    open_wq_fn=lambda name: None if name in busy else SimpleNamespace(wq_name=name),
)
mgr.acquire(0)
mgr.acquire(1)
mgr.acquire(2)
mgr.acquire(3)
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == -signal.SIGABRT, f"Expected SIGABRT, got {proc.returncode}: {proc.stderr}"
    assert "[lmcache_layerwise.dsa FATAL]" in proc.stderr

    # Explicit mapping test
    explicit_mgr = DsaWqManager(
        "6:wq12.0,7:wq14.0",
        sysfs_root=tmp_sysfs,
        gpu_numa_resolver=fake_gpu_numa,
        open_wq_fn=fake_open,
    )
    ew6, _ = explicit_mgr.acquire(6)
    ew7, _ = explicit_mgr.acquire(7)
    assert ew6 == "wq12.0" and ew7 == "wq14.0"

    for root_dir, dirs, files in os.walk(tmp_sysfs, topdown=False):
        for name in files:
            os.unlink(os.path.join(root_dir, name))
        for name in dirs:
            os.rmdir(os.path.join(root_dir, name))
    os.rmdir(tmp_sysfs)
    print("[PASS] test_dsa_wq_manager_numa_spread_and_ebusy_failover")


def test_pointer_delta_verification_fail_fast() -> None:
    snippet = """
from types import SimpleNamespace
from lmcache_layerwise.v1.multiprocess.dsa_transfer import _verify_layer_bar_geometry

sd = SimpleNamespace(
    kv_size=1, nl=2, nb=4, bs=16, nh=1, hs=256, element_size=2, block_stride_elems=4096
)
layer_bytes = 4 * 16 * 1 * 256 * 2
kg = SimpleNamespace(layer_indices=[0, 1])
kv_mgr = SimpleNamespace(num_kernel_groups=1, kernel_groups=[kg])
ctx = SimpleNamespace(
    num_layers=2,
    kv_layer_groups_manager=kv_mgr,
    get_engine_kv_format=lambda _idx: 13,
    get_shape_desc=lambda _idx: sd,
    get_kernel_group_kv_pointer_list=lambda _idx: [0x10000000, 0x10000000 + layer_bytes],
)
# Intentionally corrupt layer 1 offset by +64 bytes so worker_delta != server_delta
_verify_layer_bar_geometry(
    ctx,
    alloc_mapped_sizes=[layer_bytes * 4],
    layer_alloc_indices=[0, 0],
    layer_bar_offsets=[0, layer_bytes + 64],
    layer_nbytes=[layer_bytes, layer_bytes],
)
"""
    proc = subprocess.run(
        [sys.executable, "-c", snippet],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    assert proc.returncode == -signal.SIGABRT, f"Expected SIGABRT, got {proc.returncode}: {proc.stderr}"
    assert "Pointer delta mismatch" in proc.stderr
    print("[PASS] test_pointer_delta_verification_fail_fast")


def test_dsa_enable_false_untouched() -> None:
    from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
    from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
        LMCacheDrivenTransferModule,
    )
    from lmcache_layerwise.v1.multiprocess.modules.layerwise_transfer import (
        LayerwiseServerModule,
        LayerwiseTransferModule,
    )

    orig_init = LMCacheDrivenTransferModule.__init__
    LMCacheDrivenTransferModule.__init__ = lambda self, ctx: None  # type: ignore[method-assign]
    try:
        build_ctx = ModuleBuildContext(
            object(),  # type: ignore[arg-type]
            SimpleNamespace(host="127.0.0.1", port=0, enable=[], supported_transfer_mode="lmcache_driven"),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            module_configs={
                LayerwiseTransferModule: {},
                LayerwiseServerModule: {},
            },
        )
        mod = LayerwiseTransferModule.create(build_ctx)
        assert mod.dsa_enabled is False
        assert mod.dsa_fd_server is None
        assert mod.dsa_wq_manager is None
        mod._frames.close()  # type: ignore[union-attr]
    finally:
        LMCacheDrivenTransferModule.__init__ = orig_init  # type: ignore[method-assign]
    print("[PASS] test_dsa_enable_false_untouched")


def test_dsa_lock_blocks_close_until_inflight_finishes() -> None:
    from lmcache_layerwise.v1.multiprocess.dsa_transfer import DsaBackend
    from lmcache_layerwise.v1.platform.devices.cuda.cache_context import (
        GPULayerwiseCacheContext,
    )

    released_wqs: list[str] = []

    class _FakeQueueCtx:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    ctx = object.__new__(GPULayerwiseCacheContext)
    ctx._dsa_enabled = True
    ctx._dsa_lock = threading.Lock()
    ctx._dsa_backend = None
    ctx._dsa_closed = False

    fake_q = _FakeQueueCtx()
    backend = DsaBackend(
        config=DsaConfig(enable=True),
        wq_name="wq12.0",
        queue_ctx=fake_q,
        allocations=[],
        layer_bar_addrs=[0x1000],
        layer_bar_ends=[0x2000],
        layer_alloc_indices=[0],
        release_wq=released_wqs.append,
    )
    ctx.attach_dsa_backend(backend)

    started = threading.Event()
    rounds_done = [0]
    saw_closed = [False]

    def worker_loop() -> None:
        for idx in range(20):
            with ctx.dsa_lock:
                if ctx.dsa_closed or ctx.dsa_backend is None or not ctx.dsa_backend.active:
                    saw_closed[0] = True
                    break
                rounds_done[0] += 1
                if idx == 1:
                    started.set()
                    time.sleep(0.06)
            time.sleep(0.005)

    t = threading.Thread(target=worker_loop)
    t.start()
    assert started.wait(timeout=2.0)

    t0 = time.monotonic()
    with ctx.dsa_lock:
        ctx._dsa_closed = True
        popped = ctx._dsa_backend
        ctx._dsa_backend = None
        to_release = popped.close_resources_locked() if popped is not None else None
    if to_release is not None:
        wq_name, release_fn = to_release
        release_fn(wq_name)
    wait_ms = (time.monotonic() - t0) * 1e3

    t.join(timeout=5.0)
    assert not t.is_alive()
    assert wait_ms >= 40.0, f"Expected close to block on dsa_lock, got {wait_ms:.2f} ms"
    assert saw_closed[0] is True
    assert fake_q.closed is True
    assert released_wqs == ["wq12.0"]
    print(
        f"[PASS] test_dsa_lock_blocks_close_until_inflight_finishes: "
        f"wait={wait_ms:.1f} ms rounds={rounds_done[0]} saw_closed={saw_closed[0]}"
    )


def _server_process_main(
    port: int,
    max_gpu_workers: int,
    dsa_wqs: str,
    dev_path: str,
    cmd_conn,
) -> None:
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
            "batch_layers": 4,
            "dsa_enable": True,
            "gdrdrv_dev": dev_path,
            "dsa_wqs": dsa_wqs,
            "dsa_bar1_flush": True,
        },
    }
    mp_config = MPServerConfig(
        host="127.0.0.1",
        port=port,
        chunk_size=256,
        max_gpu_workers=max_gpu_workers,
        supported_transfer_mode="lmcache_driven",
        server_modules=parse_server_module_specs([json.dumps(spec_dict)]),
    )
    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=128 << 20,
                use_lazy=True,
                init_size_in_bytes=64 << 20,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=600,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    obs_config = ObservabilityConfig()
    req_server, engine = run_cache_server(
        mp_config,
        storage_config,
        obs_config,
        return_engine=True,
        start_prometheus_http_server=False,
    )

    transfer_mod: LayerwiseTransferModule | None = None
    for mod in engine._modules:
        if isinstance(mod, LayerwiseTransferModule):
            transfer_mod = mod
            break
    assert transfer_mod is not None
    assert transfer_mod.dsa_fd_server is not None
    assert transfer_mod.dsa_wq_manager is not None
    sock_path = transfer_mod.dsa_fd_server.path
    cmd_conn.send({"status": "READY", "sock_path": sock_path})

    while True:
        cmd = cmd_conn.recv()
        op = cmd["op"]
        if op == "INSPECT":
            iid = cmd["instance_id"]
            entry = transfer_mod.get_and_touch_context_entry(iid)
            if entry is None:
                cmd_conn.send(
                    {
                        "registered": False,
                        "in_use_wqs": sorted(transfer_mod.dsa_wq_manager.in_use_wqs()),
                        "pending_fds": transfer_mod.dsa_fd_server.pending_count(),
                    }
                )
            else:
                ctx = entry.cache_context
                backend = ctx.dsa_backend
                cmd_conn.send(
                    {
                        "registered": True,
                        "dsa_enabled": ctx.dsa_enabled,
                        "dsa_closed": ctx.dsa_closed,
                        "has_backend": backend is not None,
                        "wq_name": backend.wq_name if backend is not None else "",
                        "num_allocs": len(backend.allocations) if backend is not None else 0,
                        "num_layers": len(backend.layer_bar_addrs) if backend is not None else 0,
                        "in_use_wqs": sorted(transfer_mod.dsa_wq_manager.in_use_wqs()),
                        "pending_fds": transfer_mod.dsa_fd_server.pending_count(),
                    }
                )
        elif op == "DSA_SMOKE_COPY":
            iid = cmd["instance_id"]
            entry = transfer_mod.get_and_touch_context_entry(iid)
            assert entry is not None
            ctx = entry.cache_context
            backend = ctx.dsa_backend
            assert backend is not None
            block_bytes = cmd["block_bytes"]
            host_buf = torch.zeros(block_bytes, dtype=torch.uint8)
            with ctx.dsa_lock:
                assert backend.active
                _dsa.copy_batch(
                    backend.queue_ctx,
                    [host_buf.data_ptr()],
                    [backend.layer_bar_addrs[0]],
                    [block_bytes],
                    False,
                )
            checksum = int(host_buf.sum().item())
            cmd_conn.send({"checksum": checksum})
        elif op == "CONCURRENT_DSA_AND_UNREGISTER":
            iid = cmd["instance_id"]
            block_bytes = cmd["block_bytes"]
            entry = transfer_mod.get_and_touch_context_entry(iid)
            assert entry is not None
            ctx = entry.cache_context
            host_buf = torch.zeros(block_bytes, dtype=torch.uint8)
            started = threading.Event()
            rounds_done = [0]
            saw_closed = [False]
            errors: list[BaseException] = []

            def dsa_loop() -> None:
                try:
                    for round_idx in range(60):
                        with ctx.dsa_lock:
                            if ctx.dsa_closed or ctx.dsa_backend is None or not ctx.dsa_backend.active:
                                saw_closed[0] = True
                                break
                            _dsa.copy_batch(
                                ctx.dsa_backend.queue_ctx,
                                [host_buf.data_ptr()],
                                [ctx.dsa_backend.layer_bar_addrs[0]],
                                [block_bytes],
                                False,
                            )
                            rounds_done[0] += 1
                            if round_idx == 2:
                                started.set()
                                time.sleep(0.05)
                        time.sleep(0.005)
                except BaseException as exc:
                    errors.append(exc)

            worker_t = threading.Thread(target=dsa_loop)
            worker_t.start()
            assert started.wait(timeout=5.0)
            t_unreg0 = time.monotonic()
            transfer_mod.unregister_kv_cache(iid)
            unreg_wait_ms = (time.monotonic() - t_unreg0) * 1e3
            worker_t.join(timeout=10.0)
            assert not worker_t.is_alive()
            assert not errors, f"Concurrent DSA loop error: {errors}"
            cmd_conn.send(
                {
                    "rounds_done": rounds_done[0],
                    "saw_closed": saw_closed[0],
                    "unreg_wait_ms": unreg_wait_ms,
                    "dsa_closed": ctx.dsa_closed,
                    "has_backend": ctx.dsa_backend is not None,
                    "in_use_wqs": sorted(transfer_mod.dsa_wq_manager.in_use_wqs()),
                }
            )
        elif op == "REAP":
            reaped = transfer_mod.reap_stale_instances(
                reap_timeout_s=0.0, registration_grace_s=0.0
            )
            cmd_conn.send(
                {
                    "reaped": reaped,
                    "in_use_wqs": sorted(transfer_mod.dsa_wq_manager.in_use_wqs()),
                }
            )
        elif op == "SHUTDOWN":
            req_server.close()
            engine.close()
            cmd_conn.send({"status": "CLOSED", "sock_exists": os.path.exists(sock_path)})
            return


def _worker_process_main(
    server_url: str,
    gpu_idx: int,
    instance_id: int,
    num_layers: int,
    num_blocks: int,
    cmd_conn,
) -> None:
    from lmcache.v1.multiprocess.transport.zmq_impl import create_request_client
    from lmcache_layerwise.v1.multiprocess.transfer_context.worker_transfer import (
        LayerwiseTransferContext,
    )

    torch.cuda.set_device(gpu_idx)
    block_size = 16
    num_heads = 1
    head_size = 256
    block_bytes = block_size * num_heads * head_size * 2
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

    # Write deterministic bytes to layer 0 block 0 for smoke read verification.
    pattern = torch.arange(block_bytes, dtype=torch.int64) % 251
    pattern_u8 = pattern.to(torch.uint8)
    expected_checksum = int(pattern_u8.sum().item())
    backing.view(torch.uint8)[:block_bytes].copy_(pattern_u8)
    torch.cuda.synchronize()

    client = create_request_client(server_url)
    ctx = LayerwiseTransferContext(
        instance_id=instance_id,
        req_client=client,
        model_depths=depths,
        frames_host="127.0.0.1",
    )

    cmd_conn.send({"status": "INIT", "expected_checksum": expected_checksum, "block_bytes": block_bytes})

    while True:
        cmd = cmd_conn.recv()
        op = cmd["op"]
        if op == "REGISTER":
            ctx.register(
                kv_caches,
                model_name="qwen3-32b-unit",
                world_size=1,
                _blocks_in_chunk=16,
                mq_timeout=30.0,
            )
            state = ctx._dsa_state
            cmd_conn.send(
                {
                    "registered": True,
                    "wq_name": state.wq_name if state is not None else "",
                    "num_allocs": state.num_allocs if state is not None else 0,
                    "num_handles": len(state.mr_handles) if state is not None else 0,
                }
            )
        elif op == "UNREGISTER_AND_CLOSE":
            fut = ctx.unregister()
            if fut is not None:
                fut.result(timeout=15.0)
            ctx.close()
            client.close()
            del kv_caches
            del backing
            torch.cuda.empty_cache()
            cmd_conn.send({"closed": True})
            return
        elif op == "CLOSE_ONLY":
            ctx.close()
            client.close()
            del kv_caches
            del backing
            torch.cuda.empty_cache()
            cmd_conn.send({"closed": True})
            return


def run_full_control_plane_hw(dev_path: str, gpu1: int, gpu2: int) -> None:
    ctx = mp.get_context("spawn")
    port = _find_free_tcp_port()
    server_url = f"tcp://127.0.0.1:{port}"
    srv_parent, srv_child = ctx.Pipe()
    srv_proc = ctx.Process(
        target=_server_process_main,
        args=(port, 2, "auto", dev_path, srv_child),
    )
    srv_proc.start()
    ready = srv_parent.recv()
    assert ready["status"] == "READY"
    sock_path = ready["sock_path"]
    assert sock_path == dsa_fd_channel_path(port)

    try:
        # Scenario 1 & 2: Normal 64-layer dedup register + DSA smoke copy + idempotent re-register + normal unregister
        w1_parent, w1_child = ctx.Pipe()
        w1_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu1, 1001, 64, 128, w1_child),
        )
        w1_proc.start()
        w1_init = w1_parent.recv()
        w1_parent.send({"op": "REGISTER"})
        r1 = w1_parent.recv()
        assert r1["num_allocs"] == 1 and r1["num_handles"] == 1
        assert r1["wq_name"].startswith(("wq8.", "wq10.", "wq12.", "wq14.")), f"Expected NUMA 1 WQ, got {r1}"

        srv_parent.send({"op": "INSPECT", "instance_id": 1001})
        insp1 = srv_parent.recv()
        assert insp1["registered"] and insp1["has_backend"]
        assert insp1["num_allocs"] == 1 and insp1["num_layers"] == 64
        assert insp1["pending_fds"] == 0
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 1 and exp_cnt == 1, f"Expected (1,1), got ({nv_ref},{exp_cnt})"

        srv_parent.send(
            {"op": "DSA_SMOKE_COPY", "instance_id": 1001, "block_bytes": w1_init["block_bytes"]}
        )
        smoke = srv_parent.recv()
        assert smoke["checksum"] == w1_init["expected_checksum"]
        print(f"[PASS] scenario_1_register_and_dsa_smoke: wq={r1['wq_name']} allocs=1 layers=64")

        # Scenario 2: Re-register same instance -> idempotent, old BAR1 & WQ replaced cleanly
        w1_parent.send({"op": "REGISTER"})
        r1_again = w1_parent.recv()
        assert r1_again["num_allocs"] == 1 and r1_again["num_handles"] == 1
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 1 and exp_cnt == 1, f"Re-register leaked refs: ({nv_ref},{exp_cnt})"
        print(f"[PASS] scenario_2_reregister_idempotent: wq={r1_again['wq_name']} counts=({nv_ref},{exp_cnt})")

        w1_parent.send({"op": "UNREGISTER_AND_CLOSE"})
        assert w1_parent.recv()["closed"] is True
        w1_proc.join(timeout=20)
        assert w1_proc.exitcode == 0

        srv_parent.send({"op": "INSPECT", "instance_id": 1001})
        insp_after_unreg = srv_parent.recv()
        assert not insp_after_unreg["registered"]
        assert insp_after_unreg["in_use_wqs"] == []
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0, f"Expected (0,0) after unregister, got ({nv_ref},{exp_cnt})"
        print("[PASS] scenario_1_2_unregister_cleanup: counts=(0,0) in_use_wqs=[]")

        # Scenario 3: Concurrent in-flight DSA copy vs unregister_kv_cache (High Risk 1)
        w3_parent, w3_child = ctx.Pipe()
        w3_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu1, 1003, 16, 128, w3_child),
        )
        w3_proc.start()
        w3_init = w3_parent.recv()
        w3_parent.send({"op": "REGISTER"})
        _ = w3_parent.recv()

        srv_parent.send(
            {
                "op": "CONCURRENT_DSA_AND_UNREGISTER",
                "instance_id": 1003,
                "block_bytes": w3_init["block_bytes"],
            }
        )
        conc = srv_parent.recv()
        assert conc["rounds_done"] >= 3
        assert conc["saw_closed"] is True, f"Expected saw_closed=True, got {conc}"
        assert conc["unreg_wait_ms"] >= 35.0, f"Expected unregister to wait on dsa_lock, got {conc}"
        assert conc["dsa_closed"] is True and conc["has_backend"] is False
        assert conc["in_use_wqs"] == []

        w3_parent.send({"op": "CLOSE_ONLY"})
        assert w3_parent.recv()["closed"] is True
        w3_proc.join(timeout=20)
        assert w3_proc.exitcode == 0
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0, f"Expected (0,0) after concurrent unreg, got ({nv_ref},{exp_cnt})"
        print(
            f"[PASS] scenario_3_concurrent_dsa_vs_unregister: "
            f"rounds={conc['rounds_done']} saw_closed={conc['saw_closed']} "
            f"unreg_wait={conc['unreg_wait_ms']:.1f} ms counts=(0,0)"
        )

        # Scenario 4: Stale reaping via reap_stale_instances -> cache_context.close()
        w4_parent, w4_child = ctx.Pipe()
        w4_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu1, 1004, 16, 128, w4_child),
        )
        w4_proc.start()
        _ = w4_parent.recv()
        w4_parent.send({"op": "REGISTER"})
        _ = w4_parent.recv()

        srv_parent.send({"op": "REAP"})
        reap_res = srv_parent.recv()
        assert 1004 in reap_res["reaped"]
        assert reap_res["in_use_wqs"] == []
        nv_ref, exp_cnt = _read_proc_counts()
        assert exp_cnt == 0, f"Expected active_export_count=0 after reap, got {exp_cnt}"

        w4_parent.send({"op": "CLOSE_ONLY"})
        assert w4_parent.recv()["closed"] is True
        w4_proc.join(timeout=20)
        assert w4_proc.exitcode == 0
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0
        print("[PASS] scenario_4_reap_stale_instances: counts=(0,0) in_use_wqs=[]")

        # Scenario 5: Worker kill -9 while registered, then server reaps cleanly
        w5_parent, w5_child = ctx.Pipe()
        w5_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu1, 1005, 16, 128, w5_child),
        )
        w5_proc.start()
        w5_init = w5_parent.recv()
        w5_parent.send({"op": "REGISTER"})
        _ = w5_parent.recv()

        os.kill(w5_proc.pid, signal.SIGKILL)
        w5_proc.join(timeout=15)
        assert w5_proc.exitcode == -signal.SIGKILL

        # Server BAR1 mapping still survives until reaped (persistent kref)
        srv_parent.send(
            {"op": "DSA_SMOKE_COPY", "instance_id": 1005, "block_bytes": w5_init["block_bytes"]}
        )
        smoke5 = srv_parent.recv()
        assert smoke5["checksum"] == w5_init["expected_checksum"]

        srv_parent.send({"op": "REAP"})
        reap5 = srv_parent.recv()
        assert 1005 in reap5["reaped"]
        assert reap5["in_use_wqs"] == []
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0, f"Expected (0,0) after kill9+reap, got ({nv_ref},{exp_cnt})"
        print("[PASS] scenario_5_worker_kill9_then_reap: counts=(0,0) in_use_wqs=[]")

        # Scenario 6: Dual-GPU concurrent registration on 1 MPCacheServer -> 2 distinct NUMA 1 WQs
        wa_parent, wa_child = ctx.Pipe()
        wb_parent, wb_child = ctx.Pipe()
        wa_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu1, 2001, 16, 128, wa_child),
        )
        wb_proc = ctx.Process(
            target=_worker_process_main,
            args=(server_url, gpu2, 2002, 16, 128, wb_child),
        )
        wa_proc.start()
        wb_proc.start()
        _ = wa_parent.recv()
        _ = wb_parent.recv()
        wa_parent.send({"op": "REGISTER"})
        wb_parent.send({"op": "REGISTER"})
        ra = wa_parent.recv()
        rb = wb_parent.recv()
        assert ra["wq_name"] != rb["wq_name"], f"Dual GPUs got same WQ: {ra}, {rb}"
        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 2 and exp_cnt == 2, f"Expected (2,2), got ({nv_ref},{exp_cnt})"

        wa_parent.send({"op": "UNREGISTER_AND_CLOSE"})
        wb_parent.send({"op": "UNREGISTER_AND_CLOSE"})
        assert wa_parent.recv()["closed"] is True
        assert wb_parent.recv()["closed"] is True
        wa_proc.join(timeout=20)
        wb_proc.join(timeout=20)
        assert wa_proc.exitcode == 0 and wb_proc.exitcode == 0

        nv_ref, exp_cnt = _read_proc_counts()
        assert nv_ref == 0 and exp_cnt == 0
        print(
            f"[PASS] scenario_6_dual_gpu_single_server: "
            f"gpu{gpu1}={ra['wq_name']} gpu{gpu2}={rb['wq_name']} counts=(0,0)"
        )
    finally:
        srv_parent.send({"op": "SHUTDOWN"})
        shut = srv_parent.recv()
        srv_proc.join(timeout=20)
        assert srv_proc.exitcode == 0
        assert shut["status"] == "CLOSED"
        assert shut["sock_exists"] is False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cpu-only", "full"], default="cpu-only")
    parser.add_argument("--dev-path", default="/dev/gdrdrv_xproc")
    parser.add_argument("--gpu1", type=int, default=6)
    parser.add_argument("--gpu2", type=int, default=7)
    args = parser.parse_args()

    test_dsa_config_parsing()
    test_dsa_fd_channel_roundtrip_and_unclaimed_cleanup()
    test_dsa_wq_manager_numa_spread_and_ebusy_failover()
    test_pointer_delta_verification_fail_fast()
    test_dsa_enable_false_untouched()
    test_dsa_lock_blocks_close_until_inflight_finishes()

    if args.mode == "cpu-only":
        print("ALL CPU-ONLY SUB-STEP 3.2 CHECKS PASSED")
        return

    run_full_control_plane_hw(args.dev_path, args.gpu1, args.gpu2)
    print("ALL FULL HARDWARE SUB-STEP 3.2 CHECKS PASSED")


if __name__ == "__main__":
    main()
