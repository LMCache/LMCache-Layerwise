# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
import tempfile
import threading
from types import SimpleNamespace

from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import parse_args
from lmcache_layerwise.v1.multiprocess.dsa_transfer import (
    DsaConfig,
    parse_dsa_config,
)
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import (
    DsaWqInfo,
    DsaWqManager,
    GpuTopologyInfo,
    build_numa_ordered_wq_plan,
    parse_cpu_list,
    parse_pci_root_port,
    pin_current_thread_to_numa,
    read_numa_node_cpus,
)
from lmcache_layerwise.v1.multiprocess.numa_l1 import (
    NUMA_BY_RANK_WRITE_POLICY,
    NumaByRankWritePolicy,
    extract_local_rank,
    install_numa_l1_hooks,
    parse_numa_tag,
    parse_rank_to_numa_map,
)


def test_parse_cpu_list_and_read_numa_node_cpus() -> None:
    assert parse_cpu_list("0-3,8,10-11") == {0, 1, 2, 3, 8, 10, 11}
    assert parse_cpu_list("5") == {5}

    for bad in ("", "3-1", "-1", "1-2-3", "0,"):
        raised = False
        try:
            parse_cpu_list(bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad!r}"

    with tempfile.TemporaryDirectory() as root:
        node0_dir = os.path.join(root, "node0")
        os.makedirs(node0_dir)
        with open(os.path.join(node0_dir, "cpulist"), "w", encoding="utf-8") as handle:
            handle.write("0-3,6-7\n")
        assert read_numa_node_cpus(0, node_sysfs_root=root) == {0, 1, 2, 3, 6, 7}

        missing_raised = False
        try:
            read_numa_node_cpus(1, node_sysfs_root=root)
        except RuntimeError:
            missing_raised = True
        assert missing_raised


def test_parse_numa_tag_and_rank_map() -> None:
    assert parse_numa_tag("numa0") == 0
    assert parse_numa_tag("numa1") == 1
    assert parse_numa_tag("_default") is None
    assert parse_numa_tag("dram0") is None
    assert parse_numa_tag("numa-1") is None

    parsed = parse_rank_to_numa_map("0:0,1:0,2:0,3:0,4:1,5:1,6:1,7:1")
    assert parsed == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 1}

    for bad in ("", "0=0", "0:0,0:1", "-1:0", "0:-1"):
        raised = False
        try:
            parse_rank_to_numa_map(bad)
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for {bad!r}"


def test_numa_by_rank_write_policy_routing_and_fail_fast() -> None:
    rank_map = {0: 0, 1: 0, 2: 0, 3: 0, 4: 1, 5: 1, 6: 1, 7: 1}
    NumaByRankWritePolicy.set_rank_to_numa_map(rank_map)
    try:
        policy = NumaByRankWritePolicy()
        l1_numa0 = SimpleNamespace(
            l1_manager_id=10, config=SimpleNamespace(tag="numa0")
        )
        l1_numa1 = SimpleNamespace(
            l1_manager_id=20, config=SimpleNamespace(tag="numa1")
        )
        managers = [l1_numa0, l1_numa1]

        keys: list[ObjectKey] = []
        for rank in range(8):
            kv_rank = ObjectKey.ComputeKVRank(8, rank, 8, rank)
            key = ObjectKey(ObjectKey.IntHash2Bytes(rank), "Qwen3-32B", kv_rank)
            assert extract_local_rank(key) == rank
            keys.append(key)

        targets = policy.select_write_targets(keys, managers)
        assert set(targets.keys()) == {10, 20}
        assert len(targets[10]) == 4
        assert len(targets[20]) == 4
        for key in targets[10]:
            assert extract_local_rank(key) in {0, 1, 2, 3}
        for key in targets[20]:
            assert extract_local_rank(key) in {4, 5, 6, 7}

        missing_pool_raised = False
        try:
            policy.select_write_targets([keys[4]], [l1_numa0])
        except ValueError:
            missing_pool_raised = True
        assert missing_pool_raised

        bad_tag_raised = False
        try:
            bad_mgr = SimpleNamespace(
                l1_manager_id=30, config=SimpleNamespace(tag="_default")
            )
            policy.select_write_targets([keys[0]], [bad_mgr])
        except ValueError:
            bad_tag_raised = True
        assert bad_tag_raised
    finally:
        NumaByRankWritePolicy.set_rank_to_numa_map(None)


def test_parse_args_to_config_hook_sets_write_policy() -> None:
    install_numa_l1_hooks()

    numa_args = [
        "--eviction-policy",
        "LRU",
        "--l1-manager",
        json.dumps({"type": "DRAM", "tag": "numa0", "size_gb": 1}),
        "--l1-manager",
        json.dumps({"type": "DRAM", "tag": "numa1", "size_gb": 1}),
    ]
    cfg = parse_args(numa_args)
    assert cfg.write_policy == NUMA_BY_RANK_WRITE_POLICY
    assert len(cfg.l1_manager_configs) == 2

    legacy_cfg = parse_args(["--eviction-policy", "LRU", "--l1-size-gb", "1"])
    assert legacy_cfg.write_policy == "default"

    mixed_raised = False
    try:
        parse_args(
            [
                "--eviction-policy",
                "LRU",
                "--l1-manager",
                json.dumps({"type": "DRAM", "tag": "numa0", "size_gb": 1}),
                "--l1-manager",
                json.dumps({"type": "DRAM", "tag": "_default", "size_gb": 1}),
            ]
        )
    except ValueError:
        mixed_raised = True
    assert mixed_raised


def test_dsa_pin_affinity_threads_config_and_thread_pinning() -> None:
    saved = os.environ.pop("LMCACHE_LAYERWISE_DSA_PIN_AFFINITY_THREADS", None)
    try:
        cfg_default = parse_dsa_config({})
        assert cfg_default == DsaConfig()
        assert cfg_default.pin_affinity_threads is False

        os.environ["LMCACHE_LAYERWISE_DSA_PIN_AFFINITY_THREADS"] = "true"
        assert parse_dsa_config({}).pin_affinity_threads is True
        assert parse_dsa_config({"dsa_pin_affinity_threads": False}).pin_affinity_threads is False
    finally:
        if saved is not None:
            os.environ["LMCACHE_LAYERWISE_DSA_PIN_AFFINITY_THREADS"] = saved
        else:
            os.environ.pop("LMCACHE_LAYERWISE_DSA_PIN_AFFINITY_THREADS", None)

    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 2:
        return
    target_cpu = allowed[-1]
    main_before = set(os.sched_getaffinity(0))
    worker_seen: list[set[int]] = []

    with tempfile.TemporaryDirectory() as root:
        node_dir = os.path.join(root, "node0")
        os.makedirs(node_dir)
        with open(os.path.join(node_dir, "cpulist"), "w", encoding="utf-8") as handle:
            handle.write(f"{target_cpu}\n")

        def worker() -> None:
            pin_current_thread_to_numa(0, node_sysfs_root=root)
            worker_seen.append(set(os.sched_getaffinity(0)))

        thread = threading.Thread(target=worker)
        thread.start()
        thread.join()

    assert worker_seen == [{target_cpu}]
    assert set(os.sched_getaffinity(0)) == main_before


def test_numa_ordered_wq_plan_and_deterministic_acquire() -> None:
    assert (
        parse_pci_root_port(
            "/sys/devices/pci0000:35/0000:35:02.0/0000:36:00.0/0000:37:00.0/0000:38:00.0",
            "0000:38:00.0",
        )
        == "0000:35:02.0"
    )
    assert parse_pci_root_port("/tmp/non_pci/0000:38:00.0", "0000:38:00.0") == "0000:38:00.0"

    gpus_tp8 = [
        GpuTopologyInfo(device_index=0, numa_node=0, root_port="0000:35:02.0"),
        GpuTopologyInfo(device_index=1, numa_node=0, root_port="0000:35:02.0"),
        GpuTopologyInfo(device_index=2, numa_node=0, root_port="0000:45:02.0"),
        GpuTopologyInfo(device_index=3, numa_node=0, root_port="0000:45:02.0"),
        GpuTopologyInfo(device_index=4, numa_node=1, root_port="0000:b5:02.0"),
        GpuTopologyInfo(device_index=5, numa_node=1, root_port="0000:b5:02.0"),
        GpuTopologyInfo(device_index=6, numa_node=1, root_port="0000:c5:02.0"),
        GpuTopologyInfo(device_index=7, numa_node=1, root_port="0000:c5:02.0"),
    ]
    wqs_8 = [
        DsaWqInfo(wq_name="wq0.0", dsa_name="dsa0", dsa_id=0, wq_id=0, numa_node=0),
        DsaWqInfo(wq_name="wq2.0", dsa_name="dsa2", dsa_id=2, wq_id=0, numa_node=0),
        DsaWqInfo(wq_name="wq4.0", dsa_name="dsa4", dsa_id=4, wq_id=0, numa_node=0),
        DsaWqInfo(wq_name="wq6.0", dsa_name="dsa6", dsa_id=6, wq_id=0, numa_node=0),
        DsaWqInfo(wq_name="wq8.0", dsa_name="dsa8", dsa_id=8, wq_id=0, numa_node=1),
        DsaWqInfo(wq_name="wq10.0", dsa_name="dsa10", dsa_id=10, wq_id=0, numa_node=1),
        DsaWqInfo(wq_name="wq12.0", dsa_name="dsa12", dsa_id=12, wq_id=0, numa_node=1),
        DsaWqInfo(wq_name="wq14.0", dsa_name="dsa14", dsa_id=14, wq_id=0, numa_node=1),
    ]
    expected_tp8 = {
        0: "wq0.0",
        1: "wq2.0",
        2: "wq4.0",
        3: "wq6.0",
        4: "wq8.0",
        5: "wq10.0",
        6: "wq12.0",
        7: "wq14.0",
    }
    assert build_numa_ordered_wq_plan(gpus_tp8, wqs_8) == expected_tp8

    gpus_tp2 = [
        GpuTopologyInfo(device_index=0, numa_node=0, root_port="0000:35:02.0"),
        GpuTopologyInfo(device_index=1, numa_node=0, root_port="0000:35:02.0"),
    ]
    assert build_numa_ordered_wq_plan(gpus_tp2, wqs_8) == {0: "wq0.0", 1: "wq2.0"}

    with tempfile.TemporaryDirectory() as sysfs_root:
        for info in wqs_8:
            dsa_dir = os.path.join(sysfs_root, info.dsa_name)
            os.makedirs(dsa_dir, exist_ok=True)
            with open(os.path.join(dsa_dir, "numa_node"), "w", encoding="utf-8") as handle:
                handle.write(f"{info.numa_node}\n")
            wq_dir = os.path.join(sysfs_root, info.wq_name)
            os.makedirs(wq_dir, exist_ok=True)
            attrs = {
                "type": "user",
                "state": "enabled",
                "mode": "dedicated",
                "block_on_fault": "1",
            }
            for attr_key, attr_val in attrs.items():
                with open(os.path.join(wq_dir, attr_key), "w", encoding="utf-8") as handle:
                    handle.write(f"{attr_val}\n")

        mgr = DsaWqManager(
            "auto",
            sysfs_root=sysfs_root,
            gpu_numa_resolver=lambda idx: 0 if idx < 4 else 1,
            gpu_topology_resolver=lambda: list(gpus_tp8),
            open_wq_fn=lambda name: SimpleNamespace(wq_name=name),
        )
        arrival_order = [5, 7, 1, 3, 6, 4, 2, 0]
        assigned: dict[int, str] = {}
        for gpu_idx in arrival_order:
            wq_name, _ = mgr.acquire(gpu_idx)
            assigned[gpu_idx] = wq_name
        assert assigned == expected_tp8
