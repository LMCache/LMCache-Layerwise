# SPDX-License-Identifier: Apache-2.0
"""NUMA-aware multi-L1 write routing and DRAM allocator hooks for LMCache-Layerwise."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from typing import Any
import os
import re
import sys
import threading

# First Party
from lmcache import torch_dev
from lmcache.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.write_policy import (
    WritePolicy,
    get_registered_write_policies,
    register_write_policy,
)
from lmcache.v1.memory_allocators.lazy_memory_allocator import LazyMemoryAllocator
from lmcache.v1.memory_allocators.mixed_memory_allocator import MixedMemoryAllocator
from lmcache.v1.memory_management import MemoryAllocatorInterface
from lmcache.v1.system_detection import NUMAMapping
from lmcache_layerwise.v1.multiprocess.dsa_wq_manager import (
    gpu_pci_numa_node,
    pin_current_thread_to_numa,
)

logger = init_logger(__name__)

NUMA_BY_RANK_WRITE_POLICY = "numa_by_rank"
ENV_NUMA_RANK_MAP = "LMCACHE_LAYERWISE_NUMA_RANK_MAP"

_NUMA_TAG_RE = re.compile(r"^numa(\d+)$")
_PENDING_NUMA_TLS = threading.local()
_HOOK_LOCK = threading.Lock()
_HOOKS_INSTALLED = False


def parse_numa_tag(tag: str) -> int | None:
    match = _NUMA_TAG_RE.match(tag.strip())
    if match is None:
        return None
    return int(match.group(1))


def parse_rank_to_numa_map(spec: str) -> dict[int, int]:
    raw = spec.strip()
    if not raw:
        raise ValueError("NUMA rank map must not be empty")
    mapping: dict[int, int] = {}
    items = raw.split(",")
    for item in items:
        entry = item.strip()
        if not entry:
            continue
        if ":" not in entry:
            raise ValueError(f"Expected 'rank:numa' entry, got {entry!r} in {spec!r}")
        rank_text, numa_text = entry.split(":", 1)
        rank = int(rank_text.strip())
        numa_id = int(numa_text.strip())
        if rank < 0 or numa_id < 0:
            raise ValueError(f"Rank and NUMA node must be >= 0, got {entry!r}")
        if rank in mapping:
            raise ValueError(f"Duplicate rank {rank} in {spec!r}")
        mapping[rank] = numa_id
    if not mapping:
        raise ValueError(f"NUMA rank map contains no entries: {spec!r}")
    return mapping


def detect_rank_to_numa_map(
    pci_sysfs_root: str = "/sys/bus/pci/devices",
) -> dict[int, int]:
    # Third Party
    import torch

    device_count = torch.cuda.device_count()
    if device_count <= 0:
        raise RuntimeError("Cannot detect GPU NUMA topology: no CUDA devices visible")
    mapping: dict[int, int] = {}
    for device_index in range(device_count):
        mapping[device_index] = gpu_pci_numa_node(
            device_index, pci_sysfs_root=pci_sysfs_root
        )
    return mapping


def resolve_rank_to_numa_map(
    override_map: Mapping[int, int] | None = None,
    *,
    pci_sysfs_root: str = "/sys/bus/pci/devices",
) -> dict[int, int]:
    if override_map is not None:
        resolved: dict[int, int] = {}
        for rank, numa_id in override_map.items():
            resolved[int(rank)] = int(numa_id)
        if not resolved:
            raise ValueError("override_map must not be empty")
        return resolved
    env_spec = os.environ.get(ENV_NUMA_RANK_MAP)
    if env_spec is not None and env_spec.strip():
        return parse_rank_to_numa_map(env_spec)
    return detect_rank_to_numa_map(pci_sysfs_root=pci_sysfs_root)


def extract_local_rank(key: ObjectKey) -> int:
    return int(key.kv_rank) & 0xFF


def _make_fixed_numa_mapping(target_numa_id: int) -> NUMAMapping:
    gpu_to_numa: dict[int, int] = {0: target_numa_id}
    if torch_dev.is_available():
        current_dev = int(torch_dev.current_device())
        gpu_to_numa[current_dev] = target_numa_id
        device_count = int(torch_dev.device_count())
        for dev_idx in range(device_count):
            gpu_to_numa[dev_idx] = target_numa_id
    return NUMAMapping(gpu_to_numa_mapping=gpu_to_numa)


class NumaByRankWritePolicy(WritePolicy):
    """Route each ObjectKey write to the L1 manager tagged with its GPU NUMA node."""

    _rank_to_numa_override: dict[int, int] | None = None

    @classmethod
    def set_rank_to_numa_map(cls, mapping: Mapping[int, int] | None) -> None:
        if mapping is None:
            cls._rank_to_numa_override = None
            return
        copied: dict[int, int] = {}
        for rank, numa_id in mapping.items():
            copied[int(rank)] = int(numa_id)
        cls._rank_to_numa_override = copied

    def __init__(self) -> None:
        self._rank_to_numa: dict[int, int] | None = None

    def _get_rank_to_numa(self) -> dict[int, int]:
        if self._rank_to_numa is None:
            self._rank_to_numa = resolve_rank_to_numa_map(
                self._rank_to_numa_override
            )
            logger.info(
                "NumaByRankWritePolicy resolved rank->NUMA map: %s",
                self._rank_to_numa,
            )
        return self._rank_to_numa

    def select_write_targets(
        self,
        keys: list[ObjectKey],
        l1_managers: list[L1ManagerInterface],
    ) -> dict[int, list[ObjectKey]]:
        if not keys:
            return {}

        numa_to_l1_id: dict[int, int] = {}
        for manager in l1_managers:
            tag = manager.config.tag
            numa_id = parse_numa_tag(tag)
            if numa_id is None:
                raise ValueError(
                    f"NumaByRankWritePolicy requires all L1 tags to match "
                    f"'numa<N>', got {tag!r}"
                )
            if numa_id in numa_to_l1_id:
                raise ValueError(
                    f"Duplicate L1 manager for NUMA node {numa_id} (tag={tag!r})"
                )
            numa_to_l1_id[numa_id] = manager.l1_manager_id

        rank_to_numa = self._get_rank_to_numa()
        targets: dict[int, list[ObjectKey]] = {}
        for key in keys:
            local_rank = extract_local_rank(key)
            target_numa = rank_to_numa.get(local_rank)
            if target_numa is None:
                raise ValueError(
                    f"No NUMA node mapped for local_rank={local_rank} "
                    f"(kv_rank={key.kv_rank:#x}, rank_to_numa={rank_to_numa})"
                )
            owner_id = numa_to_l1_id.get(target_numa)
            if owner_id is None:
                raise ValueError(
                    f"No L1 manager configured for NUMA node {target_numa} "
                    f"(local_rank={local_rank}, available_numas={sorted(numa_to_l1_id)})"
                )
            bucket = targets.get(owner_id)
            if bucket is None:
                targets[owner_id] = [key]
            else:
                bucket.append(key)
        return targets


def _apply_numa_write_policy(storage_manager_config: Any) -> Any:
    l1_configs = storage_manager_config.l1_manager_configs
    numa_tags: list[int] = []
    non_numa_tags: list[str] = []
    for l1_cfg in l1_configs:
        numa_id = parse_numa_tag(l1_cfg.tag)
        if numa_id is None:
            non_numa_tags.append(l1_cfg.tag)
        else:
            numa_tags.append(numa_id)

    if not numa_tags:
        return storage_manager_config

    if non_numa_tags:
        raise ValueError(
            f"Cannot mix NUMA-tagged L1 managers (numa{numa_tags}) with "
            f"non-NUMA L1 managers ({non_numa_tags})"
        )

    storage_manager_config.write_policy = NUMA_BY_RANK_WRITE_POLICY
    tag_names: list[str] = []
    for l1_cfg in l1_configs:
        tag_names.append(l1_cfg.tag)
    logger.info(
        "Enabled %s write policy across NUMA L1 pools: %s",
        NUMA_BY_RANK_WRITE_POLICY,
        tag_names,
    )
    return storage_manager_config


def install_numa_l1_hooks(
    *,
    rank_to_numa: Mapping[int, int] | None = None,
    node_sysfs_root: str = "/sys/devices/system/node",
    pin_init_threads: bool = True,
) -> None:
    global _HOOKS_INSTALLED

    # First Party
    import lmcache.v1.distributed.config as distributed_config_mod
    import lmcache.v1.distributed.l1_manager.dram as dram_mod
    import lmcache.v1.distributed.memory_manager.l1_memory_manager as l1_mem_mod

    with _HOOK_LOCK:
        if rank_to_numa is not None:
            NumaByRankWritePolicy.set_rank_to_numa_map(rank_to_numa)

        if NUMA_BY_RANK_WRITE_POLICY not in get_registered_write_policies():
            register_write_policy(NUMA_BY_RANK_WRITE_POLICY, NumaByRankWritePolicy)

        if _HOOKS_INSTALLED:
            return

        orig_parse_args_to_config = distributed_config_mod.parse_args_to_config

        def wrapped_parse_args_to_config(args: Any) -> Any:
            config = orig_parse_args_to_config(args)
            return _apply_numa_write_policy(config)

        distributed_config_mod.parse_args_to_config = wrapped_parse_args_to_config
        http_server_mod = sys.modules.get("lmcache.v1.multiprocess.http_server")
        if http_server_mod is not None and hasattr(
            http_server_mod, "parse_args_to_config"
        ):
            setattr(
                http_server_mod,
                "parse_args_to_config",
                wrapped_parse_args_to_config,
            )

        orig_create_memory_allocator = l1_mem_mod.create_memory_allocator

        def wrapped_create_memory_allocator(
            config: L1MemoryManagerConfig,
        ) -> MemoryAllocatorInterface:
            target_numa = getattr(_PENDING_NUMA_TLS, "numa_id", None)
            if target_numa is None:
                return orig_create_memory_allocator(config)

            numa_mapping = _make_fixed_numa_mapping(target_numa)
            if config.use_lazy:
                allocator: MemoryAllocatorInterface = LazyMemoryAllocator(
                    config.init_size_in_bytes,
                    config.size_in_bytes,
                    config.align_bytes,
                    numa_mapping=numa_mapping,
                    mlock=config.mlock,
                )
                base_ptr = allocator.get_underlying_buffer().data_ptr()
            else:
                if config.shm_name:
                    raise ValueError(
                        "NUMA-bound DRAM L1 manager cannot be combined with shm_name"
                    )
                allocator = MixedMemoryAllocator(
                    config.size_in_bytes,
                    align_bytes=config.align_bytes,
                    use_hugepages=config.use_hugepages,
                    numa_mapping=numa_mapping,
                )
                base_ptr = allocator.buffer.data_ptr()

            logger.info(
                "Allocated NUMA-bound DRAM L1 pool on numa%d "
                "(use_lazy=%s, size_bytes=%d, base_ptr=%#x)",
                target_numa,
                config.use_lazy,
                config.size_in_bytes,
                base_ptr,
            )
            return allocator

        l1_mem_mod.create_memory_allocator = wrapped_create_memory_allocator

        orig_dram_init = dram_mod.DramL1Manager.__init__

        def wrapped_dram_init(self: Any, config: L1ManagerConfig) -> None:
            target_numa = parse_numa_tag(config.tag)
            if target_numa is None:
                orig_dram_init(self, config)
                return

            prev_numa = getattr(_PENDING_NUMA_TLS, "numa_id", None)
            prev_affinity: set[int] | None = None
            _PENDING_NUMA_TLS.numa_id = target_numa
            try:
                if pin_init_threads:
                    prev_affinity = set(os.sched_getaffinity(0))
                    pinned = pin_current_thread_to_numa(
                        target_numa, node_sysfs_root=node_sysfs_root
                    )
                    logger.info(
                        "Pinned DramL1Manager init and expand thread for tag=%s "
                        "to NUMA %d (%d CPUs)",
                        config.tag,
                        target_numa,
                        len(pinned),
                    )
                orig_dram_init(self, config)
            finally:
                _PENDING_NUMA_TLS.numa_id = prev_numa
                if prev_affinity is not None:
                    os.sched_setaffinity(0, prev_affinity)

        dram_mod.DramL1Manager.__init__ = wrapped_dram_init
        _HOOKS_INSTALLED = True
        logger.info("Installed LMCache-Layerwise NUMA L1 hooks")
