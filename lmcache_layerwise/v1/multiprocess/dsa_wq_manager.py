# SPDX-License-Identifier: Apache-2.0
"""NUMA-local Intel DSA work-queue discovery and pool management."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Any, Callable, NoReturn
import os
import re
import sys
import threading

# First Party
from lmcache.logging import init_logger

logger = init_logger(__name__)

_DSA_DEV_RE = re.compile(r"^dsa(\d+)$")
_WQ_DEV_RE = re.compile(r"^wq(\d+)\.(\d+)$")
_PCI_HOST_BRIDGE_RE = re.compile(r"^pci[0-9a-fA-F]{4}:[0-9a-fA-F]{2}$")
_PCI_BDF_RE = re.compile(
    r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-9a-fA-F]$"
)


def dsa_fail_fast(message: str) -> NoReturn:
    logger.error("[lmcache_layerwise.dsa FATAL] %s", message)
    sys.stderr.write(f"[lmcache_layerwise.dsa FATAL] {message}\n")
    sys.stderr.flush()
    sys.stdout.flush()
    os.abort()


def _read_sysfs_text(path: str) -> str | None:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return handle.read().strip()
    except OSError:
        return None


def _parse_int(text: str | None) -> int | None:
    if text is None or not text:
        return None
    try:
        return int(text, 0)
    except ValueError:
        return None


@dataclass(frozen=True)
class DsaWqInfo:
    wq_name: str
    dsa_name: str
    dsa_id: int
    wq_id: int
    numa_node: int


@dataclass(frozen=True)
class GpuTopologyInfo:
    device_index: int
    numa_node: int
    root_port: str


def discover_dedicated_dsa_wqs(
    sysfs_root: str = "/sys/bus/dsa/devices",
) -> list[DsaWqInfo]:
    if not os.path.isdir(sysfs_root):
        return []

    dsa_numa_by_id: dict[int, tuple[str, int]] = {}
    entries = os.listdir(sysfs_root)
    for name in entries:
        match = _DSA_DEV_RE.match(name)
        if match is None:
            continue
        dsa_id = int(match.group(1))
        numa_val = _parse_int(
            _read_sysfs_text(os.path.join(sysfs_root, name, "numa_node"))
        )
        if numa_val is None:
            continue
        if numa_val < 0:
            numa_val = 0
        dsa_numa_by_id[dsa_id] = (name, numa_val)

    wqs: list[DsaWqInfo] = []
    for name in entries:
        match = _WQ_DEV_RE.match(name)
        if match is None:
            continue
        dsa_id = int(match.group(1))
        wq_id = int(match.group(2))
        dsa_entry = dsa_numa_by_id.get(dsa_id)
        if dsa_entry is None:
            continue
        wq_dir = os.path.join(sysfs_root, name)
        wq_type = _read_sysfs_text(os.path.join(wq_dir, "type"))
        wq_state = _read_sysfs_text(os.path.join(wq_dir, "state"))
        wq_mode = _read_sysfs_text(os.path.join(wq_dir, "mode"))
        wq_bof = _read_sysfs_text(os.path.join(wq_dir, "block_on_fault"))
        if (
            wq_type != "user"
            or wq_state != "enabled"
            or wq_mode != "dedicated"
            or wq_bof != "1"
        ):
            continue
        wqs.append(
            DsaWqInfo(
                wq_name=name,
                dsa_name=dsa_entry[0],
                dsa_id=dsa_id,
                wq_id=wq_id,
                numa_node=dsa_entry[1],
            )
        )

    wqs.sort(key=lambda info: (info.dsa_id, info.wq_id))
    return wqs


def gpu_pci_bdf(device_index: int) -> str:
    # Third Party
    import torch

    props = torch.cuda.get_device_properties(device_index)
    return (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:"
        f"{props.pci_device_id:02x}.0"
    )


def parse_pci_root_port(real_path: str, fallback_bdf: str) -> str:
    parts = real_path.split(os.sep)
    for index in range(len(parts) - 1):
        if _PCI_HOST_BRIDGE_RE.match(parts[index]) is not None:
            candidate = parts[index + 1]
            if _PCI_BDF_RE.match(candidate) is not None:
                return candidate
    return fallback_bdf


def gpu_pci_root_port(
    device_index: int,
    pci_sysfs_root: str = "/sys/bus/pci/devices",
) -> str:
    bdf = gpu_pci_bdf(device_index)
    real_path = os.path.realpath(os.path.join(pci_sysfs_root, bdf))
    return parse_pci_root_port(real_path, bdf)


def gpu_pci_numa_node(
    device_index: int,
    pci_sysfs_root: str = "/sys/bus/pci/devices",
) -> int:
    bdf = gpu_pci_bdf(device_index)
    numa_path = os.path.join(pci_sysfs_root, bdf, "numa_node")
    numa_val = _parse_int(_read_sysfs_text(numa_path))
    if numa_val is None:
        dsa_fail_fast(
            f"Cannot read NUMA node for cuda:{device_index} at {numa_path}"
        )
    if numa_val < 0:
        return 0
    return numa_val


def discover_gpu_topology(
    pci_sysfs_root: str = "/sys/bus/pci/devices",
) -> list[GpuTopologyInfo]:
    # Third Party
    import torch

    device_count = int(torch.cuda.device_count())
    if device_count <= 0:
        return []
    topology: list[GpuTopologyInfo] = []
    for device_index in range(device_count):
        numa_node = gpu_pci_numa_node(device_index, pci_sysfs_root=pci_sysfs_root)
        root_port = gpu_pci_root_port(device_index, pci_sysfs_root=pci_sysfs_root)
        topology.append(
            GpuTopologyInfo(
                device_index=device_index,
                numa_node=numa_node,
                root_port=root_port,
            )
        )
    return topology


def build_numa_ordered_wq_plan(
    gpus: list[GpuTopologyInfo],
    discovered_wqs: list[DsaWqInfo],
) -> dict[int, str]:
    gpus_by_numa: dict[int, list[GpuTopologyInfo]] = {}
    for gpu in gpus:
        bucket = gpus_by_numa.get(gpu.numa_node)
        if bucket is None:
            gpus_by_numa[gpu.numa_node] = [gpu]
        else:
            bucket.append(gpu)

    wqs_by_numa: dict[int, list[DsaWqInfo]] = {}
    for wq_info in discovered_wqs:
        bucket = wqs_by_numa.get(wq_info.numa_node)
        if bucket is None:
            wqs_by_numa[wq_info.numa_node] = [wq_info]
        else:
            bucket.append(wq_info)

    plan: dict[int, str] = {}
    for numa_node in sorted(gpus_by_numa):
        numa_wqs = list(wqs_by_numa.get(numa_node, []))
        if not numa_wqs:
            continue
        numa_wqs.sort(key=lambda info: (info.wq_id, info.dsa_id))

        by_root_port: dict[str, list[GpuTopologyInfo]] = {}
        for gpu in gpus_by_numa[numa_node]:
            group = by_root_port.get(gpu.root_port)
            if group is None:
                by_root_port[gpu.root_port] = [gpu]
            else:
                group.append(gpu)

        root_port_groups: list[list[GpuTopologyInfo]] = []
        for group in by_root_port.values():
            group.sort(key=lambda item: item.device_index)
            root_port_groups.append(group)
        root_port_groups.sort(
            key=lambda group: (group[0].device_index, group[0].root_port)
        )

        ordered_gpus: list[GpuTopologyInfo] = []
        for group in root_port_groups:
            ordered_gpus.extend(group)

        limit = len(ordered_gpus)
        if len(numa_wqs) < limit:
            limit = len(numa_wqs)
        for idx in range(limit):
            plan[ordered_gpus[idx].device_index] = numa_wqs[idx].wq_name

    return plan


def parse_cpu_list(cpulist: str) -> set[int]:
    cpus: set[int] = set()
    raw = cpulist.strip()
    if not raw:
        raise ValueError("CPU list must not be empty")
    parts = raw.split(",")
    for part in parts:
        token = part.strip()
        if not token:
            raise ValueError(f"Empty token in CPU list: {cpulist!r}")
        if "-" in token:
            bounds = token.split("-")
            if len(bounds) != 2:
                raise ValueError(f"Invalid CPU range {token!r} in {cpulist!r}")
            start = int(bounds[0].strip())
            end = int(bounds[1].strip())
            if start < 0 or end < start:
                raise ValueError(f"Invalid CPU range {token!r} in {cpulist!r}")
            for cpu_id in range(start, end + 1):
                cpus.add(cpu_id)
        else:
            cpu_id = int(token)
            if cpu_id < 0:
                raise ValueError(f"Negative CPU id {token!r} in {cpulist!r}")
            cpus.add(cpu_id)
    return cpus


def read_numa_node_cpus(
    numa_node: int,
    node_sysfs_root: str = "/sys/devices/system/node",
) -> set[int]:
    if numa_node < 0:
        raise ValueError(f"numa_node must be >= 0, got {numa_node}")
    cpulist_path = os.path.join(node_sysfs_root, f"node{numa_node}", "cpulist")
    text = _read_sysfs_text(cpulist_path)
    if text is None or not text:
        raise RuntimeError(f"Cannot read NUMA CPU list at {cpulist_path}")
    return parse_cpu_list(text)


def pin_current_thread_to_numa(
    numa_node: int,
    *,
    node_sysfs_root: str = "/sys/devices/system/node",
    allowed_cpus: set[int] | None = None,
) -> set[int]:
    numa_cpus = read_numa_node_cpus(numa_node, node_sysfs_root=node_sysfs_root)
    current_allowed = (
        set(allowed_cpus)
        if allowed_cpus is not None
        else set(os.sched_getaffinity(0))
    )
    target_cpus: set[int] = set()
    for cpu_id in numa_cpus:
        if cpu_id in current_allowed:
            target_cpus.add(cpu_id)
    if not target_cpus:
        raise RuntimeError(
            f"No overlap between NUMA {numa_node} CPUs and allowed CPUs "
            f"(numa_count={len(numa_cpus)}, allowed_count={len(current_allowed)})"
        )
    os.sched_setaffinity(0, target_cpus)
    return target_cpus


def _parse_wq_spec(
    dsa_wqs: str,
) -> tuple[bool, dict[int, list[str]], list[str]]:
    raw = dsa_wqs.strip()
    if not raw or raw.lower() == "auto":
        return True, {}, []

    by_gpu: dict[int, list[str]] = {}
    flat: list[str] = []
    tokens = raw.split(",")
    for token in tokens:
        item = token.strip()
        if not item:
            continue
        if ":" in item:
            gpu_part, wq_part = item.split(":", 1)
            gpu_idx = int(gpu_part.strip())
            wq_name = wq_part.strip()
            if not wq_name:
                raise ValueError(f"Empty WQ name in dsa_wqs entry {item!r}")
            existing = by_gpu.get(gpu_idx)
            if existing is None:
                by_gpu[gpu_idx] = [wq_name]
            else:
                existing.append(wq_name)
        else:
            flat.append(item)
    if by_gpu and flat:
        raise ValueError(
            f"dsa_wqs cannot mix 'gpu:wq' mappings and plain WQ names: {dsa_wqs!r}"
        )
    return False, by_gpu, flat


def _default_open_wq(wq_name: str) -> Any:
    # First Party
    from lmcache_layerwise import _dsa

    return _dsa.DsaQueueContext.try_open(wq_name)


class DsaWqManager:
    """Thread-safe pool of dedicated NUMA-local Intel DSA work queues."""

    def __init__(
        self,
        dsa_wqs: str = "auto",
        *,
        sysfs_root: str = "/sys/bus/dsa/devices",
        pci_sysfs_root: str = "/sys/bus/pci/devices",
        gpu_numa_resolver: Callable[[int], int] | None = None,
        gpu_topology_resolver: Callable[[], list[GpuTopologyInfo]] | None = None,
        open_wq_fn: Callable[[str], Any] | None = None,
    ) -> None:
        self._dsa_wqs_spec = dsa_wqs
        self._sysfs_root = sysfs_root
        self._pci_sysfs_root = pci_sysfs_root
        self._gpu_numa_resolver = gpu_numa_resolver
        self._open_wq_fn = open_wq_fn if open_wq_fn is not None else _default_open_wq
        self._is_auto, self._explicit_by_gpu, self._explicit_flat = _parse_wq_spec(
            dsa_wqs
        )
        self._discovered = discover_dedicated_dsa_wqs(sysfs_root)
        self._wq_info_by_name: dict[str, DsaWqInfo] = {}
        for info in self._discovered:
            self._wq_info_by_name[info.wq_name] = info
        self._lock = threading.Lock()
        self._in_use: set[str] = set()
        self._auto_plan: dict[int, str] = {}
        self._auto_plan_by_wq: dict[str, int] = {}

        if self._is_auto and not self._discovered:
            dsa_fail_fast(
                f"No enabled dedicated user Intel DSA work queues with "
                f"block_on_fault=1 found under {sysfs_root}"
            )
        if self._is_auto:
            gpu_topology: list[GpuTopologyInfo] = []
            if gpu_topology_resolver is not None:
                gpu_topology = gpu_topology_resolver()
            elif gpu_numa_resolver is None:
                gpu_topology = discover_gpu_topology(pci_sysfs_root=pci_sysfs_root)
            if gpu_topology:
                self._auto_plan = build_numa_ordered_wq_plan(
                    gpu_topology, self._discovered
                )
                for gpu_idx, planned_wq in self._auto_plan.items():
                    self._auto_plan_by_wq[planned_wq] = gpu_idx
                topo_by_gpu: dict[int, GpuTopologyInfo] = {}
                for item in gpu_topology:
                    topo_by_gpu[item.device_index] = item
                plan_parts: list[str] = []
                for gpu_idx in sorted(self._auto_plan):
                    planned_wq = self._auto_plan[gpu_idx]
                    gpu_info = topo_by_gpu[gpu_idx]
                    plan_parts.append(
                        f"cuda:{gpu_idx}->{planned_wq}"
                        f"(root_port={gpu_info.root_port},numa={gpu_info.numa_node})"
                    )
                logger.info(
                    "DsaWqManager NUMA-ordered auto plan: %s",
                    ", ".join(plan_parts),
                )
        logger.info(
            "DsaWqManager initialized (spec=%r): discovered %d dedicated WQ(s): %s",
            dsa_wqs,
            len(self._discovered),
            self._format_discovered(),
        )

    def _format_discovered(self) -> str:
        parts: list[str] = []
        for info in self._discovered:
            parts.append(f"{info.wq_name}(numa={info.numa_node})")
        return ", ".join(parts)

    def _resolve_gpu_numa(self, device_index: int) -> int:
        if self._gpu_numa_resolver is not None:
            return self._gpu_numa_resolver(device_index)
        return gpu_pci_numa_node(device_index, self._pci_sysfs_root)

    def resolve_gpu_numa(self, device_index: int) -> int:
        return self._resolve_gpu_numa(device_index)

    def _auto_candidates_locked(
        self, numa_node: int, device_index: int
    ) -> list[str]:
        dsa_use_count: dict[str, int] = {}
        for used_wq in self._in_use:
            info = self._wq_info_by_name.get(used_wq)
            if info is not None:
                dsa_use_count[info.dsa_name] = dsa_use_count.get(info.dsa_name, 0) + 1

        preferred_wq = self._auto_plan.get(device_index)
        same_numa: list[DsaWqInfo] = []
        for info in self._discovered:
            if info.numa_node != numa_node:
                continue
            if info.wq_name in self._in_use:
                continue
            same_numa.append(info)

        def _candidate_rank(info: DsaWqInfo) -> tuple[int, int, int, int, int]:
            is_not_preferred = 0 if info.wq_name == preferred_wq else 1
            owner_gpu = self._auto_plan_by_wq.get(info.wq_name)
            reserved_for_other = (
                1 if (owner_gpu is not None and owner_gpu != device_index) else 0
            )
            return (
                is_not_preferred,
                dsa_use_count.get(info.dsa_name, 0),
                reserved_for_other,
                info.dsa_id,
                info.wq_id,
            )

        same_numa.sort(key=_candidate_rank)
        result: list[str] = []
        for info in same_numa:
            result.append(info.wq_name)
        return result

    def acquire(self, device_index: int) -> tuple[str, Any]:
        numa_node: int | None = None
        if self._is_auto:
            numa_node = self._resolve_gpu_numa(device_index)

        with self._lock:
            if self._is_auto:
                assert numa_node is not None
                candidates = self._auto_candidates_locked(numa_node, device_index)
            elif self._explicit_by_gpu:
                configured = self._explicit_by_gpu.get(device_index)
                if not configured:
                    dsa_fail_fast(
                        f"No explicit DSA WQ configured for cuda:{device_index} "
                        f"in dsa_wqs={self._dsa_wqs_spec!r}"
                    )
                candidates = []
                for wq_name in configured:
                    if wq_name not in self._in_use:
                        candidates.append(wq_name)
            else:
                candidates = []
                for wq_name in self._explicit_flat:
                    if wq_name not in self._in_use:
                        candidates.append(wq_name)

            tried_busy: list[str] = []
            for wq_name in candidates:
                queue_ctx = self._open_wq_fn(wq_name)
                if queue_ctx is None:
                    tried_busy.append(wq_name)
                    logger.warning(
                        "DSA WQ %s returned EBUSY for cuda:%d; trying next candidate",
                        wq_name,
                        device_index,
                    )
                    continue
                self._in_use.add(wq_name)
                logger.info(
                    "Assigned DSA WQ %s to cuda:%d (numa=%s)",
                    wq_name,
                    device_index,
                    numa_node,
                )
                return wq_name, queue_ctx

        dsa_fail_fast(
            f"Failed to acquire any dedicated Intel DSA WQ for cuda:{device_index} "
            f"(numa={numa_node}, spec={self._dsa_wqs_spec!r}, "
            f"candidates={candidates}, busy={tried_busy}, in_use={sorted(self._in_use)})"
        )

    def release(self, wq_name: str) -> None:
        with self._lock:
            self._in_use.discard(wq_name)
        logger.info("Released DSA WQ %s back to pool", wq_name)

    def in_use_wqs(self) -> set[str]:
        with self._lock:
            return set(self._in_use)
