# SPDX-License-Identifier: Apache-2.0
"""Configuration policy for layer-wise dynamic sync/async KV loading."""

# Standard
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
import os

# First Party
from lmcache.logging import init_logger

if TYPE_CHECKING:
    # Third Party
    from vllm.config import VllmConfig

logger = init_logger(__name__)

EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD = "lmcache.layerwise.async_load_threshold"
ENV_ASYNC_LOAD_THRESHOLD = "LMCACHE_LAYERWISE_ASYNC_LOAD_THRESHOLD"
DEFAULT_ASYNC_LOAD_THRESHOLD = 3

EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP = (
    "lmcache.layerwise.async_load_layers_dynamic_map"
)
ENV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP = (
    "LMCACHE_LAYERWISE_ASYNC_LOAD_LAYERS_DYNAMIC_MAP"
)


@dataclass(frozen=True)
class ConcurrencyLayerRule:
    """Concurrency range mapped to leading layers waited before prefill."""

    start: int
    end: int | None
    layers: int


@dataclass(frozen=True)
class AsyncLoadLayerConfig:
    """Policy selecting sync (0), wait-all async (-1), or early-promote (N)
    layers from current request concurrency."""

    rules: tuple[ConcurrencyLayerRule, ...]
    source: str

    def select(self, concurrency: int) -> int:
        if concurrency < 0:
            raise ValueError(f"concurrency must be >= 0, got {concurrency}")
        for rule in self.rules:
            if concurrency >= rule.start and (
                rule.end is None or concurrency <= rule.end
            ):
                return rule.layers
        raise RuntimeError(f"No async load layer rule for concurrency {concurrency}")

    def fallback_async_layers(self) -> int:
        for rule in self.rules:
            if rule.layers != 0:
                return rule.layers
        return -1

    @property
    def uses_early_promotion(self) -> bool:
        for rule in self.rules:
            if rule.layers > 0:
                return True
        return False

    @property
    def has_async_rules(self) -> bool:
        for rule in self.rules:
            if rule.layers != 0:
                return True
        return False

    def downgrade_early_promotion_to_wait_all(self) -> "AsyncLoadLayerConfig":
        downgraded: list[ConcurrencyLayerRule] = []
        for rule in self.rules:
            if rule.layers > 0:
                downgraded.append(
                    ConcurrencyLayerRule(start=rule.start, end=rule.end, layers=-1)
                )
            else:
                downgraded.append(rule)
        return AsyncLoadLayerConfig(rules=tuple(downgraded), source=self.source)

    def format_rules(self) -> str:
        parts: list[str] = []
        for rule in self.rules:
            end_text = "" if rule.end is None else str(rule.end)
            parts.append(f"{rule.start}-{end_text}:{rule.layers}")
        return ",".join(parts)


def parse_dynamic_layer_map(
    specification: str,
    num_layers: int | None = None,
) -> tuple[ConcurrencyLayerRule, ...]:
    if not isinstance(specification, str) or not specification.strip():
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} must be a non-empty string"
        )
    if num_layers is not None and num_layers <= 0:
        raise ValueError(f"num_layers must be > 0, got {num_layers}")

    raw_entries = specification.split(",")
    entries: list[str] = []
    for raw_entry in raw_entries:
        stripped = raw_entry.strip()
        if not stripped:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} must not contain "
                f"empty entries, got {specification!r}"
            )
        entries.append(stripped)

    rules: list[ConcurrencyLayerRule] = []
    expected_start = 0
    for index in range(len(entries)):
        entry = entries[index]
        parts = entry.split(":")
        if len(parts) != 2:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} entries must use "
                f"START-END:LAYERS, got {entry!r}"
            )
        concurrency_range = parts[0].strip()
        layers_text = parts[1].strip()
        try:
            layers = int(layers_text)
        except ValueError as error:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} layer values must "
                f"be integers, got {layers_text!r}"
            ) from error
        if layers < -1:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} layer values must "
                f"be -1, 0, or a positive integer, got {layers}"
            )
        if num_layers is not None and layers >= num_layers:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} layer values must "
                f"be -1 or in [0, {num_layers}), got {layers}"
            )

        range_parts = concurrency_range.split("-")
        if len(range_parts) != 2:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} ranges must use "
                f"START-END:LAYERS, got {entry!r}"
            )
        start_text = range_parts[0].strip()
        end_text = range_parts[1].strip()
        try:
            start = int(start_text)
            end = int(end_text) if end_text else None
        except ValueError as error:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} concurrency bounds "
                f"must be non-negative integers, got {concurrency_range!r}"
            ) from error
        if start < 0 or (end is not None and end < 0):
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} concurrency bounds "
                "must be non-negative"
            )
        if start != expected_start:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} ranges must start "
                f"at 0 and be contiguous; expected start {expected_start}, "
                f"got {start}"
            )
        if end is None:
            if index != len(entries) - 1:
                raise ValueError(
                    f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} open range "
                    "must be the final entry"
                )
        elif end < start:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} range end must "
                f"be at least its start, got {concurrency_range!r}"
            )
        else:
            expected_start = end + 1

        rules.append(ConcurrencyLayerRule(start=start, end=end, layers=layers))

    if rules[-1].end is not None:
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} must end with an "
            "open range such as '7-:16'"
        )
    return tuple(rules)


def build_config_from_threshold(
    threshold: int,
    source: str = "async_load_threshold",
) -> AsyncLoadLayerConfig:
    if isinstance(threshold, bool) or not isinstance(threshold, int):
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be an integer >= -1, "
            f"got {threshold!r}"
        )
    if threshold < -1:
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be >= -1, got {threshold}"
        )
    if threshold < 0:
        return AsyncLoadLayerConfig(
            rules=(ConcurrencyLayerRule(start=0, end=None, layers=0),),
            source=source,
        )
    if threshold == 0:
        return AsyncLoadLayerConfig(
            rules=(ConcurrencyLayerRule(start=0, end=None, layers=-1),),
            source=source,
        )
    return AsyncLoadLayerConfig(
        rules=(
            ConcurrencyLayerRule(start=0, end=threshold, layers=0),
            ConcurrencyLayerRule(start=threshold + 1, end=None, layers=-1),
        ),
        source=source,
    )


def _read_extra_or_env(
    vllm_config: "VllmConfig",
    extra_key: str,
    env_key: str,
) -> tuple[Any, str | None]:
    kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if kv_transfer_config is not None:
        raw = kv_transfer_config.get_from_extra_config(extra_key, None)
        if raw is not None:
            return raw, extra_key
    env_raw = os.environ.get(env_key)
    if env_raw is not None and env_raw.strip():
        return env_raw.strip(), env_key
    return None, None


def _coerce_threshold(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be an integer >= -1, "
            f"got bool {raw!r}"
        )
    if isinstance(raw, int):
        threshold = raw
    elif isinstance(raw, str):
        try:
            threshold = int(raw.strip())
        except ValueError as exc:
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be an integer >= -1, "
                f"got {raw!r}"
            ) from exc
    else:
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be an integer >= -1, "
            f"got {raw!r}"
        )
    if threshold < -1:
        raise ValueError(
            f"{EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD} must be >= -1, got {threshold}"
        )
    return threshold


def parse_async_load_threshold(vllm_config: "VllmConfig") -> int:
    raw, _ = _read_extra_or_env(
        vllm_config,
        EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD,
        ENV_ASYNC_LOAD_THRESHOLD,
    )
    if raw is None:
        return DEFAULT_ASYNC_LOAD_THRESHOLD
    return _coerce_threshold(raw)


def resolve_num_layers(vllm_config: "VllmConfig") -> int | None:
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or parallel_config is None:
        return None
    get_num_layers = getattr(model_config, "get_num_layers", None)
    if get_num_layers is None:
        return None
    return int(get_num_layers(parallel_config))


def parse_async_load_config(
    vllm_config: "VllmConfig",
    num_layers: int | None = None,
) -> AsyncLoadLayerConfig:
    if num_layers is None:
        num_layers = resolve_num_layers(vllm_config)

    dynamic_raw, dynamic_source = _read_extra_or_env(
        vllm_config,
        EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP,
        ENV_ASYNC_LOAD_LAYERS_DYNAMIC_MAP,
    )
    threshold_raw, threshold_source = _read_extra_or_env(
        vllm_config,
        EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD,
        ENV_ASYNC_LOAD_THRESHOLD,
    )

    if dynamic_raw is not None:
        if not isinstance(dynamic_raw, str):
            raise ValueError(
                f"{EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP} must be a string, "
                f"got {dynamic_raw!r}"
            )
        if threshold_raw is not None:
            logger.warning(
                "Ignoring %s=%r because %s=%r is configured",
                threshold_source,
                threshold_raw,
                dynamic_source,
                dynamic_raw,
            )
        rules = parse_dynamic_layer_map(dynamic_raw, num_layers=num_layers)
        return AsyncLoadLayerConfig(rules=rules, source=str(dynamic_source))

    if threshold_raw is not None:
        threshold = _coerce_threshold(threshold_raw)
        return build_config_from_threshold(threshold, source=str(threshold_source))

    return build_config_from_threshold(
        DEFAULT_ASYNC_LOAD_THRESHOLD,
        source="default",
    )
