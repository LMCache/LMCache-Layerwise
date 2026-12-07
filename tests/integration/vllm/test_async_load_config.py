# SPDX-License-Identifier: Apache-2.0
"""Unit tests for layer-wise dynamic sync/async KV load configuration."""

# Standard
from types import SimpleNamespace

# Third Party
import pytest

# First Party
from lmcache_layerwise.integration.vllm.async_load_config import (
    EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP,
    EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD,
    ConcurrencyLayerRule,
    build_config_from_threshold,
    parse_async_load_config,
    parse_dynamic_layer_map,
)


def _make_vllm_config(
    extra: dict[str, object] | None = None,
    num_layers: int | None = 64,
) -> SimpleNamespace:
    extra_map = {} if extra is None else dict(extra)
    model_config = (
        None
        if num_layers is None
        else SimpleNamespace(get_num_layers=lambda parallel_cfg: num_layers)
    )
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            get_from_extra_config=lambda key, default=None: extra_map.get(key, default)
        ),
        model_config=model_config,
        parallel_config=SimpleNamespace(),
    )


def test_parse_dynamic_layer_map_valid_ranges():
    rules = parse_dynamic_layer_map("0-3:0,4-6:8,7-:16", num_layers=64)
    assert rules == (
        ConcurrencyLayerRule(start=0, end=3, layers=0),
        ConcurrencyLayerRule(start=4, end=6, layers=8),
        ConcurrencyLayerRule(start=7, end=None, layers=16),
    )

    wait_all_rules = parse_dynamic_layer_map("0-3:0,4-:-1", num_layers=64)
    assert wait_all_rules == (
        ConcurrencyLayerRule(start=0, end=3, layers=0),
        ConcurrencyLayerRule(start=4, end=None, layers=-1),
    )

    sync_only_rules = parse_dynamic_layer_map("0-:0", num_layers=64)
    assert sync_only_rules == (ConcurrencyLayerRule(start=0, end=None, layers=0),)


@pytest.mark.parametrize(
    "bad_spec",
    [
        "",
        "   ",
        "0-3:0,",
        "0-3",
        "0-3:abc",
        "0-3:-2",
        "0-3:64",
        "0-3:100",
        "1-:8",
        "0-2:0,4-:8",
        "0-3:0,3-:8",
        "0-3:0,4-6:8",
        "0-:0,1-:8",
        "3-1:0",
        "-1-3:0",
        "0-a:8",
    ],
)
def test_parse_dynamic_layer_map_rejects_invalid_specs(bad_spec):
    with pytest.raises(ValueError):
        parse_dynamic_layer_map(bad_spec, num_layers=64)


def test_config_selection_fallback_and_downgrade():
    cfg = parse_async_load_config(
        _make_vllm_config(
            {EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP: "0-3:0,4-6:8,7-:16"}
        )
    )
    assert cfg.uses_early_promotion is True
    assert cfg.has_async_rules is True
    assert cfg.format_rules() == "0-3:0,4-6:8,7-:16"
    assert cfg.select(0) == 0
    assert cfg.select(3) == 0
    assert cfg.select(4) == 8
    assert cfg.select(6) == 8
    assert cfg.select(7) == 16
    assert cfg.select(48) == 16
    assert cfg.fallback_async_layers() == 8

    downgraded = cfg.downgrade_early_promotion_to_wait_all()
    assert downgraded.uses_early_promotion is False
    assert downgraded.has_async_rules is True
    assert downgraded.format_rules() == "0-3:0,4-6:-1,7-:-1"
    assert downgraded.select(4) == -1
    assert downgraded.select(16) == -1
    assert downgraded.fallback_async_layers() == -1

    with pytest.raises(ValueError):
        cfg.select(-1)


def test_threshold_and_precedence_with_env_fallback(monkeypatch):
    monkeypatch.delenv("LMCACHE_LAYERWISE_ASYNC_LOAD_THRESHOLD", raising=False)
    monkeypatch.delenv(
        "LMCACHE_LAYERWISE_ASYNC_LOAD_LAYERS_DYNAMIC_MAP", raising=False
    )

    default_cfg = parse_async_load_config(_make_vllm_config())
    assert default_cfg.format_rules() == "0-3:0,4-:-1"
    assert default_cfg.uses_early_promotion is False

    sync_only = build_config_from_threshold(-1)
    assert sync_only.format_rules() == "0-:0"
    assert sync_only.has_async_rules is False

    always_async = build_config_from_threshold(0)
    assert always_async.format_rules() == "0-:-1"
    assert always_async.select(0) == -1

    monkeypatch.setenv(
        "LMCACHE_LAYERWISE_ASYNC_LOAD_LAYERS_DYNAMIC_MAP", "0-2:0,3-:12"
    )
    env_cfg = parse_async_load_config(_make_vllm_config())
    assert env_cfg.format_rules() == "0-2:0,3-:12"

    precedence_cfg = parse_async_load_config(
        _make_vllm_config(
            {
                EXTRA_CONFIG_ASYNC_LOAD_THRESHOLD: 5,
                EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP: "0-1:0,2-:8",
            }
        )
    )
    assert precedence_cfg.format_rules() == "0-1:0,2-:8"

    with pytest.raises(ValueError):
        parse_async_load_config(
            _make_vllm_config({EXTRA_CONFIG_ASYNC_LOAD_LAYERS_DYNAMIC_MAP: 16})
        )
