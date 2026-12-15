"""Lazily-loaded reward configuration.

The reward YAML is named by SNOOKER_REWARD_CONFIG (one of configs/rewards/*.yaml).
It must reach every Ray reward worker, so recipes pass it through
ray_kwargs.ray_init.runtime_env.env_vars. The effective path is logged once.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml



def _config_path() -> Path:
    override = os.environ.get("SNOOKER_REWARD_CONFIG", "").strip()
    if not override:
        raise RuntimeError("Set SNOOKER_REWARD_CONFIG to one of configs/rewards/*.yaml")
    return Path(override)


@lru_cache(maxsize=1)
def get_reward_config() -> dict[str, Any]:
    """Return the (cached) reward configuration dict."""
    path = _config_path()
    print(f"[snooker_vlm.rewards] reward config = {path}", file=sys.stderr, flush=True)
    with path.open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Reward config must be a mapping: {path}")
    return config


def _reset_config_cache() -> None:
    """Clear the cached config. For testing only."""
    get_reward_config.cache_clear()
