"""verl reward entry point for snooker trajectory training.

verl calls ``compute_score(data_source, solution_str, ground_truth, extra_info)``
through ``custom_reward_function: {path: pkg://snooker_vlm.rewards, name: compute_score}``.
The reward version is chosen by the YAML file named in ``SNOOKER_REWARD_CONFIG``
(see ``configs/rewards``); ``route.snooker_score`` dispatches on its ``version`` key.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from snooker_vlm.rewards.route import snooker_score

DATA_SOURCE = "snooker_trajectory"
RewardResult = dict[str, float] | float
_CANONICAL_KEYS = (
    "format_reward",
    "thinking_reward",
    "accuracy_reward",
    "repetition_penalty",
    "score",
    "reward_extra_item",
)


def _normalize_reward_result(raw: RewardResult) -> dict[str, Any]:
    """Normalize task reward output to a uniform dict of shared reward components.

    Returns ``{format_reward, thinking_reward, accuracy_reward,
    repetition_penalty, score, reward_extra_item}`` so that every task produces
    the same top-level keys regardless of task-specific reward components.

    Every shared component is a plain float: verl's trainer collects the
    top-level reward keys into ``meta_info["reward_extra_keys"]`` and logs
    ``reward_extra/<key>/{mean,max,min,std}`` per step, so ``repetition_penalty``
    has to stay top-level to reach TensorBoard. Scorers that do not compute it
    report ``0.0`` rather than omitting the key.

    # TODO: verl's agent_loop.py and dapo reward manager iterate reward dict
    # keys with np.array(), which breaks on heterogeneous types. The
    # ``reward_extra_item`` value here is a dict, so it becomes an object array —
    # fine for rollout dump / console logging, but incompatible with GDPO
    # per-component numeric metrics. If GDPO support is needed, flatten
    # extra_info keys into top-level numeric entries or fix verl to skip
    # non-numeric values.
    """
    if not isinstance(raw, dict):
        return {
            "format_reward": 0.0,
            "thinking_reward": 0.0,
            "accuracy_reward": 0.0,
            "repetition_penalty": 0.0,
            "score": float(raw),
            "reward_extra_item": {},
        }

    result: dict[str, Any] = {
        "format_reward": float(raw.get("format_reward", 0.0) or 0.0),
        "thinking_reward": float(raw.get("thinking_reward", 0.0) or 0.0),
        "accuracy_reward": float(raw.get("accuracy_reward", 0.0) or 0.0),
        "repetition_penalty": float(raw.get("repetition_penalty", 0.0) or 0.0),
        "score": float(raw.get("score", 0.0) or 0.0),
    }
    nested = raw.get("reward_extra_item", {})
    metadata = dict(nested) if isinstance(nested, Mapping) else {"details": nested}
    metadata.update({k: v for k, v in raw.items() if k not in _CANONICAL_KEYS})
    result["reward_extra_item"] = metadata
    return result


def compute_score(data_source: str, solution_str: str, ground_truth: object, extra_info: object = None):
    if str(data_source).strip().lower() != DATA_SOURCE:
        raise NotImplementedError(f"Unsupported data_source: {data_source}")
    if isinstance(extra_info, Mapping):
        extra_info = dict(extra_info)
    return _normalize_reward_result(snooker_score(solution_str, ground_truth, extra_info=extra_info))


def compute_score_batched(data_sources, solution_strs, ground_truths, extra_infos):
    if not (len(data_sources) == len(solution_strs) == len(ground_truths) == len(extra_infos)):
        raise ValueError("Input batch lists must have the same length.")
    return [compute_score(*row) for row in zip(data_sources, solution_strs, ground_truths, extra_infos)]


__all__ = ["compute_score", "compute_score_batched", "DATA_SOURCE"]
