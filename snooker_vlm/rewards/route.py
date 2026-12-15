"""Ordered cue-ball route reward; benchmark metrics live in a separate entrypoint."""
import math

from snooker_vlm.geometry import annotation_error, trajectory, trajectory_distances
from snooker_vlm.rewards.common import compute_format_reward, parse_thinking_response
from snooker_vlm.protocol import parse_answer
from snooker_vlm.rewards.config import get_reward_config
from snooker_vlm.rewards.repetition import calculate_repetition_penalty


def snooker_score(solution_str, ground_truth, extra_info=None):
    cfg = get_reward_config()["snooker"]
    version = cfg.get('version', 'v1')
    if version == '20261112_01':
        from snooker_vlm.rewards.v20261112_01 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261110_04':
        from snooker_vlm.rewards.v20261110_04 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261110_03':
        from snooker_vlm.rewards.v20261110_03 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261110_02':
        from snooker_vlm.rewards.v20261110_02 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261110_01':
        from snooker_vlm.rewards.v20261110_01 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261109_01':
        from snooker_vlm.rewards.v20261109_01 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261108_01':
        from snooker_vlm.rewards.v20261108_01 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version == '20261105_01':
        from snooker_vlm.rewards.v20261105_01 import score
        return score(solution_str, ground_truth, extra_info, cfg)
    if version != 'v1':
        raise ValueError(f'Unknown snooker reward version: {version}')
    result = {"score": 0.0, "format_reward": 0.0, "thinking_reward": 0.0,
              "accuracy_reward": 0.0, "repetition_penalty": 0.0}
    error = annotation_error(ground_truth, extra_info)
    if error:
        return {**result, "ignored_annotation": error}
    cfg = get_reward_config()["snooker"]
    weights, tolerances = cfg["weights"], cfg["tolerance_1k"]
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in weights.values()):
        raise ValueError("reward weights must be finite and nonnegative")
    if any(not math.isfinite(float(v)) or float(v) <= 0 for v in tolerances.values()):
        raise ValueError("reward tolerances must be finite and positive")
    if not math.isclose(sum(weights[k] for k in ("format", "start", "contact", "end", "route")), 1.0):
        raise ValueError("positive reward weights must sum to one")
    response = parse_thinking_response(solution_str, thinking_style="native")
    content = response.content or ""
    answer = parse_answer(content, max_points=64)
    prediction = trajectory(answer)
    format_reward = compute_format_reward(content) if prediction is not None else 0.0
    result["format_reward"] = format_reward
    result["reasoning_complete"] = float(response.reasoning_complete)
    result["score"] = weights["format"] * format_reward
    if prediction is not None:
        distances = trajectory_distances(prediction, trajectory(ground_truth), int(cfg["resample_points"]))
        accuracy = 0.0
        for key, distance in distances.items():
            component = math.exp(-0.5 * (distance / tolerances[key]) ** 2)
            result[key + "_distance_1k"] = distance
            result[key + "_reward"] = component
            accuracy += weights[key] * component
        result["accuracy_reward"] = accuracy
        result["score"] += accuracy
    reasoning = response.reasoning_content or ""
    penalty = calculate_repetition_penalty(reasoning, ngram_size=int(cfg["repetition_ngram"]), max_penalty=-1.0) if reasoning else 0.0
    result["repetition_penalty"] = penalty
    result["score"] += weights["repetition"] * penalty
    return result
