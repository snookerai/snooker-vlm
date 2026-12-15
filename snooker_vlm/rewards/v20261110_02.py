"""Score the stop for every valid route and unlock MSE when counts match."""

import math
from numbers import Real

from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.geometry import annotation_error, trajectory
from snooker_vlm.protocol import parse_answer


def _positive(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def score(solution_str, ground_truth, extra_info, cfg):
    weights = cfg["weights"]
    tolerances = cfg["tolerance_1k"]
    post = cfg["post_contact"]
    components = ("format", "start", "contact", "stop", "mse")
    if (set(weights) != set(components)
            or set(tolerances) != {"start", "contact"}
            or set(post) != {"stop_scale_px", "mse_scale_px"}
            or not all(_positive(value) for section in (weights, tolerances, post)
                       for value in section.values())
            or not math.isclose(sum(weights.values()), 1.0)
            or cfg["max_points"] != 10 or cfg["invalid_prediction_reward"] != -1):
        raise ValueError("Invalid snooker 20261110_02 reward configuration")

    result = dict(score=0., format_reward=0., thinking_reward=0., accuracy_reward=0.,
                  repetition_penalty=0., reward_version="20261110_02",
                  invalid_contribution=0., post_score=0., valid_prediction=0.,
                  count_accuracy=0., three_point_prediction=0., p2_p3_identical=0.,
                  stop_equals_p2=0., nonempty_thinking=0.)
    for key in components:
        result[key + "_reward"] = result[key + "_contribution"] = 0.
    error = annotation_error(ground_truth, extra_info)
    reference = trajectory(ground_truth)
    if error or len(reference) > cfg["max_points"]:
        return {**result, "ignored_annotation": error or "point_count_out_of_contract"}
    canvas = (extra_info or {}).get("source_canvas")
    if (not isinstance(canvas, (list, tuple)) or len(canvas) != 2
            or not all(_positive(value) for value in canvas)):
        return {**result, "ignored_annotation": "invalid_canvas"}

    response = parse_thinking_response(solution_str, thinking_style="native")
    result["reasoning_complete"] = float(response.reasoning_complete)
    result["nonempty_thinking"] = float(bool((response.reasoning_content or "").strip()))
    prediction = trajectory(parse_answer(response.content or "", max_points=cfg["max_points"]))
    if prediction is None:
        penalty = cfg["invalid_prediction_reward"]
        return {**result, "score": penalty, "invalid_contribution": penalty}

    width, height = canvas

    def to_pixels(points):
        return [(x * width / 1000, y * height / 1000) for x, y in points]

    pred, ref = to_pixels(prediction), to_pixels(reference)
    three_points = float(len(pred) == 3)
    count_matches = len(pred) == len(ref)
    result.update(format_reward=1., valid_prediction=1., count_accuracy=float(count_matches),
                  predicted_count=len(pred), reference_count=len(ref), three_point_prediction=three_points,
                  p2_p3_identical=float(pred[1] == pred[2]), stop_equals_p2=float(pred[1] == pred[-1]))
    subgroup = "gt3" if len(ref) == 3 else "gt4plus"
    result[f"three_point_on_{subgroup}"] = three_points

    diagonal = math.hypot(width, height)
    for key, index in (("start", 0), ("contact", 1)):
        distance = math.dist(pred[index], ref[index]) * 1000 / diagonal
        result[key + "_distance_1k"] = distance
        result[key + "_reward"] = math.exp(-0.5 * (distance / tolerances[key]) ** 2)

    stop_distance = math.dist(pred[-1], ref[-1])
    result["stop_distance_px"] = stop_distance
    result["stop_reward"] = 1 / (1 + (stop_distance / post["stop_scale_px"]) ** 2)
    if count_matches:
        mse = sum(math.dist(p, g) ** 2 for p, g in zip(pred[2:], ref[2:])) / (len(ref) - 2)
        result.update(post_mse_px2=mse, post_rmse_px=math.sqrt(mse),
                      mse_reward=1 / (1 + mse / post["mse_scale_px"] ** 2))

    for key in components:
        result[key + "_contribution"] = weights[key] * result[key + "_reward"]
    result["post_score"] = result["stop_contribution"] + result["mse_contribution"]
    result["accuracy_reward"] = result["start_contribution"] + result["contact_contribution"] + result["post_score"]
    result["score"] = result["format_contribution"] + result["accuracy_reward"]
    return result
