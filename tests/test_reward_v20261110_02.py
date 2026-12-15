"""Regression cases for deleting or padding post-contact waypoints."""

import json
from pathlib import Path

import pytest
import yaml

from snooker_vlm.rewards.v20261110_02 import score

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "configs/rewards/expert_20261110_02_stopped.yaml").read_text())["snooker"]
INFO = {"source_canvas": [2000, 1000]}
LONG = [[100, 300], [300, 400], [800, 200], [500, 600]]
SHORT = [LONG[0], LONG[1], LONG[-1]]


def route(points):
    return {"points": points, "point_types": ["start", "first_contact"]
            + ["cushion"] * (len(points) - 3) + ["stop"]}


def answer(points):
    return "Plan.</think><answer>" + json.dumps(route(points)) + "</answer>"


def evaluate(points, reference=LONG):
    return score(answer(points), route(reference), INFO, CFG)


@pytest.mark.parametrize("reference", [SHORT, LONG])
def test_exact_routes_keep_full_score(reference):
    result = evaluate(reference, reference)
    assert result["score"] == pytest.approx(1)
    assert result["post_score"] == pytest.approx(.50)
    assert result["stop_contribution"] == pytest.approx(.15)
    assert result["mse_contribution"] == pytest.approx(.35)


def test_deleting_waypoint_with_perfect_stop_loses_geometry_reward():
    result = evaluate(SHORT)
    assert result["score"] == pytest.approx(.65)
    assert result["post_score"] == pytest.approx(.15)
    assert result["mse_contribution"] == 0
    assert "post_rmse_px" not in result
    assert result["three_point_on_gt4plus"] == 1
    assert "three_point_on_gt3" not in result


def test_padding_count_at_the_wrong_position_does_not_earn_a_fixed_bonus():
    padded = [*SHORT[:2], SHORT[-1], SHORT[-1]]
    result = evaluate(padded)
    squared_error = (600 ** 2 + 400 ** 2) / 2
    assert result["count_accuracy"] == 1
    assert result["post_mse_px2"] == pytest.approx(squared_error)
    assert result["mse_contribution"] == pytest.approx(.35 / (1 + squared_error / 2500))
    assert result["mse_contribution"] < .004


@pytest.mark.parametrize("stop_offset_px", [50, 100, 200])
def test_stop_has_the_same_smooth_pixel_reward_for_both_counts(stop_offset_px):
    stop = [LONG[-1][0], LONG[-1][1] + stop_offset_px]
    expected = .15 / (1 + (stop_offset_px / 100) ** 2)
    for pred in ([*LONG[:-1], stop], [*SHORT[:-1], stop]):
        assert evaluate(pred)["stop_contribution"] == pytest.approx(expected)
    assert evaluate([*LONG[:-1], stop])["post_mse_px2"] == pytest.approx(stop_offset_px ** 2 / 2)


def test_invalid_prediction_and_missing_canvas_keep_their_contract():
    assert score("bad", route(LONG), INFO, CFG)["score"] == -1
    ignored = score(answer(LONG), route(LONG), {}, CFG)
    assert ignored["ignored_annotation"] == "invalid_canvas"
    assert ignored["score"] == 0


def test_dated_config_dispatches_new_score(monkeypatch):
    from snooker_vlm.rewards.config import _reset_config_cache
    from snooker_vlm.rewards.route import snooker_score

    monkeypatch.setenv("SNOOKER_REWARD_CONFIG", str(ROOT / "configs/rewards/expert_20261110_02_stopped.yaml"))
    _reset_config_cache()
    try:
        result = snooker_score(answer(SHORT), route(LONG), INFO)
        assert result["reward_version"] == "20261110_02"
        assert result["score"] == pytest.approx(.65)
    finally:
        _reset_config_cache()
