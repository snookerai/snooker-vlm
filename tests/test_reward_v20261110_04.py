"""Regression coverage for count credit when the cue ball barely moves."""
import json
from pathlib import Path

import pytest

from snooker_vlm.rewards.config import _reset_config_cache
from snooker_vlm.rewards.route import snooker_score


ROOT = Path(__file__).resolve().parents[1]
CANVAS = {'source_canvas': [1000, 500]}


@pytest.fixture(autouse=True)
def use_dated_reward(monkeypatch):
    monkeypatch.setenv('SNOOKER_REWARD_CONFIG',
                       str(ROOT / 'configs/rewards/expert_motion_count_20261110_04.yaml'))
    _reset_config_cache()
    yield
    _reset_config_cache()


def answer(points):
    return {
        'points': points,
        'point_types': ['start', 'first_contact'] + ['cushion'] * (len(points) - 3) + ['stop'],
    }


def evaluate(pred, gt):
    output = 'Plan.</think><answer>' + json.dumps(answer(pred)) + '</answer>'
    return snooker_score(output, answer(gt), CANVAS)


@pytest.mark.parametrize('x, expected', [(300, 0), (330, .075), (360, .15), (500, .15)])
def test_long_reference_first_leg_requires_movement_for_count_credit(x, expected):
    gt = [[100, 400], [300, 400], [500, 400]]
    got = evaluate(gt[:2] + [[x, 400]], gt)
    assert got['reward_version'] == '20261110_04'
    assert got['count_base_contribution'] == pytest.approx(expected)
    assert got['score'] == pytest.approx(
        sum(v for k, v in got.items() if k.endswith('_contribution')))


def test_short_reference_stun_shot_keeps_count_credit():
    gt = [[100, 400], [300, 400], [310, 400]]
    assert evaluate(gt[:2] + [gt[1]], gt)['count_base_contribution'] == .15
    assert evaluate(gt, gt)['score'] == pytest.approx(1)


def test_intermediate_reference_leg_uses_half_of_motion_beyond_allowance():
    gt = [[100, 400], [300, 400], [360, 400], [520, 400]]
    assert evaluate(gt[:2] + [[310, 400], gt[-1]], gt)['count_base_contribution'] == pytest.approx(.075)
    assert evaluate(gt, gt)['score'] == pytest.approx(1)


def test_omitting_event_with_perfect_stop_still_gets_at_most_point65():
    gt = [[100, 400], [300, 400], [500, 400], [520, 400]]
    got = evaluate(gt[:2] + gt[-1:], gt)
    assert got['post_score'] == .15
    assert got['score'] == pytest.approx(.65)


def test_bad_response_and_ignored_label_still_follow_original_contract():
    gt = answer([[100, 400], [300, 400], [500, 400]])
    assert snooker_score('bad', gt, CANVAS)['score'] == -1
    assert snooker_score('bad', gt, {**CANVAS, 'is_visit_final': True})['score'] == 0
