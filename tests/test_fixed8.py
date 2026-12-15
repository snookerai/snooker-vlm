"""Fixed-slot labels must preserve every real event and distinguish padding."""
import copy
import json
import pytest

from snooker_vlm.fixed8_cot import pad_plan, unpad_plan, convert_record


def plan():
    return dict(points=[[110, 120], [210, 220], [310, 320]],
                point_types=['start', 'first_contact', 'stop'],
                shot_target={'colour': 'red', 'center': [220, 220]},
                next_target={'colour': 'black', 'center': [320, 320]})


def test_three_real_points_are_followed_by_five_supervised_empty_slots():
    original = plan()
    padded = pad_plan(original)
    assert len(padded['points']) == len(padded['point_types']) == 8
    assert padded['points'][:3] == original['points']
    assert padded['points'][3:] == [[0, 0]] * 5
    assert padded['point_types'] == ['start', 'first_contact', 'stop'] + ['padding'] * 5
    assert unpad_plan(padded) == original
    assert len(original['points']) == 3
    padded['points'][3][0] = 5
    assert padded['points'][4] == [0, 0]


def test_eight_real_events_are_not_truncated_or_padded():
    original = plan()
    original['points'][2:2] = [[400+i, 500] for i in range(5)]
    original['point_types'][2:2] = ['cushion'] * 5
    assert pad_plan(original) == original
    assert unpad_plan(original) == original


@pytest.mark.parametrize('mutation', [
    lambda p: p['points'].__setitem__(1, [0, 0]),
    lambda p: p['points'].__setitem__(1, [True, 1]),
    lambda p: p['points'].__setitem__(1, [float('nan'), 1]),
    lambda p: p['point_types'].__setitem__(2, 'cushion'),
    lambda p: p['points'].extend([[1, 2]] * 6),
])
def test_invalid_real_labels_are_rejected(mutation):
    p = plan()
    mutation(p)
    with pytest.raises(ValueError):
        pad_plan(p)


@pytest.mark.parametrize('mutation', [
    lambda p: p['point_types'].__setitem__(3, 'turn'),
    lambda p: p['points'].__setitem__(4, [1, 2]),
    lambda p: p['points'].pop(),
    lambda p: p['point_types'].__setitem__(2, 'padding'),
    lambda p: p['points'].__setitem__(4, [False, 0]),
])
def test_padding_cannot_be_interleaved_or_hide_nonzero_coordinates(mutation):
    p = pad_plan(plan())
    mutation(p)
    with pytest.raises(ValueError):
        unpad_plan(p)


def test_conversion_preserves_reasoning_targets_and_exactly_replaces_prompt():
    row = dict(id='a', images=['image.jpg'], enable_thinking=True, messages=[
        dict(role='user', content='<image>\nold red question'),
        dict(role='assistant', content='<answer>'+json.dumps(plan())+'</answer>',
             reasoning_content='The route has a start, contact, and stop.')])
    before = copy.deepcopy(row)
    converted = convert_record(row, 'Ball on: {target}. Output eight slots.', 'red')
    assert row == before
    assert converted['messages'][0]['content'] == '<image>\nBall on: a red ball. Output eight slots.'
    assert converted['messages'][1]['reasoning_content'] == before['messages'][1]['reasoning_content']
    answer = json.loads(converted['messages'][1]['content'][8:-9])
    assert unpad_plan(answer) == plan()
