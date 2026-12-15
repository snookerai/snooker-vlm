"""Lossless eight-slot trajectory labels; trailing zeros are not real events."""
import copy
import json
import math


def _real(plan):
    if not isinstance(plan, dict):
        raise ValueError('Expected a JSON plan object')
    points, kinds = plan.get('points'), plan.get('point_types')
    if not (isinstance(points, list) and isinstance(kinds, list)
            and 3 <= len(points) <= 8 and len(points) == len(kinds)
            and kinds[:2] == ['start', 'first_contact'] and kinds[-1] == 'stop'
            and all(k in ('cushion', 'ball_contact', 'turn') for k in kinds[2:-1])):
        raise ValueError('Invalid real-event count or types')
    for p in points:
        if not (isinstance(p, list) and len(p) == 2
                and all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1000 for x in p)
                and p != [0, 0]):
            raise ValueError('Invalid real point; (0,0) is reserved for padding')


def pad_plan(plan):
    _real(plan)
    result = copy.deepcopy(plan)
    n = len(result['points'])
    result['points'].extend([[0, 0] for _ in range(8 - n)])
    result['point_types'].extend(['padding'] * (8 - n))
    return result


def unpad_plan(plan):
    if not isinstance(plan, dict):
        raise ValueError('Expected a JSON plan object')
    points, kinds = plan.get('points'), plan.get('point_types')
    if not (isinstance(points, list) and isinstance(kinds, list)
            and len(points) == len(kinds) == 8):
        raise ValueError('Expected exactly eight point and type slots')
    first = next((i for i, k in enumerate(kinds) if k == 'padding'), 8)
    if any(k != 'padding' or not isinstance(p, list) or len(p) != 2
           or any(type(v) not in (int, float) or v != 0 for v in p)
           for p, k in zip(points[first:], kinds[first:])):
        raise ValueError('Padding must be a contiguous suffix of (0,0)')
    result = copy.deepcopy(plan)
    result['points'], result['point_types'] = points[:first], kinds[:first]
    _real(result)
    return result


def convert_record(row, prompt, colour):
    if colour not in ('red', 'yellow', 'green', 'brown', 'blue', 'pink', 'black'):
        raise ValueError('Unknown ball-on label')
    messages = row['messages']
    if (len(messages) != 2 or messages[0]['role'] != 'user'
            or messages[1]['role'] != 'assistant' or row['enable_thinking'] is not True
            or not messages[1].get('reasoning_content', '').strip()):
        raise ValueError('Expected complete native-thinking SFT conversation')
    text = messages[1]['content']
    if not text.startswith('<answer>') or not text.endswith('</answer>'):
        raise ValueError('Expected one answer block')
    plan = json.loads(text[8:-9])
    result = copy.deepcopy(row)
    result['messages'][0]['content'] = '<image>\n' + prompt.strip().replace('{target}', 'a ' + colour + ' ball')
    result['messages'][1]['content'] = '<answer>' + json.dumps(pad_plan(plan), separators=(',', ':')) + '</answer>'
    return result
