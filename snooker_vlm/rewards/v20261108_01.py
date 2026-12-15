"""Six explicit rewards for RL from SFT; no hidden length or physics bonuses."""
import math
from numbers import Real

from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.geometry import annotation_error, trajectory, resample, discrete_frechet
from snooker_vlm.protocol import parse_answer

COMPONENTS = ('format', 'count', 'start', 'contact', 'end', 'route')


def score(solution_str, ground_truth, extra_info, cfg):
    w, tol = cfg['weights'], cfg['tolerance_1k']
    if (set(w) != set(COMPONENTS)
            or any(not math.isfinite(v) or v < 0 for v in w.values())
            or not math.isclose(sum(w.values()), 1)
            or set(tol) != {'start', 'contact', 'end', 'route'}
            or any(not math.isfinite(v) or v <= 0 for v in tol.values())):
        raise ValueError('Invalid snooker reward weights or tolerances')
    if cfg['max_points'] != 10 or cfg['invalid_prediction_reward'] != -1:
        raise ValueError('Reward 20261108_01 requires max_points=10 and invalid reward=-1')
    result = dict(score=0., format_reward=0., thinking_reward=0., accuracy_reward=0.,
                  repetition_penalty=0., count_accuracy=0., reward_version='20261108_01',
                  invalid_contribution=0.)
    for k in COMPONENTS:
        result[k+'_reward'] = result[k+'_contribution'] = 0.
    error = annotation_error(ground_truth, extra_info)
    reference = trajectory(ground_truth)
    if error or len(reference) > cfg['max_points']:
        return {**result, 'ignored_annotation': error or 'point_count_out_of_contract'}
    canvas = (extra_info or {}).get('source_canvas')
    if (not isinstance(canvas, (list, tuple)) or len(canvas) != 2
            or any(isinstance(v, bool) or not isinstance(v, Real)
                   or not math.isfinite(v) or v <= 0 for v in canvas)):
        return {**result, 'ignored_annotation': 'invalid_canvas'}
    diagonal = math.hypot(*canvas)
    def scaled(points):
        return [(x*canvas[0]/diagonal, y*canvas[1]/diagonal) for x,y in points]
    response = parse_thinking_response(solution_str, thinking_style='native')
    result['reasoning_complete'] = float(response.reasoning_complete)
    prediction = trajectory(parse_answer(response.content or '', max_points=cfg['max_points']))
    if prediction is None:
        return {**result, 'score': -1., 'invalid_contribution': -1.}
    result['format_reward'] = 1.
    pred, ref = scaled(prediction), scaled(reference)
    distances = dict(start=math.dist(pred[0],ref[0]), contact=math.dist(pred[1],ref[1]),
                     end=math.dist(pred[-1],ref[-1]),
                     route=discrete_frechet(resample(pred[1:],cfg['resample_points']),
                                            resample(ref[1:],cfg['resample_points'])))
    for k,d in distances.items():
        result[k+'_distance_1k'] = d
        z = d/tol[k]
        result[k+'_reward'] = (2/(1+z*z)-1 if k=='end' else
                              1/(1+z*z) if k=='route' else math.exp(-.5*z*z))
    result['count_reward'] = result['count_accuracy'] = float(len(prediction)==len(reference))
    result['predicted_count'], result['reference_count'] = len(prediction), len(reference)
    for k in COMPONENTS:
        result[k+'_contribution'] = w[k]*result[k+'_reward']
    result['accuracy_reward'] = sum(result[k+'_contribution'] for k in COMPONENTS if k!='format')
    result['score'] = sum(result[k+'_contribution'] for k in COMPONENTS)
    return result
