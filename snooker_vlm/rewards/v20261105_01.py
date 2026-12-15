"""Reward 20261105_01: exact count, signed endpoint, post-contact route.

Versioned separately from v1; thresholds and weights come from the run snapshot.
"""
import math

from snooker_vlm.rewards.common import parse_thinking_response, compute_format_reward
from snooker_vlm.rewards.repetition import calculate_repetition_penalty
from snooker_vlm.geometry import annotation_error, trajectory, resample, discrete_frechet
from snooker_vlm.protocol import parse_answer

COMPONENTS = ('format', 'start', 'contact', 'end', 'route', 'count')


def score(solution_str, ground_truth, extra_info, cfg):
    w, tol = cfg['weights'], cfg['tolerance_1k']
    if (any(not math.isfinite(v) or v < 0 for v in w.values())
            or not math.isclose(sum(w[k] for k in COMPONENTS), 1)
            or any(not math.isfinite(v) or v <= 0 for v in tol.values())):
        raise ValueError('Invalid snooker reward weights or tolerances')
    limit = int(cfg['max_points'])
    if limit != 8 or cfg['invalid_prediction_reward'] != -1:
        raise ValueError('Reward 20261105_01 requires max_points=8 and invalid_prediction_reward=-1')
    result = dict(score=0., format_reward=0., thinking_reward=0., accuracy_reward=0.,
                  repetition_penalty=0., count_accuracy=0., reward_version='20261105_01')
    for k in COMPONENTS:
        result[k+'_reward'] = 0.
        result[k+'_contribution'] = 0.
    result['invalid_contribution'] = result['repetition_contribution'] = 0.
    error = annotation_error(ground_truth, extra_info)
    reference = trajectory(ground_truth)
    if error or len(reference) > limit:
        return {**result, 'ignored_annotation': error or 'point_count_out_of_contract'}
    response = parse_thinking_response(solution_str, thinking_style='native')
    content = response.content or ''
    prediction = trajectory(parse_answer(content, max_points=limit))
    result['reasoning_complete'] = float(response.reasoning_complete)
    if prediction is None:
        result['invalid_contribution'] = cfg['invalid_prediction_reward']
        result['score'] = cfg['invalid_prediction_reward']
    else:
        result['format_reward'] = compute_format_reward(content)
        distances = dict(start=math.dist(prediction[0],reference[0]),
                         contact=math.dist(prediction[1],reference[1]),
                         end=math.dist(prediction[-1],reference[-1]),
                         route=discrete_frechet(resample(prediction[1:],cfg['resample_points']),
                                                resample(reference[1:],cfg['resample_points'])))
        for k,d in distances.items():
            result[k+'_distance_1k'] = d
            result[k+'_reward'] = 2/(1+(d/tol[k])**2)-1 if k=='end' else math.exp(-.5*(d/tol[k])**2)
        result['count_accuracy'] = float(len(prediction)==len(reference))
        result['count_reward'] = 2*result['count_accuracy']-1
        result['predicted_count'] = len(prediction)
        result['reference_count'] = len(reference)
        for k in COMPONENTS:
            result[k+'_contribution'] = w[k]*result[k+'_reward']
        result['accuracy_reward'] = sum(result[k+'_contribution'] for k in ('start','contact','end','route','count'))
        result['score'] = sum(result[k+'_contribution'] for k in COMPONENTS)
    reasoning = response.reasoning_content or ''
    penalty = calculate_repetition_penalty(reasoning,ngram_size=cfg['repetition_ngram'],max_penalty=-1.) if reasoning else 0.
    result['repetition_penalty'] = penalty
    result['repetition_contribution'] = w['repetition']*penalty
    result['score'] += result['repetition_contribution']
    return result
