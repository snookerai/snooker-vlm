"""20261108 rewards plus a GT-conditioned post-contact collapse penalty."""
import math
from numbers import Real

from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.rewards.v20261108_01 import score as base_score
from snooker_vlm.geometry import trajectory
from snooker_vlm.protocol import parse_answer


def score(solution_str, ground_truth, extra_info, cfg):
    c = cfg['collapse']
    keys = {'weight', 'min_reference_motion_1k', 'first_leg_fraction',
            'first_leg_cap_1k', 'extent_fraction'}
    if (set(c) != keys or any(isinstance(v, bool) or not isinstance(v, Real)
                             or not math.isfinite(v) for v in c.values())
            or not 0 <= c['weight'] <= 1
            or c['min_reference_motion_1k'] < 0 or c['first_leg_cap_1k'] <= 0
            or not 0 < c['first_leg_fraction'] <= 1
            or not 0 < c['extent_fraction'] <= 1):
        raise ValueError('Invalid post-contact collapse penalty configuration')
    result = base_score(solution_str, ground_truth, extra_info, cfg)
    result.update(reward_version='20261109_01', collapse_penalty=0.,
                  collapse_contribution=0., collapse_severity=0., collapse_applied=0.,
                  p2_p3_identical=0., stop_equals_p2=0.)
    if result.get('ignored_annotation') or result['format_reward'] != 1:
        return result
    response = parse_thinking_response(solution_str, thinking_style='native')
    prediction = trajectory(parse_answer(response.content, max_points=cfg['max_points']))
    reference = trajectory(ground_truth)
    canvas = extra_info['source_canvas']  # Validated by base_score; never assume square pixels.
    diagonal = math.hypot(*canvas)
    def scaled(points):
        return [(x*canvas[0]/diagonal, y*canvas[1]/diagonal) for x,y in points]
    pred, ref = scaled(prediction), scaled(reference)
    first_pred, first_ref = math.dist(pred[1],pred[2]), math.dist(ref[1],ref[2])
    # Radial extent cannot be inflated by adding tiny zigzags, unlike path length.
    extent_pred = max(math.dist(pred[1],p) for p in pred[2:])
    extent_ref = max(math.dist(ref[1],p) for p in ref[2:])
    first_threshold = (min(c['first_leg_cap_1k'], c['first_leg_fraction']*first_ref)
                       if first_ref > c['min_reference_motion_1k'] else 0.)
    extent_threshold = (c['extent_fraction']*extent_ref
                        if extent_ref > c['min_reference_motion_1k'] else 0.)
    def deficit(value, threshold):
        return max(0., 1.-value/threshold) if threshold > 0 else 0.
    severity = max(deficit(first_pred,first_threshold), deficit(extent_pred,extent_threshold))
    contribution = -c['weight']*severity
    result.update(collapse_penalty=-severity, collapse_contribution=contribution,
                  collapse_severity=severity, collapse_applied=float(severity > 0),
                  p2_p3_identical=float(first_pred < 1e-9),
                  stop_equals_p2=float(math.dist(pred[1],pred[-1]) < 1e-9),
                  post_contact_first_leg_1k=first_pred, post_contact_extent_1k=extent_pred,
                  reference_first_leg_1k=first_ref, reference_extent_1k=extent_ref,
                  collapse_first_threshold_1k=first_threshold,
                  collapse_extent_threshold_1k=extent_threshold)
    result['accuracy_reward'] += contribution
    result['score'] += contribution
    return result
