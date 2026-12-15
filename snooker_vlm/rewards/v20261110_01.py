"""Count-conditioned pixel MSE or stop reward; no route/collapse bonus."""
import math
from numbers import Real

from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.geometry import annotation_error, trajectory
from snooker_vlm.protocol import parse_answer


def _positive(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def score(solution_str, ground_truth, extra_info, cfg):
    w, tol, post = cfg['weights'], cfg['tolerance_1k'], cfg['post_contact']
    if (set(w) != {'format', 'start', 'contact', 'post'}
            or not all(_positive(v) for v in w.values())
            or not math.isclose(sum(w.values()), 1)
            or set(tol) != {'start', 'contact'}
            or not all(_positive(v) for v in tol.values())
            or set(post) != {'equal_base_fraction', 'mse_scale_px', 'stop_radius_px'}
            or not all(_positive(v) for v in post.values())
            or post['equal_base_fraction'] >= 1
            or cfg['max_points'] != 10 or cfg['invalid_prediction_reward'] != -1):
        raise ValueError('Invalid snooker 20261110_01 reward configuration')
    result = dict(score=0., format_reward=0., thinking_reward=0., accuracy_reward=0.,
                  repetition_penalty=0., reward_version='20261110_01',
                  invalid_contribution=0., post_reward=0., post_score=0.,
                  valid_prediction=0., equal_count_branch=0., unequal_count_branch=0.,
                  count_accuracy=0., p2_p3_identical=0., stop_equals_p2=0.,
                  three_point_prediction=0., nonempty_thinking=0.)
    for key in ('format', 'start', 'contact', 'count_base', 'mse', 'stop_fallback'):
        result[key+'_reward'] = result[key+'_contribution'] = 0.
    error = annotation_error(ground_truth, extra_info)
    ref = trajectory(ground_truth)
    if error or len(ref) > cfg['max_points']:
        return {**result, 'ignored_annotation': error or 'point_count_out_of_contract'}
    canvas = (extra_info or {}).get('source_canvas')
    if (not isinstance(canvas, (list, tuple)) or len(canvas) != 2
            or not all(_positive(v) for v in canvas)):
        return {**result, 'ignored_annotation': 'invalid_canvas'}
    response = parse_thinking_response(solution_str, thinking_style='native')
    result['reasoning_complete'] = float(response.reasoning_complete)
    result['nonempty_thinking'] = float(bool((response.reasoning_content or '').strip()))
    pred = trajectory(parse_answer(response.content or '', max_points=cfg['max_points']))
    if pred is None:
        return {**result, 'score': -1., 'invalid_contribution': -1.}
    # Full source-image pixels, not the resized vision input and not square 0–1000 units.
    def pixels(points):
        return [(x*canvas[0]/1000, y*canvas[1]/1000) for x, y in points]
    pred, ref = pixels(pred), pixels(ref)
    result.update(format_reward=1., valid_prediction=1.,
                  format_contribution=w['format'], predicted_count=len(pred),
                  reference_count=len(ref), three_point_prediction=float(len(pred) == 3))
    diagonal = math.hypot(*canvas)
    for key, index in (('start', 0), ('contact', 1)):
        distance = math.dist(pred[index], ref[index])*1000/diagonal
        raw = math.exp(-.5*(distance/tol[key])**2)
        result.update({key+'_distance_1k': distance, key+'_reward': raw,
                       key+'_contribution': w[key]*raw})
    stop_distance = math.dist(pred[-1], ref[-1])
    result['stop_distance_px'] = stop_distance  # Diagnostic for both branches, never an extra reward.
    result['p2_p3_identical'] = float(math.dist(pred[1], pred[2]) < 1e-9)
    result['stop_equals_p2'] = float(math.dist(pred[1], pred[-1]) < 1e-9)
    if len(pred) == len(ref):
        # Ordered P3..Pn, including stop; deliberately no matching or resampling.
        mse = sum(math.dist(p, g)**2 for p, g in zip(pred[2:], ref[2:]))/(len(ref)-2)
        raw = 1/(1+mse/post['mse_scale_px']**2)
        result.update(equal_count_branch=1., count_accuracy=1., count_base_reward=1.,
                      post_mse_px2=mse, post_rmse_px=math.sqrt(mse), mse_reward=raw,
                      count_base_contribution=w['post']*post['equal_base_fraction'],
                      mse_contribution=w['post']*(1-post['equal_base_fraction'])*raw)
    else:
        raw = max(0., 1-stop_distance/post['stop_radius_px'])**2
        result.update(unequal_count_branch=1., stop_fallback_reward=raw,
                      fallback_stop_distance_px=stop_distance,
                      stop_fallback_contribution=w['post']*raw)
    result['post_score'] = sum(result[k+'_contribution'] for k in ('count_base', 'mse', 'stop_fallback'))
    result['post_reward'] = result['post_score']/w['post']
    result['accuracy_reward'] = result['start_contribution']+result['contact_contribution']+result['post_score']
    result['score'] = result['format_contribution']+result['accuracy_reward']
    return result
