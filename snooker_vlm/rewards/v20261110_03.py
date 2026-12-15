"""Preserve equal-count baseline; cap unequal-count stop at that baseline."""
from snooker_vlm.rewards.v20261110_01 import score as previous_score
from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.protocol import parse_answer
import math


def score(solution_str, ground_truth, extra_info, cfg):
    if cfg.get('version') != '20261110_03':
        raise ValueError('Expected snooker 20261110_03 configuration')
    # The original scorer validates config/annotations/protocol and computes geometry.
    result = previous_score(solution_str, ground_truth, extra_info, cfg)
    result['reward_version'] = '20261110_03'
    if not result['valid_prediction']:
        return result
    if result['unequal_count_branch']:
        # Same budget as the equal-count baseline: .50 * .30 = .15.
        result['stop_fallback_contribution'] *= cfg['post_contact']['equal_base_fraction']
        result['post_score'] = result['stop_fallback_contribution']
        result['post_reward'] = result['post_score'] / cfg['weights']['post']
        result['accuracy_reward'] = (result['start_contribution'] +
                                    result['contact_contribution'] + result['post_score'])
        result['score'] = result['format_contribution'] + result['accuracy_reward']
    # Diagnostics only; neither modifies the reward or adds a penalty.
    subgroup = 'gt3' if result['reference_count'] == 3 else 'gt4plus'
    result['three_point_on_' + subgroup] = result['three_point_prediction']
    answer = parse_answer(parse_thinking_response(solution_str, thinking_style='native').content,
                          max_points=cfg['max_points'])
    p2, p3 = answer['points'][1:3]
    w, h = extra_info['source_canvas']
    distance = math.hypot((p2[0]-p3[0])*w/1000, (p2[1]-p3[1])*h/1000)
    result['p2_p3_distance_px'] = distance
    result['p2_p3_near20px'] = float(distance < 20)
    return result
