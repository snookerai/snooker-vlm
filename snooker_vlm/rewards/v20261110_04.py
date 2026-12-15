"""Cap the mismatched count branch and guard count credit against collapse."""
import math
from numbers import Real

from snooker_vlm.rewards.v20261110_03 import score as capped_score
from snooker_vlm.geometry import trajectory


def score(solution_str, ground_truth, extra_info, cfg):
    version = '20261110_04'
    motion = cfg['count_motion']
    if (cfg.get('version') != version
            or set(motion) != {'allowance_px', 'full_credit_cap_px'}
            or any(isinstance(v, bool) or not isinstance(v, Real)
                   or not math.isfinite(v) or v <= 0 for v in motion.values())):
        raise ValueError('Invalid snooker 20261110_04 count-motion configuration')

    result = capped_score(solution_str, ground_truth, extra_info,
                          {**cfg, 'version': '20261110_03'})
    result['reward_version'] = version
    if not result['valid_prediction']:
        return result

    p2, p3 = trajectory(ground_truth)[1:3]
    width, height = extra_info['source_canvas']
    reference_leg = math.hypot((p3[0] - p2[0]) * width / 1000,
                               (p3[1] - p2[1]) * height / 1000)
    threshold = min(motion['full_credit_cap_px'],
                    max(0.0, reference_leg - motion['allowance_px']) / 2)
    result['reference_p2_p3_distance_px'] = reference_leg
    if not result['equal_count_branch']:
        return result

    # Only the count bonus is gated; MSE already scores position and order.
    fraction = min(1.0, result['p2_p3_distance_px'] / threshold) if threshold > 0 else 1.0
    result['count_motion_limited'] = float(fraction < 1.0)
    result['count_base_reward'] = fraction
    result['count_base_contribution'] *= fraction
    result['post_score'] = result['count_base_contribution'] + result['mse_contribution']
    result['post_reward'] = result['post_score'] / cfg['weights']['post']
    result['accuracy_reward'] = (result['start_contribution'] +
                                 result['contact_contribution'] + result['post_score'])
    result['score'] = result['format_contribution'] + result['accuracy_reward']
    return result
