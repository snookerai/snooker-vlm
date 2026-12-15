"""Fixed slots: GT-masked squared-error similarity and unpadded post-P2 route."""
import json
import math
import re
from numbers import Real

from snooker_vlm.rewards.common import parse_thinking_response
from snooker_vlm.fixed8 import pack, unpack
from snooker_vlm.geometry import annotation_error, discrete_frechet, resample
from snooker_vlm.protocol import _unique_object


def _positive(v):
    return isinstance(v,Real) and not isinstance(v,bool) and math.isfinite(v) and v>0


def parse_fixed8(content):
    match=re.fullmatch(r'\s*<answer>(.*?)</answer>\s*',content,re.S)
    if not match:
        return None
    try:
        return unpack(json.loads(match.group(1),object_pairs_hook=_unique_object))
    except (ValueError,TypeError):
        return None


def score(solution_str, ground_truth, extra_info, cfg):
    weights=cfg['weights']
    if (cfg.get('version')!='20261112_01' or cfg.get('output_contract')!='fixed8_pad_v1'
        or cfg['max_points']!=8 or cfg['invalid_prediction_reward']!=-1
        or set(weights)!={'format','point','route'}
        or not all(_positive(v) for v in weights.values())
        or not math.isclose(sum(weights.values()),1.)
        or not _positive(cfg['mse_scale_px']) or not _positive(cfg['route_tolerance_1k'])
        or type(cfg['resample_points']) is not int or not 2<=cfg['resample_points']<=1024):
        raise ValueError('Invalid snooker reward20261112_01 configuration')
    result=dict(score=0.,accuracy_reward=0.,thinking_reward=0.,repetition_penalty=0.,
                reward_version='20261112_01',valid_prediction=0.,invalid_contribution=0.,
                count_accuracy=0.,three_point_prediction=0.,p2_p3_identical=0.,
                stop_equals_p2=0.,nonempty_thinking=0.,reasoning_complete=0.)
    for key in weights:
        result[key+'_reward']=result[key+'_contribution']=0.
    error=annotation_error(ground_truth,extra_info)
    if error:
        return {**result,'ignored_annotation':error}
    try:
        # GT always contains only real events. Validate without dropping metadata.
        ref=unpack(pack({k:ground_truth[k] for k in ('points','point_types')}))
    except (KeyError,ValueError,TypeError):
        return {**result,'ignored_annotation':'invalid_real_event_sequence'}
    canvas=(extra_info or {}).get('source_canvas')
    if not isinstance(canvas,(list,tuple)) or len(canvas)!=2 or not all(_positive(v) for v in canvas):
        return {**result,'ignored_annotation':'invalid_canvas'}
    response=parse_thinking_response(solution_str,thinking_style='native')
    result.update(reasoning_complete=float(response.reasoning_complete),
                  nonempty_thinking=float(bool((response.reasoning_content or '').strip())))
    pred=parse_fixed8(response.content or '')
    if pred is None:
        return {**result,'score':-1.,'invalid_contribution':-1.}
    def pixels(points):
        return [(x*canvas[0]/1000,y*canvas[1]/1000) for x,y in points]
    pp,rp=pixels(pred['points']),pixels(ref['points'])
    n,m=len(rp),len(pp)
    squared=[math.dist(p,g)**2 for p,g in zip(pp,rp)]
    # Nonnegative credit per GT-real slot; missing predictions get exactly zero.
    # Average the similarities, NOT only the errors on the surviving points.
    point=sum(1/(1+e/cfg['mse_scale_px']**2) for e in squared)/n
    diagonal=math.hypot(*canvas)
    def scaled(points):
        return [(x*1000/diagonal,y*1000/diagonal) for x,y in points]
    distance=discrete_frechet(resample(scaled(pp[1:]),cfg['resample_points']),
                             resample(scaled(rp[1:]),cfg['resample_points']))
    route=1/(1+(distance/cfg['route_tolerance_1k'])**2)
    result.update(valid_prediction=1.,format_reward=1.,point_reward=point,route_reward=route,
                  predicted_count=m,reference_count=n,count_accuracy=float(m==n),
                  matched_slot_fraction=min(m,n)/n,missing_slot_rate=max(0,n-m)/n,
                  extra_real_count=max(0,m-n),matched_point_mse_px2=sum(squared)/len(squared),
                  matched_point_rmse_px=math.sqrt(sum(squared)/len(squared)),
                  route_distance_1k=distance,stop_distance_px=math.dist(pp[-1],rp[-1]),
                  start_distance_px=math.dist(pp[0],rp[0]),contact_distance_px=math.dist(pp[1],rp[1]),
                  three_point_prediction=float(m==3),p2_p3_distance_px=math.dist(pp[1],pp[2]),
                  p2_p3_identical=float(math.dist(pp[1],pp[2])<1e-9),
                  stop_equals_p2=float(math.dist(pp[1],pp[-1])<1e-9))
    result['three_point_on_'+('gt3' if n==3 else 'gt4plus')]=float(m==3)
    for key in weights:
        result[key+'_contribution']=weights[key]*result[key+'_reward']
    result['accuracy_reward']=result['point_contribution']+result['route_contribution']
    result['score']=result['format_contribution']+result['accuracy_reward']
    return result
