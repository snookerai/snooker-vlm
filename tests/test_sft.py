import copy
import importlib.util
from pathlib import Path
import pytest

p=Path(__file__).resolve().parents[1]/'snooker_vlm/data/prepare_sft.py'
spec=importlib.util.spec_from_file_location('sft_export',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def pair():
    row=dict(id='a',ground_truth=dict(points=[[100,100],[200,200],[300,300]],point_types=['start','first_contact','stop']),
             extra_info=dict(split='train',source_routes_sha256='hash',is_visit_final=False,target_colour='red'))
    ctx=dict(source_id='a',split='train',source_routes_sha256='hash',target_colour='red',current_target=dict(normalized=[210,210]),
             phase='red_to_colour',next_link_status='consecutive_original_score_events',next_shot=dict(target_colour='black',
             in_current_image=dict(status='same_view_static_candidate',coordinate_frame='current_pre_shot',normalized=[500,700])))
    return row,ctx


def test_only_trajectory_is_supervised():
    r,c=pair();a=m.make_answer(r,c)
    assert set(a)=={'points','point_types'} and a['points'][1]==[200,200]


@pytest.mark.parametrize('context_change',[
    lambda c:c.clear(),
    lambda c:c.update(next_shot=None,current_target=None,phase='unresolved'),
    lambda c:c['next_shot']['in_current_image'].update(coordinate_frame='future',normalized=None),
    lambda c:c['next_shot'].update(target_colour='red')])
def test_ball_associations_do_not_filter_trajectory(context_change):
    r,c=pair();expected=m.make_answer(r,c)
    # Retain provenance identity only; target coordinates and transitions are not supervision.
    changed=copy.deepcopy(c);context_change(changed)
    changed.update({k:c[k] for k in ('source_id','split','source_routes_sha256')})
    assert m.make_answer(r,changed)==expected


@pytest.mark.parametrize('change',[lambda r,c:r['extra_info'].update(split='test'),lambda r,c:r['extra_info'].update(is_visit_final=True),
    lambda r,c:r['extra_info'].update(target_colour='unknown'),lambda r,c:r['ground_truth']['points'].append([1,1]),
    lambda r,c:r['ground_truth']['points'].__setitem__(0,[float('nan'),10])])
def test_reject_invalid_supervision(change):
    r,c=pair();change(r,c)
    with pytest.raises(ValueError):m.make_answer(r,c)


def test_hash_mismatch_fails_loudly():
    r,c=pair();c['source_routes_sha256']='changed'
    with pytest.raises(RuntimeError):m.make_answer(r,c)


def test_prompt_direct_answer_keeps_geometry():
    text=(Path(__file__).resolve().parents[1]/'configs/prompts/sft_point.txt').read_text()
    assert 'native thinking phase' not in text and 'final-only response is incomplete' not in text
    assert '3 to 10' in text and '{target}' in text and 'one sum of radii' in text


def test_prompt_output_contract():
    text=(Path(__file__).resolve().parents[1]/'configs/prompts/sft_point.txt').read_text()
    assert 'exactly two fields: points and point_types' in text
    assert 'shot_target' not in text and 'next_target' not in text


def test_second_recipe_keeps_output_contract_and_starts_fresh():
    import yaml
    root=Path(__file__).resolve().parents[1]
    cfg=yaml.safe_load((root/'configs/sft/point_sft_27b.yaml').read_text())
    text=(root/'configs/prompts/sft_point.txt').read_text()
    assert cfg['trainer']['total_epochs']==2 and cfg['trainer']['save_freq']==20
    assert cfg['model']['lora_adapter_path'] is None and cfg['trainer']['resume_mode']=='disable'
    assert 'visible openings' in text and 'projected edge lengths' in text
    assert 'neither short cushion has a middle pocket' in text
    assert 'exactly two fields: points and point_types' in text
    assert 'Return the final answer directly, without a thinking section or explanation.' in text
    assert '3 to 10' in text and '{target}' in text
