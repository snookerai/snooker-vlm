"""Export must apply only the selected LoRA delta and preserve frozen precision."""
import importlib.util
import json
import hashlib
from pathlib import Path

import pytest
import torch


def module():
    path=Path(__file__).resolve().parents[1]/'snooker_vlm/tools/merge_lora.py'
    assert path.exists(), 'Shard-preserving LoRA exporter is not implemented'
    spec=importlib.util.spec_from_file_location('merge_snooker_lora',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m


def inputs():
    name='model.language_model.layers.0.self_attn.q_proj'
    base={name+'.weight':torch.tensor([[1.,2.],[3.,4.]]),
          'model.language_model.layers.0.linear_attn.A_log':torch.tensor([.12345678])}
    prefix='base_model.model.'+name
    adapter={prefix+'.lora_A.weight':torch.tensor([[1.,0.]]),
             prefix+'.lora_B.weight':torch.tensor([[1.],[2.]])}
    cfg=dict(peft_type='LORA',r=1,lora_alpha=2,bias='none',use_dora=False,
             use_rslora=False,fan_in_fan_out=False,rank_pattern={},alpha_pattern={})
    return name,base,adapter,cfg


def test_only_lora_target_changes_and_source_tensors_are_not_mutated():
    m=module();name,base,adapter,cfg=inputs();original=base[name+'.weight'].clone()
    updates=m.adapter_updates(adapter,cfg,set(base))
    result=m.merge_shard(base,updates)
    assert torch.equal(result[name+'.weight'],torch.tensor([[3.,2.],[7.,4.]]))
    assert torch.equal(base[name+'.weight'],original)
    norm='model.language_model.layers.0.linear_attn.A_log'
    assert result[norm].dtype==torch.float32 and torch.equal(result[norm],base[norm])


def test_bfloat16_target_dtype_is_retained():
    m=module();name,base,adapter,cfg=inputs();base[name+'.weight']=base[name+'.weight'].bfloat16()
    result=m.merge_shard(base,m.adapter_updates(adapter,cfg,set(base)))
    assert result[name+'.weight'].dtype==torch.bfloat16
    assert torch.equal(result[name+'.weight'].float(),torch.tensor([[3.,2.],[7.,4.]]))


@pytest.mark.parametrize('change',[
    lambda c:c.update(use_dora=True),lambda c:c.update(use_rslora=True),
    lambda c:c.update(bias='all'),lambda c:c.update(rank_pattern={'layer':2}),
])
def test_unsupported_adapter_semantics_are_rejected(change):
    m=module();name,base,adapter,cfg=inputs();change(cfg)
    with pytest.raises(ValueError):m.adapter_updates(adapter,cfg,set(base))


def test_missing_pair_or_unknown_model_target_is_rejected():
    m=module();name,base,adapter,cfg=inputs()
    with pytest.raises(ValueError):m.adapter_updates(adapter,cfg,{'other.weight'})
    adapter.pop(next(k for k in adapter if '.lora_B.' in k))
    with pytest.raises(ValueError):m.adapter_updates(adapter,cfg,set(base))


def test_rank_or_shape_mismatch_fails_before_writing_weights():
    m=module();name,base,adapter,cfg=inputs()
    adapter[next(k for k in adapter if '.lora_A.' in k)]=torch.ones(2,2)
    with pytest.raises(ValueError):m.adapter_updates(adapter,cfg,set(base))


def test_nonfinite_adapter_does_not_create_inference_model():
    m=module();name,base,adapter,cfg=inputs()
    adapter[next(k for k in adapter if '.lora_B.' in k)][0,0]=float('nan')
    with pytest.raises(ValueError):m.adapter_updates(adapter,cfg,set(base))


def test_archived_adapter_requires_step_path_and_recorded_content_hash(tmp_path):
    m=module();weights=tmp_path/'weights';weights.mkdir()
    (weights/'adapter_model.safetensors').write_bytes(b'checked adapter')
    metadata=tmp_path/'metadata.json';metadata.write_text(json.dumps(dict(kind='sft',step=398)))
    receipt=tmp_path/'merge-verification.json'
    receipt.write_text(json.dumps(dict(step=398,adapter_sha256=hashlib.sha256(b'checked adapter').hexdigest())))
    proof=m.adapter_source(weights,398,metadata)
    assert proof['kind']=='archived_sft_adapter' and proof['step']==398
    with pytest.raises(ValueError):m.adapter_source(weights,200,metadata)
    (weights/'adapter_model.safetensors').write_bytes(b'altered adapter')
    with pytest.raises(ValueError):m.adapter_source(weights,398,metadata)


def test_normal_checkpoint_still_requires_matching_ready(tmp_path):
    m=module();weights=tmp_path/'adapter';weights.mkdir()
    (tmp_path/'READY.json').write_text(json.dumps(dict(step=398,adapter='adapter',optimizer_saved=True)))
    assert m.adapter_source(weights,398)['kind']=='training_checkpoint'
    with pytest.raises(ValueError):m.adapter_source(weights,200)
