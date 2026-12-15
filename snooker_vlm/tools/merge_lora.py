"""Merge plain language LoRA deltas while retaining every original shard/dtype."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import torch


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while block:=f.read(16*1024*1024):h.update(block)
    return h.hexdigest()


def adapter_source(adapter, step, archive_metadata=None):
    adapter=Path(adapter)
    if archive_metadata is None:
        marker=adapter.parent/'READY.json'
        ready=json.loads(marker.read_text())
        if ready.get('step')!=step or ready.get('adapter')!=adapter.name:
            raise ValueError('Checkpoint step/READY marker differs')
        return dict(kind='training_checkpoint',step=step,marker=str(marker),marker_sha256=sha(marker))
    metadata=Path(archive_metadata)
    record=json.loads(metadata.read_text())
    receipt_path=metadata.parent/'merge-verification.json'
    receipt=json.loads(receipt_path.read_text())
    if (record.get('kind')!='sft' or record.get('step')!=step or receipt.get('step')!=step
            or adapter.resolve()!=(metadata.parent/'weights').resolve()
            or sha(adapter/'adapter_model.safetensors')!=receipt.get('adapter_sha256')):
        raise ValueError('Archived SFT adapter identity, step, path or hash differs')
    return dict(kind='archived_sft_adapter',step=step,metadata=str(metadata),
                metadata_sha256=sha(metadata),merge_verification_sha256=sha(receipt_path),
                recorded_base=receipt.get('base'))


def adapter_updates(weights, config, base_keys):
    r=config.get('r');alpha=config.get('lora_alpha')
    if (config.get('peft_type')!='LORA' or type(r) is not int or r<=0
            or type(alpha) not in (int,float) or not math.isfinite(alpha) or alpha<=0
            or config.get('bias','none')!='none'
            or any(config.get(k) for k in ['use_dora','use_rslora','fan_in_fan_out',
                                          'rank_pattern','alpha_pattern','modules_to_save'])):
        raise ValueError('Only plain rank/alpha language LoRA is supported')
    groups=defaultdict(dict)
    for key,tensor in weights.items():
        if not key.startswith('base_model.model.'):
            raise ValueError('Unexpected adapter tensor namespace: '+key)
        part=next((s for s in ['A','B'] if key.endswith('.lora_'+s+'.weight')),None)
        if part is None:raise ValueError('Unknown adapter tensor: '+key)
        module=key[len('base_model.model.'):-len('.lora_'+part+'.weight')]
        target=module+'.weight'
        if target not in base_keys or not module.startswith('model.language_model.layers.'):
            raise ValueError('Adapter target is absent or outside the language decoder: '+target)
        if part in groups[target] or tensor.ndim!=2 or not torch.isfinite(tensor).all():
            raise ValueError('Invalid adapter matrix: '+key)
        groups[target][part]=tensor
    result={}
    for target,pair in groups.items():
        if set(pair)!={'A','B'} or pair['A'].shape[0]!=r or pair['B'].shape[1]!=r:
            raise ValueError('Incomplete/rank-mismatched adapter: '+target)
        result[target]=(pair['A'],pair['B'],alpha/r)
    if not result:raise ValueError('No adapter deltas')
    return result


@torch.no_grad()
def merge_shard(tensors, updates):
    result=dict(tensors)
    for key,(a,b,scale) in updates.items():
        if key not in tensors:continue
        base=tensors[key]
        if base.ndim!=2 or tuple(base.shape)!=(b.shape[0],a.shape[1]):
            raise ValueError('Base/LoRA shape mismatch: '+key)
        merged=(base.float()+scale*(b.float()@a.float())).to(base.dtype)
        if not torch.isfinite(merged).all():raise ValueError('Nonfinite merged tensor: '+key)
        result[key]=merged.contiguous()
    return result


def main():
    from safetensors import safe_open
    from safetensors.torch import load_file,save_file
    p=argparse.ArgumentParser(description=__doc__)
    for n in ['base','adapter','output']:p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--step',type=int,required=True)
    p.add_argument('--archive-metadata',type=Path,
                   help='Explicit archived SFT metadata; requires its recorded adapter hash/step/path')
    a=p.parse_args();torch.set_num_threads(8)
    provenance=adapter_source(a.adapter,a.step,a.archive_metadata)
    cfg=json.loads((a.adapter/'adapter_config.json').read_text())
    index=json.loads((a.base/'model.safetensors.index.json').read_text())['weight_map']
    adapter=load_file(a.adapter/'adapter_model.safetensors',device='cpu')
    updates=adapter_updates(adapter,cfg,set(index))
    a.output.mkdir(parents=True,exist_ok=False)
    started=time.time();total=0;changed=set();outputs={}
    for name in sorted(set(index.values())):
        source=a.base/name;tensors=load_file(source,device='cpu')
        if set(tensors)!={key for key,value in index.items() if value==name}:
            raise ValueError('Source shard/index mismatch: '+name)
        with safe_open(source,framework='pt',device='cpu') as f:metadata=f.metadata()
        merged=merge_shard(tensors,updates)
        assert all(merged[k].dtype==v.dtype and merged[k].shape==v.shape for k,v in tensors.items())
        changed.update(set(tensors)&set(updates));total+=len(tensors)
        target=a.output/name;stage=target.with_name(target.name+'.partial')
        save_file(merged,stage,metadata=metadata);stage.replace(target)
        outputs[name]=dict(bytes=target.stat().st_size,sha256=sha(target))
        print(json.dumps(dict(event='merged_shard',file=name,tensors=len(tensors))),flush=True)
        del merged,tensors
    assert changed==set(updates)
    for source in a.base.iterdir():
        if source.is_file() and source.suffix!='.safetensors' and not source.name.endswith('.incomplete'):
            shutil.copy2(source,a.output/source.name)
    receipt=dict(step=a.step,base=str(a.base),adapter=str(a.adapter),output=str(a.output),
                 adapter_source=provenance,
                 adapter_sha256=sha(a.adapter/'adapter_model.safetensors'),
                 adapter_config_sha256=sha(a.adapter/'adapter_config.json'),
                 base_config_sha256=sha(a.base/'config.json'),
                 base_index_sha256=sha(a.base/'model.safetensors.index.json'),
                 modified_tensors=len(changed),total_tensors=total,dtypes_and_shapes_preserved=True,
                 elapsed_seconds=time.time()-started,shards=outputs)
    (a.output/'merge-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
