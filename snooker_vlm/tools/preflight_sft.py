"""Check real image/template/label masking before any optimizer update."""
import json
from pathlib import Path
from transformers import AutoProcessor
from train_snooker_sft import arguments, configuration
from snooker_vlm.data.sft_dataset import SnookerSFTDataset

if __name__=='__main__':
    a=arguments();c=configuration(a)
    p=AutoProcessor.from_pretrained(a.model,local_files_only=True)
    ds=SnookerSFTDataset(str(a.data/'train.parquet'),p.tokenizer,c.data,p)
    indices=sorted(set([0,len(ds)-1]+[i*len(ds)//32 for i in range(32)]))
    manifest=json.loads((a.data/"manifest.json").read_text())
    if manifest.get('output_protocol') == 'fixed8':
        # Include the longest textual labels as well as evenly spaced examples.
        lengths = []
        for i, row in enumerate(ds.dataframe.to_dict('records')):
            assistant = row['messages'][1]
            lengths.append((len(assistant['content']) + len(assistant.get('reasoning_content') or ''), i))
        indices = sorted(set(indices + [i for _, i in sorted(lengths, reverse=True)[:8]]))
    report=[]
    for i in indices:
        r=ds[i];ids=r['input_ids'];mask=r['loss_mask'].bool()
        assert mask.sum()>0 and not mask[0] and r['position_ids'].shape==(4,len(ids))
        target=p.tokenizer.decode(ids[mask],skip_special_tokens=False,clean_up_tokenization_spaces=False)
        thinking=bool(ds.enable_thinking[i])
        obj=json.loads(target.split('<answer>',1)[1].split('</answer>',1)[0])
        fields={'points','point_types'} | ({'shot_target','next_target'} if thinking else set())
        assert set(obj)==fields and ('</think>' in target)==thinking
        if manifest.get('output_protocol') == 'fixed8':
            from snooker_vlm.fixed8_cot import unpad_plan
            unpad_plan(obj)
        if manifest.get('output_contract')=='fixed8_pad_v1':
            from snooker_vlm.fixed8 import unpack
            unpack(obj)
        report.append(dict(index=i,tokens=len(ids),supervised_tokens=int(mask.sum()),point_count=len(obj['points']),thinking=thinking))
    a.output.mkdir(parents=True,exist_ok=True)
    result=dict(rows=len(ds),checked=len(report),exact_native_prefix=True,thinking_tokens_supervised=any(x['thinking'] for x in report),
                max_sample_tokens=max(x['tokens'] for x in report),samples=report)
    (a.output/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
