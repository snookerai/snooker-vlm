"""Re-encode the audited trajectory SFT split without changing samples or geometry."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from snooker_vlm.fixed8 import pack, unpack


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    p=argparse.ArgumentParser()
    for name in ('source','release','prompt','output'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args();manifest=json.loads((a.source/'manifest.json').read_text())
    assert sha(a.source/'train.parquet')==manifest['train_parquet_sha256']
    assert sha(a.release/'train/data.jsonl')==manifest['source_sha256']
    originals={r['id']:r for r in map(json.loads,(a.release/'train/data.jsonl').read_text().splitlines())}
    old=pq.read_table(a.source/'train.parquet').to_pylist(); assert len(old)==len(originals)==len({r['id'] for r in old})
    prompt=a.prompt.read_text().strip(); rows=[];counts=Counter()
    for r in old:
        src=originals[r['id']];info=src['extra_info'];assert info['split']=='train' and not info['is_visit_final']
        gt=src['ground_truth']; label=json.loads(r['messages'][1]['content'][8:-9]);assert label==gt
        assert sha(Path(r['images'][0]))==info['image_sha256']
        encoded=pack(gt);assert unpack(encoded)==gt
        counts[len(gt['points'])]+=1
        r['messages']=[{'role':'user','content':'<image>\n'+prompt.replace('{target}','a '+info['target_colour']+' ball')},
                       {'role':'assistant','content':'<answer>'+json.dumps(encoded,separators=(',',':'))+'</answer>'}]
        r['enable_thinking']=False;rows.append(r)
    a.output.mkdir(parents=True,exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows),a.output/'train.parquet')
    (a.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    manifest.update(exported=len(rows),point_counts=dict(counts),output_contract='fixed8_pad_v1',slots=8,
        source_prepared_manifest_sha256=sha(a.source/'manifest.json'),prompt_sha256=sha(a.prompt),
        train_parquet_sha256=sha(a.output/'train.parquet'),padding_type='pad',padding_coordinate=[0,0],
        real_labels_roundtrip_verified=True,thinking=False)
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':main()
