"""Convert verified CoT SFT labels to eight slots without changing the split."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile

from snooker_vlm.fixed8_cot import convert_record, unpad_plan


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def export(source, release, prompt, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    manifest = json.loads((source / 'manifest.json').read_text())
    if digest(source / 'train.parquet') != manifest['train_parquet_sha256']:
        raise ValueError('Original SFT parquet hash mismatch')
    original_prompt = (source / 'prompt.txt').read_text()
    if digest(source / 'prompt.txt') != manifest['prompt_sha256']:
        raise ValueError('Original SFT prompt hash mismatch')
    train = [json.loads(line) for line in (release / 'train/data.jsonl').open()]
    by_hash = {r['extra_info']['image_sha256']: r for r in train}
    if len(by_hash) != len(train):
        raise ValueError('Ambiguous training image identity')
    holdout = [json.loads(line) for line in (release / 'test/data.jsonl').open()]
    test_hashes = {r['extra_info']['image_sha256'] for r in holdout}
    test_frames = {r['extra_info']['frame_key'] for r in holdout}
    template = prompt.read_text()
    if template.count('{target}') != 1:
        raise ValueError('Expected one ball-on placeholder')
    records, audit, ids, counts = [], [], set(), Counter()
    for row in pq.read_table(source / 'train.parquet').to_pylist():
        sha = Path(row['images'][0]).stem
        r = by_hash[sha]; info = r['extra_info']
        if (sha in test_hashes or info['frame_key'] in test_frames
                or info['split'] != 'train' or info.get('is_visit_final') or row['id'] in ids):
            raise ValueError('Invalid training identity/split/final shot')
        colour = info['target_colour']
        if row['messages'][0]['content'] != '<image>\n' + original_prompt.strip().replace('{target}', 'a ' + colour + ' ball'):
            raise ValueError('Source question differs from frozen prompt')
        original = json.loads(row['messages'][1]['content'][8:-9])
        if any(original[k] != r['ground_truth'][k] for k in ('points', 'point_types')):
            raise ValueError('Original SFT trajectory differs from frozen GT')
        image = (release / 'train' / r['images'][0]).resolve(strict=True)
        if digest(image) != sha:
            raise ValueError('Image hash mismatch')
        new = convert_record(row, template, colour)
        padded = json.loads(new['messages'][1]['content'][8:-9])
        if unpad_plan(padded) != original:
            raise ValueError('Real labels or auxiliary targets were altered')
        new['images'] = [str(image)]
        records.append(new); ids.add(row['id']); counts[len(original['points'])] += 1
        audit.append(dict(id=row['id'], source_id=r['id'], frame_key=info['frame_key'],
                          real_points=len(original['points']), image_sha256=sha,
                          source_routes_sha256=info['source_routes_sha256']))
    if len(records) != manifest['exported']:
        raise ValueError('SFT sample count changed')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix='.fixed8-', dir=output.parent) as tmp:
        stage = Path(tmp) / 'data'; stage.mkdir()
        pq.write_table(pa.Table.from_pylist(records), stage / 'train.parquet')
        (stage / 'prompt.txt').write_bytes(prompt.read_bytes())
        (stage / 'label_audit.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in audit))
        probes = []
        for n in sorted(counts):
            probes.append(next(r for r, a in zip(records, audit) if a['real_points'] == n))
        (stage / 'thinking_probes.json').write_text(json.dumps(probes, indent=2))
        report = dict(exported=len(records), frames=len({a['frame_key'] for a in audit}), test_overlap=0,
                      thinking=True, output_protocol='fixed8', point_slots=8, padding_point=[0, 0],
                      padding_type='padding', point_counts=dict(counts),
                      output_fields=manifest['output_fields'], source_parquet_sha256=digest(source/'train.parquet'),
                      prompt_sha256=digest(prompt), train_parquet_sha256=digest(stage/'train.parquet'),
                      v2_train_sha256=digest(release/'train/data.jsonl'),
                      v2_holdout_sha256=digest(release/'test/data.jsonl'),
                      supervision='Original CoT and targets; loss includes all eight coordinate/type slots')
        (stage / 'manifest.json').write_text(json.dumps(report, indent=2))
        stage.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'release', 'prompt', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    export(a.source, a.release, a.prompt, a.output)
