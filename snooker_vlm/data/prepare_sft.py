"""Export supervised shot plans from immutable train labels and source context."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

COLOURS = ['red', 'yellow', 'green', 'brown', 'blue', 'pink', 'black']
TYPES = {'cushion', 'ball_contact', 'turn'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def xy(p):
    return (isinstance(p, list) and len(p) == 2 and
            all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 1000 for v in p))


def make_answer(row, context):
    info = row['extra_info']; gt = row['ground_truth']
    if info['split'] != 'train' or context.get('split') != 'train':
        raise ValueError('non_train')
    if context['source_id'] != row['id'] or context['source_routes_sha256'] != info['source_routes_sha256']:
        raise RuntimeError('Context identity/hash mismatch: '+row['id'])
    if info.get('is_visit_final'):
        raise ValueError('visit_final')
    points, kinds = gt.get('points', []), gt.get('point_types', [])
    if not (3 <= len(points) <= 10 and len(points) == len(kinds) and all(map(xy, points))
            and kinds[:2] == ['start', 'first_contact'] and kinds[-1] == 'stop'
            and all(t in TYPES for t in kinds[2:-1])):
        raise ValueError('invalid_or_out_of_contract_trajectory')
    colour = info.get('target_colour')
    if colour not in COLOURS:
        raise ValueError('invalid_target_colour')
    return dict(points=points, point_types=kinds)


def build_native_rows(args):
    """Use already exported native labels without requiring teacher contexts.

    Keep the original answer-only label validator. Context fields below carry
    same-row provenance only; no next-shot association or rationale is a label.
    Invalid input fails rather than silently changing the comparison cohort.
    """
    source = args.release/'train/data.jsonl'
    heldout = args.release/'test/data.jsonl'
    train = [json.loads(x) for x in source.read_text().splitlines() if x.strip()]
    test = [json.loads(x) for x in heldout.read_text().splitlines() if x.strip()]
    if not train or not test:
        raise ValueError('Both existing dataset splits must be nonempty')
    for label, sequence in [('train', train), ('test', test)]:
        if len({r['id'] for r in sequence}) != len(sequence):
            raise ValueError('Duplicate '+label+' sample ID')
    for name, values in [('id', lambda r:r['id']),
                         ('frame', lambda r:r['extra_info']['frame_key']),
                         ('image', lambda r:r['extra_info']['image_sha256'])]:
        if {values(r) for r in train} & {values(r) for r in test}:
            raise ValueError('Held-out '+name+' overlap')
    prompt = args.prompt.read_text().strip()
    if '{target}' not in prompt:
        raise ValueError('Prompt must specify the current ball-on colour')
    rows, audit = [], []
    for row in train:
        info = row['extra_info']
        identity = dict(source_id=row['id'], split=info['split'],
                        source_routes_sha256=info['source_routes_sha256'])
        answer = make_answer(row, identity)
        if not isinstance(row['images'], list) or len(row['images']) != 1:
            raise ValueError('Expected exactly one pre-shot image')
        image = (source.parent/row['images'][0]).resolve()
        if (not image.is_relative_to(source.parent.resolve()) or not image.is_file()
                or digest(image) != info['image_sha256']):
            raise ValueError('Invalid image path or image checksum: '+row['id'])
        label = '<answer>'+json.dumps(answer,separators=(',',':'),allow_nan=False)+'</answer>'
        rows.append(dict(id=row['id'], messages=[
            dict(role='user',content='<image>\n'+prompt.replace('{target}','a '+info['target_colour']+' ball')),
            dict(role='assistant',content=label)], images=[str(image)], enable_thinking=False))
        audit.append(dict(id=row['id'],frame_key=info['frame_key'],image_sha256=info['image_sha256'],
                          source_routes_sha256=info['source_routes_sha256'],
                          label_origin='automatic_pipeline_trajectory_only'))
    manifest = dict(total_train=len(train),exported=len(rows),excluded={},
        frames=len({r['frame_key'] for r in audit}),test_overlap=0,
        source_sha256=digest(source),heldout_sha256=digest(heldout),prompt_sha256=digest(args.prompt),
        thinking=False,supervision='answer only; no synthetic CoT',
        output_fields=['points','point_types'],next_targets_supervised=False,
        provenance_mode='native_release_labels; no external teacher-context dependency',
        point_counts=dict(Counter(len(json.loads(r['messages'][1]['content'][8:-9])['points']) for r in rows)))
    return rows, audit, manifest


def export_native(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows, audit, manifest = build_native_rows(args)
    args.output.mkdir(parents=True,exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows),args.output/'train.parquet')
    (args.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (args.output/'label_audit.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in audit))
    (args.output/'prompt.txt').write_bytes(args.prompt.read_bytes())
    manifest['train_parquet_sha256'] = digest(args.output/'train.parquet')
    (args.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps(manifest,indent=2))



def export(args):
    import pyarrow as pa
    import pyarrow.parquet as pq
    source = args.release/'train/data.jsonl'; heldout = args.release/'test/data.jsonl'
    contexts = [json.loads(x) for x in args.context.read_text().splitlines() if x.strip()]
    ctx = {r['source_id']:r for r in contexts}
    if len(ctx) != len(contexts): raise RuntimeError('Duplicate source context')
    coverage = json.loads(args.coverage.read_text())
    assert digest(args.context) == coverage['context_files_sha256']['train']
    assert digest(source) == coverage['source_split_sha256']['train']
    test_rows = [json.loads(x) for x in heldout.read_text().splitlines() if x.strip()]
    test_ids = {r['id'] for r in test_rows}
    test_frames = {r['extra_info']['frame_key'] for r in test_rows}
    test_images = {r['extra_info']['image_sha256'] for r in test_rows}
    prompt = args.prompt.read_text().strip()
    rows=[]; audit=[]; excluded=Counter()
    for line in source.open():
        r=json.loads(line); info=r['extra_info']
        assert r['id'] not in test_ids and info['frame_key'] not in test_frames and info['image_sha256'] not in test_images
        try: answer=make_answer(r,ctx[r['id']])
        except ValueError as e:
            excluded[str(e)]+=1;continue
        image=(source.parent/r['images'][0]).resolve()
        assert image.is_relative_to(source.parent.resolve()) and digest(image)==info['image_sha256']
        label='<answer>'+json.dumps(answer,separators=(',',':'))+'</answer>'
        rows.append(dict(id=r['id'],messages=[dict(role='user',content='<image>\n'+prompt.replace('{target}','a '+info['target_colour']+' ball')),
                    dict(role='assistant',content=label)],images=[str(image)],enable_thinking=False))
        audit.append(dict(id=r['id'],frame_key=info['frame_key'],image_sha256=info['image_sha256'],
                          source_routes_sha256=info['source_routes_sha256'],
                          label_origin='automatic_pipeline_trajectory_only'))
    if not rows: raise RuntimeError('No eligible SFT examples')
    args.output.mkdir(parents=True,exist_ok=False)
    pq.write_table(pa.Table.from_pylist(rows),args.output/'train.parquet')
    (args.output/'train.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    (args.output/'label_audit.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in audit))
    # Fixed train-side diagnostic cases, including one longer route if available. Not a generalization score.
    probes=[]
    for category in ['direct','one','multi']:
        candidates=[r for r in rows if (lambda n: n==0 if category=='direct' else n==1 if category=='one' else n>=2)(json.loads(r['messages'][1]['content'][8:-9])['point_types'].count('cushion'))]
        if candidates:probes.append(min(candidates,key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()))
    (args.output/'thinking_probes.json').write_text(json.dumps(probes,ensure_ascii=False,indent=2))
    report=dict(total_train=len(audit)+sum(excluded.values()),exported=len(rows),excluded=dict(excluded),
                frames=len({r['frame_key'] for r in audit}),test_overlap=0,source_sha256=digest(source),
                context_sha256=digest(args.context),prompt_sha256=digest(args.prompt),train_parquet_sha256=digest(args.output/'train.parquet'),
                thinking=False,supervision='answer only; no synthetic CoT',output_fields=['points','point_types'],next_targets_supervised=False,
                point_counts=dict(Counter(len(json.loads(r['messages'][1]['content'][8:-9])['points']) for r in rows)))
    (args.output/'manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--release',type=Path,required=True);p.add_argument('--context',type=Path)
    p.add_argument('--coverage',type=Path);p.add_argument('--prompt',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--native-release',action='store_true',help='Re-export the native train split without external teacher contexts')
    args=p.parse_args()
    if args.native_release:
        if args.context or args.coverage:p.error('--native-release does not use --context/--coverage')
        export_native(args)
    else:
        if not args.context or not args.coverage:p.error('--context and --coverage are required without --native-release')
        export(args)
