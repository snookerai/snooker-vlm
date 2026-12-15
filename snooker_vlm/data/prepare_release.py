"""Turn the public SnookerBench dataset into the inputs of the training recipes.

The dataset (``train.jsonl``, ``test.jsonl``, ``cot/train_cot.jsonl``) ships without
images. Rebuild them first with ``snookerbench-rebuild-images``, so that every row's
``image`` path exists under ``--dataset``. Then:

    # point SFT (6,398 strokes, answer only)
    python -m snooker_vlm.data.prepare_release sft-point --dataset SnookerBench \
        --prompt configs/prompts/sft_point.txt --output data/sft-point
    # expert CoT SFT (3,283 strokes, native thinking)
    python -m snooker_vlm.data.prepare_release sft-cot --dataset SnookerBench --output data/sft-cot
    # RL: ShareGPT rows read by snooker_vlm.data.rl_dataset (TRAIN_FILE)
    python -m snooker_vlm.data.prepare_release rl --dataset SnookerBench --output data/rl

The SFT outputs (``train.parquet``) hold the same messages as the exports used
for the paper: answer-only labels serialize ``points`` and ``point_types`` compactly;
CoT rows keep the reviewed rationale as ``reasoning_content`` and the four-field
answer (``shot_target``, ``next_target``, ``points``, ``point_types``). Image bytes
may differ from ours (JPEG re-encoding); pixels match up to compression noise.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

SYSTEM_PROMPT = 'You predict the ordered cue-ball trajectory for a snooker shot from its pre-shot image.'
COLOURS = ['red', 'yellow', 'green', 'brown', 'blue', 'pink', 'black']


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def image_path(dataset, row):
    path = (dataset / row['image']).resolve()
    if not path.is_relative_to(dataset.resolve()):
        raise ValueError('image path escapes the dataset: ' + row['image'])
    if not path.is_file():
        raise FileNotFoundError(f'{path} is missing; run snookerbench-rebuild-images first')
    return path


def check_split(train, test):
    for name, key in [('id', lambda r: r['id']), ('game', lambda r: r['frame_key']), ('image', lambda r: r['image_sha256'])]:
        if {key(r) for r in train} & {key(r) for r in test}:
            raise ValueError('train/test overlap in ' + name)
    if any(r['split'] != 'train' for r in train) or any(r['split'] != 'test' for r in test):
        raise ValueError('rows marked with the wrong split')


def legacy_target(row):
    """Wording of the original export prompt (RL replaces it with the frozen prompt)."""
    colour = row.get('target_colour')
    if colour in COLOURS:
        return 'red ball' if colour == 'red' else f'coloured ball, specifically the {colour} ball'
    if row.get('ball_class') == 'red':
        return 'red ball'
    return 'coloured ball'


def sft_point(args, train):
    prompt = args.prompt.read_text().strip()
    if '{target}' not in prompt:
        raise ValueError('the prompt must contain {target}')
    rows = []
    for r in train:
        answer = dict(points=r['points_1000'], point_types=r['point_types'])
        label = '<answer>' + json.dumps(answer, separators=(',', ':'), allow_nan=False) + '</answer>'
        user = '<image>\n' + prompt.replace('{target}', 'a ' + r['target_colour'] + ' ball')
        rows.append(dict(id=r['source_id'], messages=[dict(role='user', content=user), dict(role='assistant', content=label)],
                         images=[str(image_path(args.dataset, r))], enable_thinking=False))
    return rows, dict(supervision='answer only', thinking=False, prompt_sha256=digest(args.prompt))


def sft_cot(args, train):
    by_id = {r['id']: r for r in train}
    rows, mismatched = [], 0
    for c in read_jsonl(args.dataset / 'cot' / 'train_cot.jsonl'):
        r = by_id[c['id']]
        if c['answer']['points'] != r['points_1000'] or c['answer']['point_types'] != r['point_types']:
            mismatched += 1
            continue
        label = '<answer>' + json.dumps(c['answer'], separators=(',', ':'), ensure_ascii=False) + '</answer>'
        rows.append(dict(id=r['source_id'], messages=[
            dict(role='user', content='<image>\n' + c['prompt']),
            dict(role='assistant', content=label, reasoning_content=c['rationale'])],
            images=[str(image_path(args.dataset, r))], enable_thinking=True))
    if mismatched:
        raise ValueError(f'{mismatched} CoT answers disagree with train.jsonl')
    return rows, dict(supervision='reviewed rationale + four-field answer', thinking=True)


def rl(args, train):
    rows = []
    for r in train:
        human = (f'<image>\nThe ball on for this shot is a {legacy_target(r)}. '
                 'Predict the full ordered sequence of cue-ball trajectory points.')
        info = {**r['metadata'], 'id': r['source_id'], 'split': 'train', 'image_sha256': r['image_sha256']}
        rows.append(dict(id=r['source_id'], conversations=[dict(**{'from': 'system'}, value=SYSTEM_PROMPT),
                                                           dict(**{'from': 'human'}, value=human)],
                         images=[str(image_path(args.dataset, r))], videos=[], audios=[], data_source='snooker_trajectory',
                         ground_truth=dict(points=r['points_1000'], point_types=r['point_types']), extra_info=info))
    return rows, dict(supervision='RL ground truth; the dataset adapter swaps in the frozen prompt')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['sft-point', 'sft-cot', 'rl'])
    p.add_argument('--dataset', type=Path, required=True, help='dataset root with train.jsonl, test.jsonl and images/')
    p.add_argument('--prompt', type=Path, help='SFT prompt with {target} (sft-point only)')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args(argv)
    if args.mode == 'sft-point' and not args.prompt:
        p.error('sft-point needs --prompt')
    train = read_jsonl(args.dataset / 'train.jsonl')
    test = read_jsonl(args.dataset / 'test.jsonl')
    check_split(train, test)
    rows, manifest = {'sft-point': sft_point, 'sft-cot': sft_cot, 'rl': rl}[args.mode](args, train)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.mode == 'rl':
        out = args.output / 'data.jsonl'
        out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    else:
        import pyarrow as pa
        import pyarrow.parquet as pq
        out = args.output / 'train.parquet'
        pq.write_table(pa.Table.from_pylist(rows), out)
        if args.prompt:
            (args.output / 'prompt.txt').write_bytes(args.prompt.read_bytes())
    manifest.update(mode=args.mode, rows=len(rows), train_sha256=digest(args.dataset / 'train.jsonl'),
                    output=out.name, output_sha256=digest(out),
                    point_counts=dict(Counter(len(r['points_1000']) for r in train)) if args.mode != 'sft-cot' else None)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
