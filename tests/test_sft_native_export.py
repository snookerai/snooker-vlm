"""Native exports must preserve trajectory supervision and held-out isolation."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / 'snooker_vlm/data/prepare_sft.py'
SPEC = importlib.util.spec_from_file_location('native_sft_export', PATH)
export = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(export)


def fixture(tmp_path):
    release = tmp_path / 'release'
    rows = {}
    for split, frame in [('train', 'frame-train'), ('test', 'frame-heldout')]:
        root = release / split
        (root / 'images').mkdir(parents=True)
        raw = ('image-' + split).encode()
        (root / 'images/shot.jpg').write_bytes(raw)
        rows[split] = dict(
            id='shot-' + split, images=['images/shot.jpg'],
            ground_truth=dict(points=[[100, 200], [300, 400], [500, 600]],
                              point_types=['start', 'first_contact', 'stop']),
            conversations=[dict(from_='assistant', value='DO NOT COPY COT OR FUTURE TARGET')],
            extra_info=dict(split=split, frame_key=frame,
                image_sha256=hashlib.sha256(raw).hexdigest(), source_routes_sha256='route-' + split,
                is_visit_final=False, target_colour='red',
                next_colour_after_red='black', future_coordinate=[999, 999]))
    prompt = tmp_path / 'prompt.txt'
    prompt.write_text('Use the pre-shot image. The ball on is {target}.\nReturn only the trajectory.\n')
    args = SimpleNamespace(release=release, prompt=prompt, output=tmp_path / 'prepared')
    save(args, rows)
    return args, rows


def save(args, rows):
    for split, row in rows.items():
        sequence = row if isinstance(row, list) else [row]
        (args.release / split / 'data.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in sequence))


def build(args):
    method = getattr(export, 'build_native_rows', None)
    assert callable(method), 'Native trajectory-only export is not implemented'
    return method(args)


def test_native_export_matches_the_answer_only_contract(tmp_path):
    args, source = fixture(tmp_path)
    original = (args.release / 'train/data.jsonl').read_bytes()
    rows, audit, manifest = build(args)
    assert len(rows) == len(audit) == manifest['exported'] == 1
    row = rows[0]
    assert row['id'] == source['train']['id'] and row['enable_thinking'] is False
    assert row['messages'][0] == dict(role='user', content='<image>\n' + args.prompt.read_text().strip().replace('{target}', 'a red ball'))
    assert row['messages'][1] == dict(role='assistant', content='<answer>' + json.dumps(source['train']['ground_truth'], separators=(',', ':')) + '</answer>')
    assert set(json.loads(row['messages'][1]['content'][8:-9])) == {'points', 'point_types'}
    assert row['images'] == [str((args.release / 'train/images/shot.jpg').resolve())]
    assert (args.release / 'train/data.jsonl').read_bytes() == original
    assert manifest['source_sha256'] == hashlib.sha256(original).hexdigest()
    assert manifest['thinking'] is False and manifest['next_targets_supervised'] is False
    assert audit[0]['image_sha256'] == source['train']['extra_info']['image_sha256']


def test_future_annotations_do_not_change_the_training_input_or_label(tmp_path):
    args, source = fixture(tmp_path)
    expected = build(args)[0]
    source['train']['extra_info'].update(next_colour_after_red='pink', future_coordinate=[0, 0])
    source['train']['conversations'] = [dict(role='assistant', content='different explanation')]
    save(args, source)
    assert build(args)[0] == expected


@pytest.mark.parametrize('change', [
    lambda r: r['test'].update(id=r['train']['id']),
    lambda r: r['test']['extra_info'].update(frame_key=r['train']['extra_info']['frame_key']),
    lambda r: r['test']['extra_info'].update(image_sha256=r['train']['extra_info']['image_sha256']),
])
def test_heldout_identity_frame_or_image_overlap_is_rejected(tmp_path, change):
    args, rows = fixture(tmp_path)
    change(rows);save(args, rows)
    with pytest.raises(ValueError, match='overlap'):
        build(args)


def test_duplicate_train_ids_are_rejected(tmp_path):
    args, rows = fixture(tmp_path)
    rows['train'] = [rows['train'], copy.deepcopy(rows['train'])]
    save(args, rows)
    with pytest.raises(ValueError, match='Duplicate'):
        build(args)


@pytest.mark.parametrize('change', [
    lambda r: r['extra_info'].update(split='test'),
    lambda r: r['extra_info'].update(is_visit_final=True),
    lambda r: r['ground_truth']['points'][0].__setitem__(0, False),
    lambda r: r['ground_truth']['points'][1].__setitem__(1, float('nan')),
])
def test_invalid_training_labels_fail_without_silently_shrinking_the_split(tmp_path, change):
    args, rows = fixture(tmp_path)
    change(rows['train']);save(args, rows)
    with pytest.raises(ValueError):
        build(args)


def test_corrupted_image_is_rejected(tmp_path):
    args, rows = fixture(tmp_path)
    (args.release / 'train/images/shot.jpg').write_bytes(b'changed')
    with pytest.raises(ValueError, match='image'):
        build(args)


def test_image_path_cannot_escape_training_split(tmp_path):
    args, rows = fixture(tmp_path)
    rows['train']['images'] = ['../test/images/shot.jpg'];save(args, rows)
    with pytest.raises(ValueError, match='image'):
        build(args)
