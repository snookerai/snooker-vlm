"""Exercise the actual exporter on train/holdout provenance fixtures."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from snooker_vlm.fixed8_cot import unpad_plan

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('fixed8_export', ROOT/'snooker_vlm/data/prepare_fixed8.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture(tmp_path):
    release = tmp_path/'release'
    source = tmp_path/'source'
    source.mkdir()
    for part in ('train', 'test'):
        (release/part).mkdir(parents=True)
    image = b'original image bytes'
    sha = hashlib.sha256(image).hexdigest()
    (release/'train'/'one.jpg').write_bytes(image)
    gt = dict(points=[[10, 20], [30, 40], [50, 60]],
              point_types=['start', 'first_contact', 'stop'])
    row = dict(id='original', images=['one.jpg'], ground_truth=gt,
               extra_info=dict(split='train', is_visit_final=False, target_colour='red',
                               image_sha256=sha, frame_key='frame1', source_routes_sha256='routes'))
    (release/'train/data.jsonl').write_text(json.dumps(row)+'\n')
    (release/'test/data.jsonl').write_text(json.dumps(dict(extra_info=dict(
        image_sha256='other_hash', frame_key='frame2')))+'\n')
    (source/'prompt.txt').write_text('Ball on {target}.')
    original = dict(shot_target=dict(colour='red', center=[31, 41]), next_target=None, **gt)
    records = [dict(id='teacher-id', images=[sha+'.jpg'], enable_thinking=True, messages=[
        dict(role='user', content='<image>\nBall on a red ball.'),
        dict(role='assistant', content='<answer>'+json.dumps(original)+'</answer>',
             reasoning_content='Keep this coaching rationale.')])]
    pq.write_table(pa.Table.from_pylist(records), source/'train.parquet')
    (source/'manifest.json').write_text(json.dumps(dict(
        exported=1, train_parquet_sha256=module.digest(source/'train.parquet'),
        prompt_sha256=module.digest(source/'prompt.txt'), output_fields=list(original))))
    prompt = tmp_path/'new_prompt.txt'
    prompt.write_text('Ball on {target}. Use eight slots.')
    return source, release, prompt, tmp_path/'out'


def test_export_preserves_gt_and_reasoning_and_uses_existing_image(tmp_path):
    args = fixture(tmp_path)
    module.export(*args)
    source, release, prompt, output = args
    row, = pq.read_table(output/'train.parquet').to_pylist()
    answer = json.loads(row['messages'][1]['content'][8:-9])
    assert len(answer['points']) == 8
    assert unpad_plan(answer)['points'] == [[10, 20], [30, 40], [50, 60]]
    assert row['messages'][1]['reasoning_content'] == 'Keep this coaching rationale.'
    assert Path(row['images'][0]) == (release/'train/one.jpg').resolve()
    assert json.loads((output/'manifest.json').read_text())['test_overlap'] == 0


def test_split_overlap_is_rejected_before_writing_export(tmp_path):
    args = fixture(tmp_path)
    (args[1]/'test/data.jsonl').write_text(json.dumps(dict(extra_info=dict(
        image_sha256='other_hash', frame_key='frame1')))+'\n')
    with pytest.raises(ValueError, match='split'):
        module.export(*args)
    assert not args[-1].exists()


def test_changed_image_is_rejected(tmp_path):
    args = fixture(tmp_path)
    (args[1]/'train/one.jpg').write_bytes(b'changed image')
    with pytest.raises(ValueError, match='Image hash'):
        module.export(*args)


def test_existing_output_is_never_overwritten(tmp_path):
    args = fixture(tmp_path)
    args[-1].mkdir()
    with pytest.raises(FileExistsError):
        module.export(*args)
