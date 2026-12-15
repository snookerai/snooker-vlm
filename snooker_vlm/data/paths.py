"""Resolve supported release layouts without relocating data or images."""
from pathlib import Path
import json


def split_assignments(path):
    value = json.loads(Path(path).read_text())
    result = value.get('assignments', value) if isinstance(value, dict) else None
    if not isinstance(result, dict) or not result or any(
            not isinstance(k, str) or v not in ('train', 'test') for k, v in result.items()):
        raise ValueError('Invalid physical-frame split assignments')
    return result


def data_paths(root):
    root = Path(root).resolve()
    if (root/'qualifying').is_dir():
        root = root/'qualifying'
    if (root/'train/data.jsonl').is_file():
        train, test = root/'train/data.jsonl', root/'test/data.jsonl'
    else:
        train, test = root/'train.jsonl', root/'test.jsonl'
    splits = root/'splits.json'
    for p in (train, test, splits):
        if not p.is_file():
            raise ValueError(f'Missing snooker data file: {p}')
    return train, test, splits
