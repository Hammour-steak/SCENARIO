"""Read a downloaded SCENARIO-Bench release."""
from __future__ import annotations

import json
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def load_release(root, *, controls=False):
    """Return the 180 cases with their sample files and, optionally, baseline controls."""
    root = Path(root).resolve()
    entries = read_json(root / 'selection.json')['entries']
    samples = {e['case_id']: e['sample'] for e in read_json(root / 'manifest.json')['entries']}
    control_rows = {}
    if controls:
        control_rows = {e['case_id']: e['methods'] for e in read_json(root / 'controls/manifest.json')['entries']}
    result = []
    for entry in entries:
        sample = read_json(root / samples[entry['case_id']])
        row = dict(entry, paths=sample['paths'], conditioning=sample['conditioning'])
        if controls:
            row['controls'] = control_rows[entry['case_id']]
        result.append(row)
    return dict(root=str(root), entries=result)
