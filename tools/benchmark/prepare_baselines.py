"""Write the input of one baseline for one benchmark case."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image

from protocol import VIDEO
from release import load_release


def prepare_case(benchmark, case_id, method, output):
    output = Path(output).resolve()
    path = output / 'input.json'
    if path.exists():
        return path
    release = load_release(benchmark, controls=method != 'wan')
    entry = next(e for e in release['entries'] if e['case_id'] == case_id)
    root = Path(release['root'])
    output.mkdir(parents=True, exist_ok=True)
    files = {}
    if method == 'wan':
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scenario'))
        from video_preprocess import cover_center_crop_frames
        with Image.open(root / entry['paths']['first_frame']) as image:
            first = cover_center_crop_frames(np.asarray(image.convert('RGB'))[None], 832, 480)[0]
        Image.fromarray(first).save(output / 'first_frame.png')
        files['first_frame'] = 'first_frame.png'
    else:
        mapping = {'first_frame.png': 'first_frame', 'points.npz': 'points',
                   'control.npz': 'control', 'depth_control.npz': 'control'}
        for filename, artifact in entry['controls'][method]['files'].items():
            shutil.copyfile(root / 'controls' / artifact['path'], output / filename)
            files[mapping[filename]] = filename
    meta = dict(method=method, profile=VIDEO[method], case_id=case_id, object_count=entry['object_count'],
                prompt=entry['conditioning']['text'], artifacts={k: dict(path=v) for k, v in files.items()})
    path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return path
