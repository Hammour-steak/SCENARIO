"""Benchmark release reading, frame alignment, scores and baseline control inputs."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools/benchmark'))
from fvd import frechet_distance
from protocol import SEED
from release import load_release
from run_benchmark import common_frames, frame_scores, region_scores, summarize
from vace_inputs import sparse_observations


@pytest.fixture
def release(tmp_path):
    root = tmp_path/'benchmark'
    root.mkdir()
    entries, samples = [], []
    for i in range(1, 181):
        slot = (i-1)//3+1
        role = ('base', 'low', 'high')[(i-1) % 3]
        n = (slot-1)//20+1
        cid = f'{slot:03d}_{n}obj_{role}'
        entry = dict(case_id=cid, sample_id=f'sample{i}', base_scene_id=f'base{slot}', slot=slot, role=role,
                     object_ids=[str(j) for j in range(n)], target_object_id='0', parameter='mass_kg',
                     value=float(i), object_count=n, variant='base' if role == 'base' else 'sweep',
                     split='test', seed=SEED)
        path = root/f'{cid}.json'
        path.write_text(json.dumps(dict(entry, paths={}, conditioning={'text': 'prompt'})))
        samples.append(dict(case_id=cid, sample=path.name))
        entries.append(entry)
    (root/'selection.json').write_text(json.dumps(dict(seed=SEED, sample_count=180, entries=entries)))
    (root/'manifest.json').write_text(json.dumps(dict(sample_count=180, entries=samples)))
    return root


def test_release_has_all_cases(release):
    entries = load_release(release)['entries']
    assert len(entries) == 180
    assert entries[0]['conditioning'] == {'text': 'prompt'}


def test_common_frames_keep_timestamps():
    native = np.broadcast_to(np.arange(97, dtype=np.uint8)[:, None, None, None], (97, 480, 832, 3)).copy()
    common = common_frames(native, 'target')
    np.testing.assert_array_equal(common[:, 0, 0, 0], np.arange(0, 97, 2))
    das = np.full((49, 480, 720, 3), 255, np.uint8)
    das[:, 32:447] = common
    np.testing.assert_array_equal(common_frames(das, 'das'), common)
    for method in ('vace_trajectory', 'vace_depth'):
        np.testing.assert_array_equal(common_frames(native[::2], method), common)
    for method in ('scenario', 'wan'):
        np.testing.assert_array_equal(common_frames(native, method), common)


def test_scores_skip_the_shared_first_frame():
    target = np.full((49, 415, 720, 3), 100, np.uint8)
    pred = target.copy()
    pred[0] = 0
    pred[1:] = 110
    received = []

    def perceptual(a, b):
        received.append((len(a), int(a[0, 0, 0, 0])))
        return [0.2]*len(a)
    result = frame_scores(pred, target, perceptual)
    assert result['psnr_db'] == pytest.approx(10*math.log10(255**2/100))
    assert result['lpips_alex'] == pytest.approx(.2)
    assert received == [(48, 110)]


def test_ssim_identity_and_degradation():
    from video_metrics import ssim_rgb
    image = np.random.default_rng(3).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    assert ssim_rgb(image, image) == pytest.approx(1, abs=1e-12)
    shifted = np.clip(image.astype(np.int16)+40, 0, 255).astype(np.uint8)
    assert 0 < ssim_rgb(image, shifted) < 1


def test_regions_average_frames_then_objects():
    truth = np.zeros((49, 415, 720, 3), np.uint8)
    pred = truth.copy()
    pred[:, :10, :10] = 10
    pred[:, 20:30, 20:30] = 20
    boxes = [[[0, 0, 10, 10], [20, 20, 30, 30]]]*49
    active = np.zeros((49, 2), bool)
    active[1, 0] = True
    active[1:4, 1] = True
    plan = dict(object_ids=['a', 'b'], boxes_xyxy=boxes,
                regions=dict(object=active.tolist(), contact=np.zeros_like(active).tolist()))
    scores = region_scores(pred, truth, plan, lambda a, b: [.1]*len(a))
    expected = np.mean([20*np.log10(255/10), 20*np.log10(255/20)])
    assert scores['object']['psnr_db'] == pytest.approx(expected)
    assert scores['contact'] is None


def test_summary_counts_only_cases_with_a_region():
    rows = []
    for i in range(3):
        metric = dict(psnr_db=i, ssim=i, lpips_alex=i)
        rows.append(dict(case_id=str(i), method='scenario', full_frame=metric, object=metric,
                         contact=metric if i else None))
    summary = summarize(rows, ['scenario'])['scenario']
    assert summary['full_frame']['psnr_db'] == 1
    assert (summary['contact']['cases'], summary['contact']['psnr_db']) == (2, 1.5)


def test_frechet_distance_of_shifted_features():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(200, 8))
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-8)
    assert frechet_distance(a, a+1) == pytest.approx(8, rel=1e-6)


def test_point_patches_keep_first_appearance_and_move_with_tracks():
    first = np.full((480, 832, 3), 50, np.uint8)
    first[46:54, 46:54] = 200
    b = dict(first_rgb=first, background_xy=np.array([[100, 100]]),
             xy=np.tile([[[50., 50.]]], (49, 1, 1)), depth=np.ones((49, 1)),
             retain=np.ones((49, 1), bool), source_masks=np.ones((1, 8, 8), bool))
    b['xy'][1:] = [70., 50.]
    rgb, mask = sparse_observations(b)
    assert np.all(mask[0] == 0) and np.array_equal(rgb[0], first)
    assert np.all(rgb[1, 46:54, 66:74] == 200)
    assert np.all(rgb[1, 96:104, 96:104] == 50)
    assert np.all(rgb[mask == 255] == 127)
