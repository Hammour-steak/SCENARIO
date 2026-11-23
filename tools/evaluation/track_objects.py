#!/usr/bin/env python3
"""Track the moving objects of every generated video for the sweep score.

Each group shares first-frame object masks, built with SAM 2 from the projected
object points and the ground-truth foreground. SAM 2 then follows the masks
through each video on the common 720 x 415 view, and the mask centers are saved
as observations/<method>/<case_id>.npz for benchmark/score_sweep.py of
SCENARIO-Data.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / 'tools/benchmark'), str(PROJECT / 'tools/scenario'), str(Path(__file__).parent)]
from mask_tracking import build_tracker, initial_masks, track_video
from protocol import EVAL_SIZE
from run_benchmark import common_frames, load_run, outputs
from video_preprocess import cover_center_crop_frames

MIN_AREA = 16
SAM_CONFIG = 'configs/sam2.1/sam2.1_hiera_s.yaml'


def crop_points(xy, source_size, target_size=(832, 480)):
    """Map pixel coordinates through the cover resize and center crop of the video inputs."""
    sw, sh = source_size
    tw, th = target_size
    scale = max(tw / sw, th / sh)
    rw, rh = max(tw, round(sw * scale)), max(th, round(sh * scale))
    out = np.asarray(xy, np.float64).copy()
    out[..., 0] = (out[..., 0] + .5) * rw / sw - .5 - (rw - tw) // 2
    out[..., 1] = (out[..., 1] + .5) * rh / sh - .5 - (rh - th) // 2
    return out


def to_common(frames):
    native = cover_center_crop_frames(frames, 832, 480)
    return np.stack([cv2.resize(f, EVAL_SIZE, interpolation=cv2.INTER_AREA) for f in native])


def first_frame_inputs(root, base):
    """First frame, ground-truth foreground and one box per object on the common view."""
    width, height = EVAL_SIZE
    with Image.open(root / base['paths']['first_frame']) as image:
        first = to_common(np.asarray(image.convert('RGB'))[None])[0]
    with np.load(root / base['paths']['background'], allow_pickle=False) as z:
        mask = np.repeat(z['foreground_mask'][None, ..., None], 3, -1).astype(np.uint8)
    mask = cover_center_crop_frames(mask, 832, 480, cv2.INTER_NEAREST)[0, ..., 0]
    foreground = cv2.resize(mask, EVAL_SIZE, interpolation=cv2.INTER_NEAREST).astype(bool)
    with np.load(root / base['paths']['points'], allow_pickle=False) as z:
        xy = crop_points(z['tracks_xy_px'][0], tuple(z['image_size_px']))
        valid = z['valid'][0]
    xy = (xy + .5) * np.array([width / 832, height / 480]) - .5
    boxes = []
    for o in range(len(base['object_ids'])):
        inside = (valid[o] & np.isfinite(xy[o]).all(-1) & (xy[o, :, 0] >= 0) & (xy[o, :, 0] < width)
                  & (xy[o, :, 1] >= 0) & (xy[o, :, 1] < height))
        points = xy[o, inside]
        lo, hi = points.min(0), points.max(0)
        margin = np.maximum(6.9, .15 * (hi - lo))
        boxes.append([*np.maximum(0, lo - margin), *np.minimum([width - 1, height - 1], hi + margin)])
    return first, foreground, np.asarray(boxes)


def centers_and_visibility(masks):
    area = masks.sum(axis=(-2, -1))
    centers = np.full((*area.shape, 2), np.nan)
    for t, o in zip(*np.nonzero(area >= MIN_AREA)):
        y, x = np.nonzero(masks[t, o])
        centers[t, o] = [x.mean(), y.mean()]
    return centers, (area >= MIN_AREA).astype(np.int8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, required=True, help='run directory of tools/benchmark/run_benchmark.py')
    parser.add_argument('--checkpoint', type=Path, required=True, help='SAM 2.1 hiera small checkpoint')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    selection = load_run(args.run.resolve())
    root = Path(selection['benchmark'])
    predictor = build_tracker(args.checkpoint, SAM_CONFIG, args.device)
    entries = selection['entries']
    for index in range(0, len(entries), 3):
        group = entries[index:index + 3]
        first, foreground, boxes = first_frame_inputs(root, group[0])
        seeds = initial_masks(predictor, first, boxes, foreground, minimum=MIN_AREA)
        for method in selection['methods']:
            for entry in group:
                path = args.run / 'observations' / method / f"{entry['case_id']}.npz"
                if path.exists():
                    continue
                with np.load(outputs(args.run, entry['case_id'], method)[2], allow_pickle=False) as z:
                    rgb = common_frames(z['rgb'], method)
                rgb[0] = first
                centers, visibility = centers_and_visibility(track_video(predictor, rgb, seeds))
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, centers=centers, visibility=visibility)
                print(entry['case_id'], method, json.dumps(visibility.sum(0).tolist()), flush=True)


if __name__ == '__main__':
    main()
