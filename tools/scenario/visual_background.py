"""First-frame depth and object mask of a scene, one file per base scene."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np


def load_visual_background(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def from_depth(depth_m, foreground_mask):
    depth = np.asarray(depth_m, dtype=np.float32)
    return {
        "depth_m": depth,
        "foreground_mask": np.asarray(foreground_mask, dtype=bool),
        "image_size_px": np.asarray([depth.shape[1], depth.shape[0]], dtype=np.int32),
    }


def save(path, background):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **background)
    temporary.replace(path)


def materialize(records, manifest_path, cache_root):
    """Link the background of every base scene into the Wan input cache."""
    manifest_path, cache_root = Path(manifest_path).resolve(), Path(cache_root).resolve()
    entries = {r["base_scene_id"]: r for r in json.loads(manifest_path.read_text())["records"]}
    descriptors = {}
    for record in records:
        group = record["base_scene_id"]
        if group in descriptors:
            continue
        source = (manifest_path.parent / entries[group]["path"]).resolve()
        target = cache_root / "visual_background" / f"{group}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            try:
                os.link(source, target)
            except OSError:
                shutil.copyfile(source, target)
        descriptors[group] = {"path": target.relative_to(cache_root).as_posix()}
    return descriptors
