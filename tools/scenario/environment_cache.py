#!/usr/bin/env python3
"""Sample the environment points of every base scene.

The points cover the static collision geometry that is visible in the first
frame, extended locally into the regions that the objects hide. SCENARIO-Bench
ships the same points as environment.npz.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path

import numpy as np
import torch

from local_relation_attention import ENVIRONMENT_KEYS, load_point_trajectory
from project_defaults import ENVIRONMENT_CACHE
from track_maps import clip_range
from training_cache import load_training_cache
from visible_environment import NO_VISIBLE_SURFACE


class EnvironmentStore:
    def __init__(self, manifest):
        self.path = Path(manifest).resolve()
        rows = json.loads(self.path.read_text())["records"]
        self.records = {row["base_scene_id"]: row for row in rows}

    def load(self, item):
        row = self.records[item["base_scene_id"]]
        with np.load(self.path.parent / row["path"], allow_pickle=False) as archive:
            return {key: torch.from_numpy(archive[key].copy()) for key in ENVIRONMENT_KEYS}


def _prepare_one(job):
    from adapt_dataset_release import implicit_environment_components, load_fixture, sample_environment, stable_seed
    from visual_background import load_visual_background
    item, output_root = job
    dataset_root, artifact_root = Path(item["dataset_root"]), Path(item["artifact_root"])
    destination = output_root / "scenes" / f"{item['base_scene_id']}.npz"
    if not destination.exists():
        record = item["record"]
        metadata = json.loads((dataset_root / record["target"]["metadata"]).read_text())
        payload = load_point_trajectory(dataset_root, item["point_track"])
        camera = payload["camera_from_world"]
        intrinsics = payload["camera_intrinsics"]
        size = tuple(payload["image_size_px"].tolist())
        background = load_visual_background(artifact_root / item["visual_background"]["path"])
        fixture, components = load_fixture(dataset_root / record["release_root"], metadata)
        components = [*components, *implicit_environment_components(
            metadata, fixture, camera, intrinsics, image_size_px=size)]
        try:
            environment = sample_environment(
                components, camera, intrinsics, *clip_range(payload),
                np.random.default_rng(stable_seed(item["base_scene_id"], 20261012)),
                image_size_px=size, visual_background=background)
            arrays = dict(zip(ENVIRONMENT_KEYS, (environment["xyz_camera"], environment["normal_camera"],
                                                environment["friction"], environment["restitution"])))
        except ValueError as exc:
            # A scene without visible static surface has no environment points.
            if str(exc) != NO_VISIBLE_SURFACE:
                raise
            arrays = {key: np.empty((0, 3 if i < 2 else 1), np.float32) for i, key in enumerate(ENVIRONMENT_KEYS)}
        arrays = {key: value.astype(np.float32) for key, value in arrays.items()}
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f"{destination.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(destination)
    with np.load(destination, allow_pickle=False) as archive:
        count = len(archive[ENVIRONMENT_KEYS[0]])
    return {"base_scene_id": item["base_scene_id"],
            "path": destination.relative_to(output_root).as_posix(),
            "point_count": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ENVIRONMENT_CACHE.parent)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bases = {item["base_scene_id"]: item for item in load_training_cache(args.cache_manifest)
             if item["record"]["sweep"]["mode"] == "base"}
    jobs = [(item, output) for item in bases.values()]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for row in executor.map(_prepare_one, jobs):
            rows.append(row)
            if len(rows) % 25 == 0 or len(rows) == len(jobs):
                print(json.dumps({"completed": len(rows), "total": len(jobs),
                                  "empty": sum(x["point_count"] == 0 for x in rows)}), flush=True)
    (output / "manifest.json").write_text(json.dumps({"records": rows}, indent=2, sort_keys=True))
    print(json.dumps({"base_scenes": len(rows), "manifest": str(output / "manifest.json")}), flush=True)


if __name__ == "__main__":
    main()
