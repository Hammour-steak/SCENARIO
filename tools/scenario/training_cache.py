"""Wan input caches and the training collection that joins them.

A collection lists the cache manifests of all splits and leaves out every base
scene whose first frame also occurs in another split.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def excluded_base_scenes(records: list[dict]) -> list[str]:
    """Base scenes that share a first frame with a base scene of another split."""
    frames = {}
    for item in records:
        frames.setdefault(item["source_first_frame_sha256"], {})[item["base_scene_id"]] = item["split"]
    return sorted({scene for members in frames.values() if len(set(members.values())) > 1 for scene in members})


def join_caches(manifests) -> list[dict]:
    """Records of several cache manifests, each with the roots of its own cache."""
    records = []
    for path in manifests:
        cache = json.loads(Path(path).read_text(encoding="utf-8"))
        roots = {"dataset_root": cache["dataset_root"], "artifact_root": cache["artifact_root"]}
        records.extend({**item, **roots} for item in cache["records"])
    return records


def load_training_cache(manifest: Path) -> list[dict]:
    """Records of one cache manifest or of a training collection."""
    manifest = Path(manifest).resolve()
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    if "sources" in payload:
        excluded = set(payload["excluded_base_scene_ids"])
        records = [
            item for item in join_caches(manifest.parent / path for path in payload["sources"])
            if item["base_scene_id"] not in excluded
        ]
    else:
        records = join_caches([manifest])
    if excluded_base_scenes(records):
        raise ValueError(
            "first frames are shared across dataset splits; build the training "
            "collection with prepare_training_collection.py"
        )
    return records
