"""Training collection: several caches in separate roots, without split leakage."""
import json
from pathlib import Path

import pytest

from prepare_training_collection import prepare_collection
from training_cache import load_training_cache


def write_cache(root: Path, name: str, items: list[tuple[str, str, str, str]]) -> Path:
    """One cache with records given as (sample_id, base_scene_id, split, first-frame hash)."""
    cache = root / name
    cache.mkdir(parents=True)
    records = [{"sample_id": sample, "base_scene_id": group, "split": split,
                "source_first_frame_sha256": frame, "record": {"split": split}}
               for sample, group, split, frame in items]
    path = cache / "manifest.json"
    path.write_text(json.dumps({"dataset_root": str(root / f"data_{name}"), "artifact_root": str(cache),
                                "records": records}))
    return path


@pytest.fixture
def caches(tmp_path):
    return [
        write_cache(tmp_path, "1obj", [("a", "g1", "train", "f1"), ("b", "g1", "train", "f1")]),
        write_cache(tmp_path, "2obj", [("c", "g2", "validation", "f1"), ("d", "g3", "validation", "f3")]),
        write_cache(tmp_path, "3obj", [("e", "g4", "train", "f4")]),
    ]


def test_records_keep_the_roots_of_their_own_cache(tmp_path, caches):
    records = load_training_cache(caches[0])
    assert [item["sample_id"] for item in records] == ["a", "b"]
    assert (records[0]["artifact_root"], records[0]["dataset_root"]) == (str(caches[0].parent), str(tmp_path / "data_1obj"))


def test_collection_drops_base_scenes_that_share_a_first_frame_across_splits(tmp_path, caches):
    report = prepare_collection(caches, tmp_path / "collection.json")
    assert report["excluded_base_scenes"] == 2 and report["retained_records"] == 2
    records = load_training_cache(tmp_path / "collection.json")
    assert [item["sample_id"] for item in records] == ["d", "e"]
    assert records[1]["dataset_root"] == str(tmp_path / "data_3obj")


def test_training_refuses_caches_with_split_leakage(tmp_path, caches):
    collection = tmp_path / "raw.json"
    collection.write_text(json.dumps({"sources": [str(path) for path in caches], "excluded_base_scene_ids": []}))
    with pytest.raises(ValueError, match="shared across dataset splits"):
        load_training_cache(collection)
