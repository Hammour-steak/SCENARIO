#!/usr/bin/env python3
"""Join the Wan input caches into the training collection.

Base scenes whose first frame occurs in more than one split are left out.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from training_cache import excluded_base_scenes, join_caches


def prepare_collection(caches: list[Path], output: Path) -> dict:
    sources = [str(Path(path).resolve()) for path in caches]
    records = join_caches(sources)
    excluded = excluded_base_scenes(records)
    kept = [item for item in records if item["base_scene_id"] not in set(excluded)]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"sources": sources, "excluded_base_scene_ids": excluded}, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "output": str(output),
        "records": len(records),
        "retained_records": len(kept),
        "excluded_base_scenes": len(excluded),
        "retained_splits": dict(sorted(Counter(item["split"] for item in kept).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, action="append", required=True,
                        help="Wan input cache manifest; repeat for every object count")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare_collection(args.cache, args.output), indent=2))


if __name__ == "__main__":
    main()
