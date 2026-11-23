import json
from pathlib import Path
from typing import Iterable


def dynamic_objects(record: dict) -> list[dict]:
    """Objects of a training record, in the slot order of its trajectories."""
    return record["conditioning"]["physics"]["objects"]


def iter_jsonl(path: Path) -> Iterable[dict]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)
