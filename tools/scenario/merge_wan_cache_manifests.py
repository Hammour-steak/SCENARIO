#!/usr/bin/env python3
"""Merge the shard manifests of one Wan input cache, in the order of the dataset manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from records import iter_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.shard]
    first = payloads[0]
    records = {record["sample_id"]: record for payload in payloads for record in payload["records"]}
    source = Path(first["dataset_root"]) / first["source_manifest"]
    order = {record["sample_id"]: index for index, record in enumerate(iter_jsonl(source))}
    merged = {**first, "records": sorted(records.values(), key=lambda item: order[item["sample_id"]])}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(json.dumps({"manifest": args.output.as_posix(), "records": len(merged["records"]), "shards": len(args.shard)}))


if __name__ == "__main__":
    main()
