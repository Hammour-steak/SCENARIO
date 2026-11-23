#!/usr/bin/env python3
"""Run adapt_dataset_release.py in several processes and merge their outputs.

Each worker adapts a disjoint set of groups into its own directory under
``parts/``; the merged manifests keep the group order of the releases.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import adapt_dataset_release as adapter


def merge_outputs(dataset_root, output_root, parts, groups):
    expected_ids = [desc['scene_id'] for group in groups
                    for desc, _ in adapter._group_sample_descriptors(group)]
    records, points = {}, {}
    for part in parts:
        rows = [json.loads(s) for s in (part/'manifest.jsonl').read_text().splitlines() if s.strip()]
        records.update((row['sample_id'], row) for row in rows)
        points.update((row['sample_id'], row) for row in adapter._json(part/'point_trajectories/manifest.json')['records'])
    return adapter.write_manifests(dataset_root, output_root, [records[sid] for sid in expected_ids],
                                   [points[sid] for sid in expected_ids])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, required=True)
    parser.add_argument('--release-root', type=Path, action='append', required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--group-id', action='append', default=[])
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20260829)
    args = parser.parse_args()
    data = args.dataset_root.resolve()
    output = (data / args.output_root).resolve()
    groups = [group for _, group in adapter.release_work(data, args.release_root, args.group_id)]
    workers = min(args.workers, len(groups))
    parts = [output/'parts'/f'worker_{i:02d}' for i in range(workers)]
    logs = output/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
           'NUMEXPR_NUM_THREADS': '1', 'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1'}
    processes, handles = [], []
    try:
        for i, part in enumerate(parts):
            cmd = [sys.executable, '-u', str(Path(adapter.__file__)), '--dataset-root', str(data),
                   '--output-root', str(part.relative_to(data)), '--seed', str(args.seed)]
            for release in args.release_root:
                cmd += ['--release-root', str(release)]
            for group in groups[i::workers]:
                cmd += ['--group-id', group['group_id']]
            handle = (logs/f'worker_{i:02d}.log').open('wb', buffering=0)
            handles.append(handle)
            processes.append(subprocess.Popen(cmd, env=env, stdout=handle, stderr=subprocess.STDOUT))
        print(f'parallel adaptation: {workers} workers, {len(groups)} groups', flush=True)
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError(f'worker exit codes: {codes}; see {logs}')
        print(json.dumps(merge_outputs(data, output, parts, groups), indent=2), flush=True)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        for handle in handles:
            handle.close()


if __name__ == '__main__':
    main()
