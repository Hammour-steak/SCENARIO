#!/usr/bin/env python3
"""Render the first-frame depth and object mask of every base scene with Blender.

Every base video is first matched to the generation metadata it was rendered
from, found by the hash stored in the release. Blender then rebuilds the render
meshes of the first frame and casts one ray per pixel.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from training_cache import digest


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def simulation_record_for(root: Path, metadata: Path, sample_id: str) -> Path:
    for ancestor in metadata.parents:
        if not ancestor.is_relative_to(root):
            break
        candidate = ancestor / "physics" / sample_id / "simulation_record.json"
        if candidate.is_file():
            return candidate


def bind_sources(dataset_root: Path, records: list[dict], source_roots: list[Path],
                 index_path: Path, external_dataset_roots: list[Path]) -> list[dict]:
    """Find the generation metadata of every record by the SHA-256 that its release metadata stores."""
    allowed_roots = [dataset_root, *external_dataset_roots]
    source_roots = [*source_roots, *(p / "datasets" for p in external_dataset_roots)]

    def stored_path(path: Path) -> str:
        return path.relative_to(dataset_root).as_posix() if path.is_relative_to(dataset_root) else str(path)
    releases, needed = {}, set()
    for r in records:
        m = json.loads((dataset_root / r["target"]["metadata"]).read_text())
        releases[r["sample_id"]] = m
        needed.add(m["lineage"]["source_generation_metadata_sha256"])
    matched = {}
    if index_path.is_file():
        for sha, value in json.loads(index_path.read_text()).items():
            if sha in needed:
                matched[sha] = (dataset_root / value).resolve()
    known_paths = set(matched.values())
    for source_root in source_roots:
        for path in sorted(source_root.resolve().rglob("metadata.json")):
            if needed.issubset(matched):
                break
            if path not in known_paths:
                sha = digest(path)
                if sha in needed:
                    matched.setdefault(sha, path)
        if needed.issubset(matched):
            break
    write_json(index_path, {k: stored_path(v) for k, v in matched.items()})
    if not needed.issubset(matched):
        raise FileNotFoundError(f"generation metadata of {len(needed - set(matched))} base videos not found "
                                "under --source-roots and --external-dataset-roots")
    sources = []
    for r in records:
        m = releases[r["sample_id"]]
        path = matched[m["lineage"]["source_generation_metadata_sha256"]]
        source = {
            "sample_id": r["sample_id"], "base_scene_id": r["base_scene_id"],
            "source_metadata": stored_path(path),
            "source_asset_root": str(next(p for p in allowed_roots if path.is_relative_to(p))),
            "release_metadata": r["target"]["metadata"],
            "trajectory": r["target"]["trajectory"],
            "adapter_id": m["physics"]["backend"]["adapter_id"],
        }
        if source["adapter_id"] == "generic_rigid":
            source["simulation_record"] = simulation_record_for(
                dataset_root, path, r["sample_id"]
            ).relative_to(dataset_root).as_posix()
        sources.append(source)
    return sources


def run_depth_jobs(blender, root, jobs, output, workers=1):
    """Split the base scenes over single-threaded Blender processes."""
    if not jobs:
        return
    count = min(workers, len(jobs))
    processes, logs = [], []
    try:
        for index in range(count):
            job_file = output/f'jobs.worker-{index:03d}.json'
            write_json(job_file, jobs[index::count])
            command = [str(blender.resolve()), '--background', '--factory-startup', '--threads', '1',
                       '--python-exit-code', '1', '--python',
                       str(Path(__file__).with_name('export_visual_background.py')), '--',
                       '--dataset-root', str(root), '--jobs', str(job_file)]
            log = (output/f'depth.worker-{index:03d}.log').open('w')
            logs.append(log)
            processes.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT))
        codes = [process.wait() for process in processes]
        if any(codes):
            raise RuntimeError(f'depth worker exit codes: {codes}; see {output}')
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
        for log in logs:
            log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--point-trajectory-manifest', type=Path, required=True)
    p.add_argument('--source-roots', type=Path, nargs='+', required=True,
                   help='directories searched for generation metadata, relative to --dataset-root')
    p.add_argument('--external-dataset-roots', type=Path, nargs='*', default=[],
                   help='asset roots whose datasets/ directories hold more generation metadata, relative to --dataset-root')
    p.add_argument('--output-root', type=Path, required=True)
    p.add_argument('--blender', type=Path, required=True)
    p.add_argument('--workers', type=int, default=1, help='independent single-threaded Blender processes')
    a = p.parse_args()
    root, out = a.dataset_root.resolve(), a.output_root.resolve()
    bases = []
    for line in (root/a.manifest).open():
        if line.strip():
            record = json.loads(line)
            if record['sweep']['mode'] == 'base':
                bases.append(record)
    out.mkdir(parents=True, exist_ok=True)
    sources = bind_sources(root, bases, [root/s for s in a.source_roots], out/'source_index.json',
                           [(root/s).resolve() for s in a.external_dataset_roots])
    points = {r['sample_id']: r for r in json.loads((root/a.point_trajectory_manifest).read_text())['records']}
    jobs, entries = [], []
    for record, source in zip(bases, sources):
        group = record['base_scene_id']
        path = (out/'depth'/f'{group}.npz').resolve()
        if not path.exists():
            jobs.append({**source, 'point_trajectory': points[record['sample_id']]['path'], 'output': str(path)})
        entries.append({'base_scene_id': group, 'path': path.relative_to(out).as_posix()})
    run_depth_jobs(a.blender, root, jobs, out, a.workers)
    write_json(out/'manifest.json', {'records': entries})
    print(json.dumps({'base_scenes': len(entries), 'new_depths': len(jobs), 'manifest': str(out/'manifest.json')}))


if __name__ == '__main__':
    main()
