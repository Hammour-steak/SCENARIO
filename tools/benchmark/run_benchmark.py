#!/usr/bin/env python3
"""Run SCENARIO and the baselines on SCENARIO-Bench and score the videos."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import queue
import runpy
import subprocess
import sys

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'tools/scenario'))
from protocol import EVAL_SIZE, METHODS, SAMPLING, SEED, runtime_method
from release import load_release, read_json
from video_preprocess import cover_center_crop_frames
from video_metrics import decode_video, lpips_frames, ssim_rgb

INFER = PROJECT / 'tools/scenario/infer.py'
METRICS = ('psnr_db', 'ssim', 'lpips_alex')
REGIONS = ('object', 'contact')


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def load_run(run):
    value = read_json(Path(run) / 'run.json')
    controls = bool(set(value['methods']) - {'scenario', 'wan'})
    return {**value, 'entries': load_release(value['benchmark'], controls=controls)['entries']}


def outputs(run, case_id, method):
    folder = Path(run) / 'results' / case_id / method
    report = folder / ('generated.json' if method == 'scenario' else 'result.json')
    return folder / 'generated.mp4', report, folder / 'generated.npz'


def is_complete(run, case_id, method):
    return outputs(run, case_id, method)[1].exists()


def initialize(args):
    methods = args.methods.split(',')
    if not set(methods) <= set(METHODS):
        raise ValueError(f'methods must be a subset of {",".join(METHODS)}')
    settings = {}
    if 'scenario' in methods:
        if not args.adapter or not args.wan_repo or not args.wan_checkpoint:
            raise ValueError('SCENARIO needs --adapter, --wan-repo and --wan-checkpoint')
        settings.update(adapter=str(args.adapter.resolve()), wan_repo=str(args.wan_repo.resolve()),
                        wan_checkpoint=str(args.wan_checkpoint.resolve()))
    baselines = set(methods) - {'scenario'}
    if baselines:
        from run_baseline import runtime_paths
        if not args.runtime_config:
            raise ValueError('baselines need --runtime-config')
        path = args.runtime_config.resolve()
        settings.update(runtime_config=str(path), python={
            m: str(runtime_paths(path, runtime_method(m))['python']) for m in sorted(baselines)})
    run = args.run.resolve()
    run.mkdir(parents=True, exist_ok=True)
    write_json(run / 'run.json', dict(benchmark=str(args.benchmark.resolve()), methods=methods,
                                      project_python=str(Path(sys.executable).absolute()), **settings))
    print(f'initialized {run} for {", ".join(methods)}')


def run_task(args):
    """Generate one video; called in a subprocess with one visible GPU."""
    selection = load_run(args.run)
    entry = next(e for e in selection['entries'] if e['case_id'] == args.case_id)
    video, _, _ = outputs(args.run, args.case_id, args.method)
    if args.method == 'scenario':
        script = INFER
        sampling = SAMPLING['scenario']
        argv = ['--wan-repo', selection['wan_repo'], '--checkpoint', selection['wan_checkpoint'],
                '--adapter', selection['adapter'], '--benchmark', selection['benchmark'],
                '--case-id', entry['case_id'], '--save-rgb', '--seed', str(SEED),
                '--sampling-steps', str(sampling['steps']), '--guide-scale', str(sampling['guidance']),
                '--flow-shift', str(sampling['shift']), '--output', str(video)]
    else:
        from prepare_baselines import prepare_case
        path = prepare_case(selection['benchmark'], args.case_id, args.method,
                            Path(args.run) / 'inputs' / args.case_id / args.method)
        script = PROJECT / 'tools/benchmark/run_baseline.py'
        argv = ['--input', str(path), '--runtime-config', selection['runtime_config'],
                '--output', str(video.parent)]
    video.parent.mkdir(parents=True, exist_ok=True)
    for path in outputs(args.run, args.case_id, args.method):
        path.unlink(missing_ok=True)
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name='__main__')


def launch(args):
    """Run every unfinished case, one process at a time on each listed GPU."""
    selection = load_run(args.run)
    tasks = queue.Queue()
    for method in selection['methods']:
        for entry in selection['entries']:
            if not is_complete(args.run, entry['case_id'], method):
                tasks.put((entry['case_id'], method))
    print(f'{tasks.qsize()} videos to generate', flush=True)
    logs = Path(args.run) / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    failures = []

    def worker(gpu):
        while True:
            try:
                case_id, method = tasks.get_nowait()
            except queue.Empty:
                return
            python = selection['project_python'] if method == 'scenario' else selection['python'][method]
            command = [python, '-u', str(Path(__file__).resolve()), 'task', '--run', str(args.run),
                       '--case-id', case_id, '--method', method]
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, TOKENIZERS_PARALLELISM='false')
            with (logs / f'{case_id}_{method}.log').open('w', encoding='utf-8') as log:
                code = subprocess.call(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
            print(f'GPU {gpu}: {case_id} {method} {"done" if code == 0 else "failed"}', flush=True)
            if code:
                failures.append((case_id, method))

    gpus = args.gpus.split(',')
    with ThreadPoolExecutor(len(gpus)) as pool:
        list(pool.map(worker, gpus))
    if failures:
        raise SystemExit(f'{len(failures)} videos failed; see {logs}')


def common_frames(rgb, method):
    """Map a video to the common 720 x 415 view at 12 fps (49 frames from 0 to 4 s)."""
    value = np.asarray(rgb)
    if method == 'das':
        return value[:, 32:447].copy()
    # VACE outputs 49 frames at 12 fps; SCENARIO, Wan and the ground truth have 97 frames at 24 fps.
    selected = value if method in ('vace_trajectory', 'vace_depth') else value[::2]
    return np.stack([cv2.resize(f, EVAL_SIZE, interpolation=cv2.INTER_AREA) for f in selected])


def ground_truth(root, entry):
    native = cover_center_crop_frames(decode_video(Path(root) / entry['paths']['target']), 832, 480)
    return common_frames(native, 'target')


def frame_scores(pred, truth, perceptual):
    """Full-frame scores of the 48 frames after the shared first frame."""
    mse = np.mean((pred[1:].astype(np.float64)-truth[1:].astype(np.float64))**2)
    return dict(psnr_db=float(10*math.log10(255**2/max(float(mse), 1e-12))),
                ssim=float(np.mean([ssim_rgb(x, y) for x, y in zip(pred[1:], truth[1:])])),
                lpips_alex=float(np.mean(perceptual(pred[1:], truth[1:]))))


def region_scores(pred, truth, plan, perceptual):
    """Scores inside the object boxes; frames are averaged per object, then objects per video."""
    boxes = np.asarray(plan['boxes_xyxy'])
    result = {}
    for region in REGIONS:
        active = np.asarray(plan['regions'][region], dtype=bool)
        objects = []
        for obj in range(len(plan['object_ids'])):
            errors, similarities, a, b = [], [], [], []
            for frame in np.flatnonzero(active[:, obj]):
                x0, y0, x1, y1 = boxes[frame, obj].astype(int)
                p = pred[frame, y0:y1, x0:x1]
                t = truth[frame, y0:y1, x0:x1]
                errors.append(float(np.mean(((p.astype(np.float64)-t.astype(np.float64))/255)**2)))
                p = cv2.resize(p, (256, 256), interpolation=cv2.INTER_AREA)
                t = cv2.resize(t, (256, 256), interpolation=cv2.INTER_AREA)
                similarities.append(ssim_rgb(p, t))
                a.append(p)
                b.append(t)
            if errors:
                objects.append(dict(psnr_db=float(-10*np.log10(max(float(np.mean(errors)), 1e-12))),
                                    ssim=float(np.mean(similarities)),
                                    lpips_alex=float(np.mean(perceptual(np.stack(a), np.stack(b))))))
        result[region] = {k: float(np.mean([o[k] for o in objects])) for k in METRICS} if objects else None
    return result


def summarize(rows, methods):
    summary = {}
    for method in methods:
        selected = [r for r in rows if r['method'] == method]
        summary[method] = dict(cases=len(selected), full_frame={
            k: float(np.mean([r['full_frame'][k] for r in selected])) for k in METRICS})
        for region in REGIONS:
            scored = [r[region] for r in selected if r[region] is not None]
            summary[method][region] = dict(cases=len(scored), **{
                k: float(np.mean([v[k] for v in scored])) for k in METRICS})
    return summary


def score(args):
    import torch
    import lpips
    torch.set_num_threads(args.threads)
    selection = load_run(args.run)
    methods = selection['methods']
    missing = [(e['case_id'], m) for e in selection['entries'] for m in methods
               if not is_complete(args.run, e['case_id'], m)]
    if missing:
        raise ValueError(f'{len(missing)} videos are missing, for example {missing[0]}')
    model = lpips.LPIPS(net='alex', version='0.1').eval()
    perceptual = lambda a, b: lpips_frames(model, a, b)
    rows = []
    for entry in selection['entries']:
        truth = ground_truth(selection['benchmark'], entry)
        plan = read_json(Path(selection['benchmark']) / entry['paths']['roi_plan'])
        for method in methods:
            with np.load(outputs(args.run, entry['case_id'], method)[2], allow_pickle=False) as z:
                pred = common_frames(z['rgb'], method)
            rows.append(dict(case_id=entry['case_id'], method=method,
                             full_frame=frame_scores(pred, truth, perceptual),
                             **region_scores(pred, truth, plan, perceptual)))
        print(entry['case_id'], flush=True)
    summary = summarize(rows, methods)
    write_json(Path(args.run) / 'metrics.json', dict(summary=summary, cases=rows))
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('init', 'launch', 'task', 'score', 'fvd'))
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--benchmark', type=Path, help='downloaded benchmark directory (init)')
    parser.add_argument('--methods', default=','.join(METHODS))
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--wan-repo', type=Path, default=os.environ.get('SCENARIO_WAN_REPO'))
    parser.add_argument('--wan-checkpoint', type=Path, default=os.environ.get('SCENARIO_WAN_CHECKPOINT'))
    parser.add_argument('--runtime-config', type=Path)
    parser.add_argument('--gpus', default='0', help='comma-separated GPU indices (launch)')
    parser.add_argument('--case-id')
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--i3d', type=Path, default=PROJECT / 'checkpoints/i3d_torchscript.pt')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    args.run = args.run.resolve()
    if args.stage == 'init' and not args.benchmark:
        parser.error('init needs --benchmark')
    if args.stage == 'task' and (not args.case_id or not args.method):
        parser.error('task needs --case-id and --method')
    if args.stage == 'fvd':
        from fvd import run_fvd
        run_fvd(args, load_run(args.run), outputs, common_frames, ground_truth, write_json)
        return
    {'init': initialize, 'launch': launch, 'task': run_task, 'score': score}[args.stage](args)


if __name__ == '__main__':
    main()
