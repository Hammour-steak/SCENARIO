# Evaluation

SCENARIO-Bench has 180 videos in 60 sweep groups. Each group has a base video
and two videos that change one physical parameter of one object.
[SCENARIO-Data/benchmark](https://github.com/Hammour-steak/SCENARIO-Data/tree/main/benchmark)
defines the benchmark. This guide runs SCENARIO, Wan2.2, DaS and VACE on it.

## Download

```bash
huggingface-cli download Hammour/SCENARIO-Data --repo-type dataset \
  --revision f62cba06772ed0c04ea1ffe63a2ad2f11e6e78ee --include "benchmark/**" --local-dir /path/to/scenario-data
export BENCHMARK=/path/to/scenario-data/benchmark
```

## Baselines

Each baseline runs from its own upstream code and Python environment.

| Method | Code | Commit | Weights |
| --- | --- | --- | --- |
| Wan2.2 | [Wan-Video/Wan2.2](https://github.com/Wan-Video/Wan2.2) | `42bf4cf` | Wan2.2-TI2V-5B |
| DaS | [IGL-HKUST/DiffusionAsShader](https://github.com/IGL-HKUST/DiffusionAsShader) | `81890a7` | `fetch_checkpoint.py --method das` |
| VACE | [aigc-apps/VideoX-Fun](https://github.com/aigc-apps/VideoX-Fun) | `968f0e2` | `fetch_checkpoint.py --method vace` |

```bash
python tools/benchmark/fetch_checkpoint.py --method das --output /path/to/das
python tools/benchmark/fetch_checkpoint.py --method vace --output /path/to/vace
```

Copy `configs/benchmark/runtimes.example.json`, fill in the code, weights and
Python of each baseline, and pass the copy as `--runtime-config`.

## Generate

```bash
export RUN=outputs/benchmark
python tools/benchmark/run_benchmark.py init --benchmark "$BENCHMARK" --run "$RUN" \
  --methods scenario,wan,das,vace_trajectory,vace_depth \
  --adapter weights/scenario --runtime-config /path/to/runtimes.json
python tools/benchmark/run_benchmark.py launch --run "$RUN" --gpus 0,1,2,3
```

`launch` generates one video at a time on each listed GPU and skips finished
videos, so running it again continues an interrupted run.

## Score

```bash
CUDA_VISIBLE_DEVICES='' python tools/benchmark/run_benchmark.py score --run "$RUN"
python tools/benchmark/run_benchmark.py fvd --run "$RUN"
```

Every video is aligned to a common 720 × 415 view at 12 fps, and the 48 frames
after the shared first frame are scored. `score` writes PSNR, SSIM and LPIPS over
the full frame and in the object and contact regions to `$RUN/metrics.json`.
`fvd` computes FVD with the I3D detector of StyleGAN-V, which it downloads to
`checkpoints/`, and writes `$RUN/fvd.json`.

## Sweep score

The sweep score measures whether a video changes with the swept parameter as
the ground truth does. `track_objects.py` follows every object with
[SAM 2.1](https://github.com/facebookresearch/sam2) (hiera small) from shared
first-frame masks, and the scorer in a SCENARIO-Data checkout compares the
tracked centers with the ground truth.

```bash
python tools/evaluation/track_objects.py --run "$RUN" --checkpoint /path/to/sam2.1_hiera_small.pt
python benchmark/score_sweep.py --benchmark "$BENCHMARK" \
  --observations "$RUN/observations" --methods scenario das --out "$RUN/sweep"
```

The second command runs from SCENARIO-Data, and the
[sweep score](https://github.com/Hammour-steak/SCENARIO-Data/blob/main/benchmark/SWEEP_SCORE.md)
page gives the formula.
