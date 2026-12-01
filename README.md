<div align="center">

# SCENARIO

**Physically Controllable Video Generation with Physical Scene Guidance**

[![arXiv](https://img.shields.io/badge/arXiv-2611.39719-B31B1B)](https://arxiv.org/abs/2611.39719)
[![Project Page](https://img.shields.io/badge/Project-Page-0E9F8E)](https://scenario-video.github.io/)
[![Pipeline](https://img.shields.io/badge/Pipeline-SCENARIO--Data-2874A6)](https://github.com/Hammour-steak/SCENARIO-Data)
[![Benchmark](https://img.shields.io/badge/Benchmark-180%20videos-138D75)](https://github.com/Hammour-steak/SCENARIO-Data/tree/main/benchmark)
[![Weights](https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E)](https://huggingface.co/Hammour/SCENARIO)
[![Data](https://img.shields.io/badge/Hugging%20Face-Data-FFD21E)](https://huggingface.co/datasets/Hammour/SCENARIO-Data)

</div>

<p align="center">
  <img src="docs/figures/teaser.jpg" width="100%" alt="SCENARIO follows restitution, friction and mass from a fixed first frame">
</p>

<p align="center"><em>From a fixed first frame, the generated motion follows every value of restitution,
friction or mass from top to bottom. First frames are real in the left columns and rendered in the right columns.</em></p>

Physically controllable video generation needs precise control over how objects
move and interact. Motion and geometry conditions only constrain where objects
go, and physical parameters alone cannot decide an interaction, which also
depends on how an object relates to its surroundings. SCENARIO generates videos
of rigid-body interactions from a first frame, a text prompt and a structured
physical scene of 3D geometry, physical parameters and simulated object motion.

- **Physical scene guidance.** Simulated surface trajectories serve as
  spatiotemporal anchors. Local relation attention extracts the scene relations
  around them and encodes them jointly with the physical parameters.
- **Data at scale.** A pipeline that aligns visual assets with collision
  geometry renders 101,452 videos of rigid-body interactions in one-factor
  sweeps ([SCENARIO-Data](https://github.com/Hammour-steak/SCENARIO-Data)).
- **SCENARIO-Bench.** The One-Factor Physics Sweep protocol compares how
  generated and ground-truth videos respond when one physical parameter changes.

## Method

<p align="center">
  <img src="docs/figures/framework.png" width="100%" alt="Overview of SCENARIO">
</p>

SCENARIO adds two conditioning streams to Wan2.2 TI2V-5B.

- **Trajectory stream.** Surface points on every object move with the simulated
  motion, and their image tracks together with the visible background form the
  track maps.
- **Interaction stream.** Every surface point attends to nearby environment
  points and to points of other objects, and local relation attention encodes
  these scene relations with the physical parameters.

Both streams enter every block of the frozen backbone through zero-initialized
heads, and LoRA adapts the cross-attention layers.

## Results

**SCENARIO-Bench.** Full-frame and object-region metrics against the ground
truth, and the sweep score *S* of the One-Factor Physics Sweep protocol.

| Method | Control | PSNR ↑ | SSIM ↑ | LPIPS ↓ | FVD ↓ | Object PSNR ↑ | Object LPIPS ↓ | *S* ↑ |
| --- | --- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Wan2.2 TI2V-5B | None | 20.39 | 0.793 | 0.236 | 1064.0 | 14.38 | 0.546 | 0.019 |
| PhyCo | Property maps | 26.88 | 0.904 | 0.143 | 853.9 | 15.61 | 0.525 | 0.035 |
| PhysGen | Parameters | 27.68 | 0.913 | 0.091 | 443.6 | 15.76 | 0.489 | 0.099 |
| FlashMotion | Boxes | 26.39 | 0.817 | 0.113 | 540.5 | 16.89 | 0.400 | 0.324 |
| Wan-Move | Trajectories | 24.49 | 0.895 | 0.129 | 724.2 | 15.42 | 0.372 | 0.484 |
| DaS | Trajectories | 28.39 | 0.945 | 0.068 | 288.8 | 15.88 | 0.461 | 0.046 |
| VACE | Trajectories | 25.52 | 0.925 | 0.130 | 403.2 | 17.48 | 0.340 | 0.567 |
| VACE | Depth maps | 24.16 | 0.919 | 0.092 | 297.5 | 17.55 | 0.288 | 0.678 |
| **SCENARIO** | Physical scene | **34.58** | **0.950** | **0.035** | **76.1** | **21.32** | **0.189** | **0.851** |

<p align="center">
  <img src="docs/figures/qualitative_bench.jpg" width="100%" alt="Qualitative comparison on SCENARIO-Bench">
</p>

<p align="center"><em>The thrown beach ball knocks the basketball off the counter only with high restitution,
the pushed bottle tips over only with high friction, and only the heavy soccer ball pushes the basketball away.</em></p>

**Other benchmarks.** On 100 rigid-body cases each from PhyCo-Sim and Physion++:

| Benchmark | Method | PSNR ↑ | LPIPS ↓ | FVD ↓ | Object PSNR ↑ | Object LPIPS ↓ |
| --- | --- | :-: | :-: | :-: | :-: | :-: |
| PhyCo-Sim | Best baseline | 28.56 | 0.095 | 210.9 | 22.16 | 0.193 |
| PhyCo-Sim | **SCENARIO** | **33.52** | **0.064** | **122.5** | **25.39** | **0.126** |
| Physion++ | Best baseline | 27.66 | 0.114 | 403.9 | 17.50 | 0.374 |
| Physion++ | **SCENARIO** | **29.10** | **0.066** | **278.6** | **19.95** | **0.309** |

Each "Best baseline" entry is the best value among Wan2.2, PhyCo, VACE and DaS.

**Real images.** The same model, trained only on rendered data, also controls
the motion in real images.

<p align="center">
  <img src="docs/figures/real_comparison.jpg" width="100%" alt="Qualitative comparison on real images">
</p>

<p align="center"><em>A gray ball rolls into a kettlebell, a flower cutout is pushed along a dresser, and an orange
rolls into a standing book, with low and high restitution, friction and mass respectively.</em></p>

## Setup

```bash
conda create --override-channels --channel conda-forge \
  --prefix .venv python=3.10 pip -y
conda activate "$PWD/.venv"
pip install --extra-index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1+cu121 torchvision==0.20.1+cu121
CUDA_HOME=/path/to/cuda-toolkit pip install --no-build-isolation -r requirements.txt

export SCENARIO_WAN_REPO=/path/to/Wan2.2
export SCENARIO_WAN_CHECKPOINT=/path/to/Wan2.2-TI2V-5B
```

`SCENARIO_WAN_REPO` is a checkout of [Wan2.2](https://github.com/Wan-Video/Wan2.2)
at commit `42bf4cf`. Run all commands from the repository root.

## Inference

Download the SCENARIO weights and SCENARIO-Bench, then generate a benchmark case.

```bash
huggingface-cli download Hammour/SCENARIO --local-dir weights/scenario
huggingface-cli download Hammour/SCENARIO-Data --repo-type dataset \
  --revision f62cba06772ed0c04ea1ffe63a2ad2f11e6e78ee \
  --include "benchmark/**" --local-dir data
python tools/scenario/infer.py \
  --benchmark data/benchmark --case-id 001_1obj_base
```

The script reads the first frame, prompt, physical scene and simulated object
motion of the case, samples 30 steps with CFG 3 and flow shift 5, stabilizes
the static regions across frames, and writes
`outputs/inference/001_1obj_base.mp4`. The case IDs are listed in
`data/benchmark/selection.json`.

## Training

Generate the training data with the
[SCENARIO-Data pipeline](https://github.com/Hammour-steak/SCENARIO-Data) and
prepare it with the [data guide](docs/DATA.md). Then train on four GPUs.

```bash
torchrun --standalone --nproc_per_node=4 tools/scenario/train.py
```

The defaults of `train.py` are the settings of the paper. Each step uses eight
videos, and training stops after 9,216 steps. The model is saved in `outputs/training/scenario/latest`, which `--adapter` passes to
inference, and adding `--resume outputs/training/scenario/latest` continues an
interrupted run.

## Evaluation

`tools/benchmark/run_benchmark.py` runs SCENARIO, Wan2.2, DaS and VACE on
SCENARIO-Bench and scores the videos, and `tools/evaluation/track_objects.py`
tracks the objects for the sweep score. The [evaluation guide](docs/EVALUATION.md)
gives the commands.

## Layout

```text
configs/                 Baseline runtime settings
docs/                    Data and evaluation guides
tools/
  scenario/              Model, data preparation, training and inference
  benchmark/             Benchmark runner, baselines and metrics
  evaluation/            Object tracking for the sweep score
tests/                   Tests, run with python -m pytest -q
```

## Citation

```bibtex
@article{yue2026scenario,
  title   = {SCENARIO: Physically Controllable Video Generation with Physical Scene Guidance},
  author  = {Yue, Conghan and Chen, Yuanjie and Fan, Songlin and Han, Yue and
             Zhang, WeiYao and Luo, Chenchi and Chen, Zhineng},
  journal = {arXiv preprint arXiv:2611.39719},
  year    = {2026}
}
```
