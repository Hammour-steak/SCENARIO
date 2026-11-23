#!/usr/bin/env python3
"""Generate the SCENARIO video of a SCENARIO-Bench case."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from adapter import load_adapter
from local_relation_attention import ENVIRONMENT_KEYS, prepare_relation_inputs, relation_config
from object_encoder import ObjectEncoder, object_parameters
from project_defaults import VIDEO_HEIGHT, VIDEO_WIDTH, WAN_CHECKPOINT, WAN_REPO
from rigid_motion import load_npz
from streams import set_conditions
from timeline import prepare_windows, render_plan, stabilize_static_regions
from video_preprocess import cover_center_crop_frames
from visual_background import load_visual_background


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=Path("weights/scenario"))
    parser.add_argument("--wan-repo", type=Path, default=WAN_REPO)
    parser.add_argument("--checkpoint", type=Path, default=WAN_CHECKPOINT,
                        help="Wan2.2-TI2V-5B checkpoint directory")
    parser.add_argument("--benchmark", type=Path, required=True, help="downloaded SCENARIO-Bench directory")
    parser.add_argument("--case-id", required=True, help="benchmark case, for example 001_1obj_base")
    parser.add_argument("--output", type=Path, help="default: outputs/inference/<case-id>.mp4")
    parser.add_argument("--save-rgb", action="store_true",
                        help="also save the frames losslessly to <output>.npz")
    parser.add_argument("--sampling-steps", type=int, default=30)
    parser.add_argument("--guide-scale", type=float, default=3.0)
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20261008)
    return parser.parse_args()


def benchmark_case(benchmark: Path, case_id: str) -> dict:
    """First frame, prompt, physical parameters, trajectories and environment of one case."""
    case = json.loads((benchmark / "conditions" / case_id / "sample.json").read_text(encoding="utf-8"))
    paths = {key: benchmark / value for key, value in case["paths"].items()}
    physics = case["conditioning"]["physics"]
    environment = load_npz(paths["environment"])
    return {
        "first_frame": paths["first_frame"],
        "text": case["conditioning"]["text"],
        "record": {"conditioning": {"physics": {"objects": physics["objects"], "world": physics["world"]}}},
        "points": load_npz(paths["points"]),
        "motion": load_npz(paths["trajectory"]),
        "background": load_visual_background(paths["background"]),
        "environment": {key: torch.from_numpy(environment[key]) for key in ENVIRONMENT_KEYS},
    }


def generated_rgb(video: torch.Tensor) -> np.ndarray:
    return ((video.detach().float().cpu().permute(1, 2, 3, 0).clamp(-1, 1)+1)*127.5).round().to(torch.uint8).numpy()


def save_rgb_video(output: Path, frames: np.ndarray) -> None:
    import imageio_ffmpeg
    height, width = frames.shape[1:3]
    subprocess.run([
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-r", "24", "-i", "-", "-an", "-c:v", "libx264", "-threads", "2",
        "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ], input=frames.tobytes(), check=True)


def main() -> None:
    args = parse_args()
    adapter_root = args.adapter.resolve()
    metadata = json.loads((adapter_root / "adapter.json").read_text(encoding="utf-8"))
    relation_settings = relation_config(**metadata["interaction_stream"])
    case = benchmark_case(args.benchmark.resolve(), args.case_id)
    timeline, windows = prepare_windows(case["points"], case["motion"], case["background"])
    for window in windows:
        window["relation_inputs"] = prepare_relation_inputs(
            window["point_trajectory"], case["environment"], case["background"], relation_settings,
            kinematics=window["kinematics"], tail_padding=window["tail_padding"],
        )
    output = (args.output or Path("outputs/inference") / f"{args.case_id}.mp4").resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(args.wan_repo.resolve()))
    import wan
    from wan.configs import WAN_CONFIGS

    pipeline = wan.WanTI2V(
        config=WAN_CONFIGS["ti2v-5B"],
        checkpoint_dir=str(args.checkpoint.resolve()),
        device_id=0,
        t5_cpu=False,
        init_on_cpu=True,
        convert_model_dtype=True,
    )
    device = pipeline.device
    physics = object_parameters([case["record"]], device)
    object_encoder = ObjectEncoder()
    load_adapter(adapter_root, pipeline.model, object_encoder)
    object_encoder.to(device).eval()

    with Image.open(case["first_frame"]) as source_first_frame:
        first_frame = cover_center_crop_frames(
            np.asarray(source_first_frame.convert("RGB"))[None], VIDEO_WIDTH, VIDEO_HEIGHT
        )[0]

    def generate_window(index, window, anchor):
        relation_inputs = [windows[index]["relation_inputs"]]
        with torch.inference_mode():
            object_features = [value.detach() for value in object_encoder(
                physics["parameters"], physics["gravity"], relation_inputs)]
        set_conditions(
            pipeline.model,
            [torch.from_numpy(windows[index]["track_map"])],
            relation_inputs=relation_inputs,
            object_features=object_features,
        )
        with torch.inference_mode():
            video = pipeline.generate(
                case["text"], img=Image.fromarray(anchor), max_area=VIDEO_WIDTH * VIDEO_HEIGHT,
                frame_num=window["model_frame_count"], shift=args.flow_shift,
                sampling_steps=args.sampling_steps, guide_scale=args.guide_scale,
                seed=args.seed, offload_model=True,
            )
            rgb = generated_rgb(video)
        del video
        torch.cuda.empty_cache()
        return rgb

    rgb, window_reports = render_plan(
        timeline, first_frame, generate_window,
        on_window=lambda report: print(json.dumps({"case_id": args.case_id, **report}), flush=True),
    )
    rgb = stabilize_static_regions(rgb)
    save_rgb_video(output, rgb)
    if args.save_rgb:
        np.savez_compressed(output.with_suffix(".npz"), rgb=rgb)
    report = {
        "case_id": args.case_id,
        "sampling_steps": args.sampling_steps,
        "guidance_scale": args.guide_scale,
        "flow_shift": args.flow_shift,
        "seed": args.seed,
        "timeline": timeline,
        "windows": window_reports,
        "video": str(output),
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
