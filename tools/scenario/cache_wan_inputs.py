#!/usr/bin/env python3
"""Encode the videos with the Wan VAE and the prompts with T5, and rasterize the track maps.

Files that already exist are kept, so an interrupted run can be restarted.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gc
import hashlib
import json
import os
import sys
from threading import Event
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image
from safetensors.torch import save_file

from project_defaults import VIDEO_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH, WAN_CHECKPOINT, WAN_REPO
from rigid_motion import load_npz
from records import iter_jsonl
from track_maps import rasterize_track_maps
from training_cache import digest
from video_preprocess import cover_center_crop_frames
from visual_background import load_visual_background, materialize


@contextmanager
def background_thread(build):
    """Run ``build`` beside the VAE encoding and wait for it at the end."""
    cancel = Event()
    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="track-maps")
    future = pool.submit(build, cancel)
    try:
        yield future
        future.result()
    finally:
        cancel.set()
        pool.shutdown(wait=True, cancel_futures=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="adapted dataset manifest, relative to --dataset-root")
    parser.add_argument("--visual-background-manifest", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--wan-repo", type=Path, default=WAN_REPO)
    parser.add_argument("--checkpoint", type=Path, default=WAN_CHECKPOINT)
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    return parser.parse_args()


def evenly_spaced_frame_indices(source_frames: int, output_frames: int) -> list[int]:
    return np.rint(np.linspace(0, source_frames - 1, output_frames)).astype(np.int64).tolist()


def shard_records(records: list[dict], shard_count: int, shard_index: int) -> list[dict]:
    """Split by base scene so that all videos of a scene land in one shard."""
    scene_ids = list(dict.fromkeys(record["base_scene_id"] for record in records))
    selected = {scene for index, scene in enumerate(scene_ids) if index % shard_count == shard_index}
    return [record for record in records if record["base_scene_id"] in selected]


def load_video(path: Path, width: int, height: int, frame_count: int) -> torch.Tensor:
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=4)
    indices = np.asarray(evenly_spaced_frame_indices(len(reader), frame_count), dtype=np.int64)
    frames = reader.get_batch(indices).asnumpy()
    cropped = cover_center_crop_frames(frames, width, height)
    return torch.from_numpy(cropped).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0)


def load_first_frame(path: Path, width: int, height: int) -> torch.Tensor:
    with Image.open(path) as image:
        frame = np.asarray(image.convert("RGB"))[None]
    cropped = cover_center_crop_frames(frame, width, height)
    return torch.from_numpy(cropped).permute(3, 0, 1, 2).float().div_(127.5).sub_(1.0)


def atomic_safetensors(tensors: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    try:
        save_file(tensors, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    dataset_root = args.dataset_root.resolve()
    cache_root = args.cache_root.resolve()
    manifest_path = (dataset_root / args.manifest).resolve()
    records = list(iter_jsonl(manifest_path))
    selected = shard_records(records, args.shard_count, args.shard_index)
    order = {record["sample_id"]: index for index, record in enumerate(records)}
    point_manifest_path = manifest_path.parent / "point_trajectories" / "manifest.json"
    point_records = {
        item["sample_id"]: item
        for item in json.loads(point_manifest_path.read_text(encoding="utf-8"))["records"]
    }
    backgrounds = materialize(selected, args.visual_background_manifest, cache_root)
    checkpoint = args.checkpoint.resolve()
    latent_shape = (48, (VIDEO_FRAMES - 1) // 4 + 1, VIDEO_HEIGHT // 16, VIDEO_WIDTH // 16)

    device = torch.device("cuda")
    sys.path.insert(0, str(args.wan_repo.resolve()))
    latent_root = cache_root / "latents"
    text_root = cache_root / "text"
    track_root = cache_root / "point_tracks"

    def missing(path: Path) -> bool:
        return not path.is_file()

    def build_track_maps(cancel):
        targets = [r for r in selected if missing(track_root / f"{r['sample_id']}.safetensors")]
        for index, record in enumerate(targets, 1):
            if cancel.is_set():
                return
            sample_id = record["sample_id"]
            payload = load_npz(dataset_root / point_records[sample_id]["path"])
            track_map = rasterize_track_maps(
                payload, load_visual_background(cache_root / backgrounds[record["base_scene_id"]]["path"]),
                (latent_shape[3], latent_shape[2]), preprocess_size_px=(VIDEO_WIDTH, VIDEO_HEIGHT),
                frame_indices=evenly_spaced_frame_indices(int(payload["points_world_m"].shape[0]), VIDEO_FRAMES),
            )
            atomic_safetensors({"point_track_map": torch.from_numpy(track_map)},
                               track_root / f"{sample_id}.safetensors")
            print(f"track maps {index}/{len(targets)} {sample_id}", flush=True)

    latent_targets = [r for r in selected if missing(latent_root / f"{r['sample_id']}.safetensors")]
    with background_thread(build_track_maps) as track_future:
        if latent_targets:
            from wan.modules.vae2_2 import Wan2_2_VAE

            vae = Wan2_2_VAE(vae_pth=str(checkpoint / "Wan2.2_VAE.pth"), device=device)
            for index, record in enumerate(latent_targets, 1):
                if track_future.done():
                    track_future.result()
                video = load_video(dataset_root / record["target"]["video"],
                                   VIDEO_WIDTH, VIDEO_HEIGHT, VIDEO_FRAMES).to(device)
                # The shared first frame of the base scene replaces frame 0 before encoding.
                video[:, :1].copy_(load_first_frame(
                    dataset_root / record["conditioning"]["first_frame"], VIDEO_WIDTH, VIDEO_HEIGHT,
                ).to(device))
                with torch.inference_mode():
                    latent = vae.encode([video])[0].to(torch.bfloat16).cpu().contiguous()
                atomic_safetensors({"latent": latent}, latent_root / f"{record['sample_id']}.safetensors")
                del video, latent
                torch.cuda.empty_cache()
                print(f"latent {index}/{len(latent_targets)} {record['sample_id']}", flush=True)
            del vae
            gc.collect()
            torch.cuda.empty_cache()

    prompts = {}
    for record in selected:
        prompt = record["conditioning"]["text"]
        prompts[hashlib.sha256(prompt.encode("utf-8")).hexdigest()] = prompt
    missing_text = [(h, p) for h, p in prompts.items() if missing(text_root / f"{h}.safetensors")]
    if missing_text:
        from wan.modules.t5 import T5EncoderModel

        text_encoder = T5EncoderModel(
            text_len=512,
            dtype=torch.bfloat16,
            device=device,
            checkpoint_path=str(checkpoint / "models_t5_umt5-xxl-enc-bf16.pth"),
            tokenizer_path=str(checkpoint / "google" / "umt5-xxl"),
        )
        for index, (prompt_hash, prompt) in enumerate(missing_text, 1):
            with torch.inference_mode():
                context = text_encoder([prompt], device)[0].to(torch.bfloat16).cpu().contiguous()
            atomic_safetensors({"context": context}, text_root / f"{prompt_hash}.safetensors")
            print(f"text {index}/{len(missing_text)} {prompt_hash[:12]}", flush=True)
        del text_encoder
        gc.collect()

    cache_records = []
    for record in sorted(selected, key=lambda item: order[item["sample_id"]]):
        sample_id = record["sample_id"]
        prompt_hash = hashlib.sha256(record["conditioning"]["text"].encode("utf-8")).hexdigest()
        cache_records.append({
            "sample_id": sample_id,
            "base_scene_id": record["base_scene_id"],
            "split": record["split"],
            "record": record,
            "latent": {"path": f"latents/{sample_id}.safetensors"},
            "text_context": {"path": f"text/{prompt_hash}.safetensors"},
            "source_first_frame_sha256": digest(dataset_root / record["conditioning"]["first_frame"]),
            "visual_background": backgrounds[record["base_scene_id"]],
            "point_track": {
                "path": f"point_tracks/{sample_id}.safetensors",
                "source_point_trajectory": point_records[sample_id]["path"],
            },
        })

    name = "manifest.json" if args.shard_count == 1 else (
        f"manifest.shard-{args.shard_index:05d}-of-{args.shard_count:05d}.json"
    )
    cache_manifest = {
        "dataset_root": str(dataset_root),
        "source_manifest": manifest_path.relative_to(dataset_root).as_posix(),
        "artifact_root": str(cache_root),
        "records": cache_records,
    }
    cache_root.mkdir(parents=True, exist_ok=True)
    (cache_root / name).write_text(json.dumps(cache_manifest, indent=2), encoding="utf-8")
    print(json.dumps({
        "cache_manifest": str(cache_root / name),
        "records": len(cache_records),
        "new_latents": len(latent_targets),
        "new_texts": len(missing_text),
    }, indent=2))


if __name__ == "__main__":
    main()
