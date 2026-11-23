#!/usr/bin/env python3
"""Train SCENARIO on Wan2.2 TI2V-5B. Launch with torchrun, one process per GPU.

The Wan2.2 weights stay frozen. The object encoder, both streams with their
block heads and the cross-attention LoRA are trained with the flow matching
loss of Eq. 5. The defaults are the settings of the paper.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel

from adapter import SCHEMA, load_adapter, save_adapter
from block_heads import enable_block_checkpointing
from environment_cache import EnvironmentStore
from local_relation_attention import load_point_trajectory, prepare_relation_inputs, relation_config
from object_encoder import ObjectEncoder, object_parameters
from project_defaults import (
    ENVIRONMENT_CACHE, TRAINING_COLLECTION, TRAINING_OUTPUT, VIDEO_HEIGHT, VIDEO_WIDTH, WAN_CHECKPOINT, WAN_REPO,
)
from records import dynamic_objects
from rigid_motion import RigidTrack, load_npz, sample_kinematics
from streams import attach_streams, set_conditions
from training_cache import load_training_cache
from visual_background import load_visual_background
from wan_training import (
    balanced_motion_loss_mask,
    inject_cross_attention_lora,
    lora_parameters,
    make_ti2v_flow_batch,
    masked_flow_loss,
    motion_mask_from_track_map,
    shifted_uniform_sigmas,
    source_target_motion_envelope,
)


SIZE_PX = (VIDEO_WIDTH, VIDEO_HEIGHT)
VALIDATION_SIGMAS = (0.2, 0.5, 0.8)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-manifest", type=Path, default=TRAINING_COLLECTION)
    parser.add_argument("--environment-cache", type=Path, default=ENVIRONMENT_CACHE)
    parser.add_argument("--wan-repo", type=Path, default=WAN_REPO)
    parser.add_argument("--checkpoint", type=Path, default=WAN_CHECKPOINT)
    parser.add_argument("--output", type=Path, default=TRAINING_OUTPUT)
    parser.add_argument("--resume", type=Path, help="checkpoint directory, e.g. <output>/latest")
    parser.add_argument("--steps", type=int, default=9216, help="optimizer steps to run")
    parser.add_argument("--lr-schedule-steps", type=int, default=11450,
                        help="length of the warmup and cosine schedule")
    parser.add_argument("--warmup-steps", type=int, default=229)
    parser.add_argument("--minimum-learning-rate-ratio", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-4,
                        help="object encoder, streams and block heads")
    parser.add_argument("--lora-learning-rate", type=float, default=5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="weight decay of the object encoder matrices")
    parser.add_argument("--flow-shift", type=float, default=5.0)
    parser.add_argument("--flow-loss-weight", type=float, default=2.0)
    parser.add_argument("--motion-foreground-share", type=float, default=0.5)
    parser.add_argument("--trajectory-rank", type=int, default=32)
    parser.add_argument("--lora-rank", type=int, default=32)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--environment-radius-m", type=float, default=0.15)
    parser.add_argument("--environment-drop-probability", type=float, default=0.5)
    parser.add_argument("--environment-max-drop-fraction", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--validation-every", type=int, default=1024)
    parser.add_argument("--validation-batches", type=int, default=25,
                        help="validation microbatches per rank")
    parser.add_argument("--save-every", type=int, default=512)
    parser.add_argument("--seed", type=int, default=20261019)
    return parser.parse_args(argv)


def environment_config(args):
    return relation_config(
        radius_m=args.environment_radius_m,
        drop_probability=args.environment_drop_probability,
        max_drop_fraction=args.environment_max_drop_fraction,
    )


def _cyclic_permuted_item(items: list, index: int, seed: int):
    cycle, offset = divmod(index, len(items))
    generator = torch.Generator().manual_seed(seed + cycle)
    permutation = torch.randperm(len(items), generator=generator).tolist()
    return items[permutation[offset]]


def partition_training_curriculum(records):
    """Base videos and one-factor sweeps, by the sweep mode of each record."""
    base = [item for item in records if item["record"]["sweep"]["mode"] == "base"]
    sweep = [item for item in records if item["record"]["sweep"]["mode"] == "one_factor"]
    return base, sweep


def make_training_batch(records: list[dict], step: int, rank: int, world_size: int, seed: int, *,
                        curriculum=None) -> list[dict]:
    """The two-video microbatch of one rank, shuffled without replacement per pass.

    With a curriculum, every pass visits the base videos before the sweeps.
    """
    start = (step * world_size + rank) * 2
    if curriculum is None:
        return [
            _cyclic_permuted_item(records, start + offset, seed + 100_000)
            for offset in range(2)
        ]
    base, sweep = curriculum
    batch = []
    for index in range(start, start + 2):
        epoch, offset = divmod(index, len(records))
        if offset < len(base):
            batch.append(_cyclic_permuted_item(base, epoch * len(base) + offset, seed + 100_000))
        else:
            batch.append(_cyclic_permuted_item(sweep, epoch * len(sweep) + offset - len(base), seed + 200_000))
    return batch


def setup_distributed() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    if world_size > 1:
        dist.init_process_group(backend="nccl", device_id=device)
    return rank, local_rank, world_size, device


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def unwrap(module):
    return module.module if isinstance(module, DistributedDataParallel) else module


def optimizer_groups(object_encoder: torch.nn.Module, model: torch.nn.Module, args) -> list[dict]:
    def group(name, params, lr, weight_decay=0.0):
        return {"name": name, "params": [p for p in params if p.requires_grad],
                "lr": lr, "initial_lr": lr, "weight_decay": weight_decay}

    matrices = [p for p in object_encoder.parameters() if p.ndim >= 2]
    vectors = [p for p in object_encoder.parameters() if p.ndim < 2]
    streams = model.scenario_streams
    return [
        group("object_encoder_matrices", matrices, args.learning_rate, args.weight_decay),
        group("object_encoder_vectors", vectors, args.learning_rate),
        group("wan_lora", lora_parameters(model), args.lora_learning_rate),
        group("stream_encoders", streams.encoder_parameters(), args.learning_rate),
        group("trajectory_heads", streams.trajectory_stream.heads.parameters(), args.learning_rate),
        group("interaction_heads", streams.interaction_stream.heads.parameters(), args.learning_rate),
    ]


def learning_rate_factor(step: int, warmup_steps: int, minimum_ratio: float, *, schedule_steps: int) -> float:
    """Linear warmup, then cosine decay to ``minimum_ratio`` at ``schedule_steps``."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = schedule_steps - warmup_steps
    decay_intervals = max(1, decay_steps - 1)
    progress = min(1.0, (step - warmup_steps) / decay_intervals)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return minimum_ratio + (1.0 - minimum_ratio) * cosine


def apply_learning_rate(optimizer, factor: float) -> dict[str, float]:
    values = {}
    for group in optimizer.param_groups:
        group["lr"] = float(group["initial_lr"]) * factor
        values[str(group["name"])] = float(group["lr"])
    return values


def load_microbatch(
    batch: list[dict],
    device: torch.device,
    *,
    size_px: tuple[int, int],
    environment_store,
    relation_settings: dict,
    augmentation_epochs=None,
    augmentation_seed=0,
) -> dict:
    """Read the cached inputs of a microbatch and prepare its relation inputs on the CPU."""
    records = [item["record"] for item in batch]

    def cached(item, key, name):
        return load_file(str(Path(item["artifact_root"]) / item[key]["path"]), device="cpu")[name].to(device)

    track_maps = [cached(item, "point_track", "point_track_map") for item in batch]
    loaded = {
        "track_maps": track_maps,
        "motion_masks": [motion_mask_from_track_map(track_map) for track_map in track_maps],
        "latents": [cached(item, "latent", "latent") for item in batch],
        "text": [cached(item, "text_context", "context") for item in batch],
        **object_parameters(records, device),
    }
    relation_inputs = []
    for index, item in enumerate(batch):
        dataset = Path(item["dataset_root"])
        payload = load_point_trajectory(dataset, item["point_track"])
        motion = load_npz(dataset / records[index]["target"]["trajectory"])
        relation_inputs.append(
            prepare_relation_inputs(
                payload,
                environment_store.load(item),
                load_visual_background(Path(item["artifact_root"]) / item["visual_background"]["path"]),
                relation_settings,
                kinematics=sample_kinematics(RigidTrack(payload, motion), payload),
                output_size=(size_px[0] // 16, size_px[1] // 16),
                preprocess_size=size_px,
                augment=augmentation_epochs is not None,
                seed=augmentation_seed,
                sample_id=item["sample_id"],
                epoch=0 if augmentation_epochs is None else augmentation_epochs[index],
            )
        )
    loaded["relation_inputs"] = relation_inputs
    return loaded


def move_microbatch(loaded, device):
    """Move the dense inputs to the GPU; relation inputs move inside the model."""
    def move(value):
        if isinstance(value, torch.Tensor):
            return value.to(device)
        if isinstance(value, list):
            return [move(item) for item in value]
        return value

    return {key: value if key == "relation_inputs" else move(value) for key, value in loaded.items()}


class MicrobatchPrefetch:
    """Load the next microbatch on a CPU thread while the GPU trains on the current one."""

    def __init__(self, loader, start, stop):
        self.loader, self.index, self.stop = loader, start, stop
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scenario-data")
        self.future = self.pool.submit(loader, start) if start < stop else None

    def take(self):
        value = self.future.result()
        self.index += 1
        self.future = (
            self.pool.submit(self.loader, self.index)
            if self.index < self.stop
            else None
        )
        return value

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def forward_losses(
    model,
    object_encoder,
    loaded: dict,
    args: argparse.Namespace,
    device: torch.device,
    generator: torch.Generator,
    sigma: float | None = None,
) -> dict[str, torch.Tensor]:
    raw_model = unwrap(model)
    context = [text[: raw_model.text_len] for text in loaded["text"]]
    object_features = object_encoder(loaded["parameters"], loaded["gravity"], loaded["relation_inputs"])
    set_conditions(
        raw_model,
        loaded["track_maps"],
        relation_inputs=loaded["relation_inputs"],
        object_features=object_features,
    )
    if sigma is None:
        sigmas = shifted_uniform_sigmas(
            len(loaded["latents"]), device, shift=args.flow_shift, generator=generator,
        )
    else:
        sigmas = torch.full((len(loaded["latents"]),), sigma, device=device)
    flow = make_ti2v_flow_batch(
        loaded["latents"],
        sigmas,
        patch_size=tuple(raw_model.patch_size),
        generator=generator,
    )
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        predictions = model(
            flow["noisy_latents"],
            t=flow["timesteps"],
            context=context,
            seq_len=flow["seq_len"],
        )
        flow_masks = [
            balanced_motion_loss_mask(
                base_mask,
                source_target_motion_envelope(motion_mask),
                args.motion_foreground_share,
            )
            for base_mask, motion_mask in zip(flow["loss_masks"], loaded["motion_masks"])
        ]
        flow_matching = masked_flow_loss(predictions, flow["targets"], flow_masks)
        total = args.flow_loss_weight * flow_matching
    return {"total": total, "flow_matching": flow_matching, "sigma": sigmas.mean()}


def mean_over_ranks(totals: dict[str, float], count: float, device, world_size: int) -> dict[str, float]:
    keys = sorted(totals)
    tensor = torch.tensor([*(totals[key] for key in keys), count], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    values = tensor.cpu().tolist()
    return {key: values[index] / values[-1] for index, key in enumerate(keys)}


@torch.no_grad()
def _validate_records(model, object_encoder, records, args, device, rank, world_size,
                      environment_store) -> dict[str, float]:
    """Validation loss at three noise levels on the same microbatches at every validation."""
    model, object_encoder = unwrap(model), unwrap(object_encoder)
    model.eval()
    object_encoder.eval()
    totals = {"total": 0.0, "flow_matching": 0.0}
    for batch_index in range(args.validation_batches):
        batch = make_training_batch(records, batch_index, rank, world_size, args.seed + 9_000_000)
        loaded = load_microbatch(
            batch, device, size_px=SIZE_PX,
            environment_store=environment_store, relation_settings=environment_config(args),
        )
        generator = torch.Generator(device=device).manual_seed(
            args.seed + 10_000_000 + batch_index * world_size + rank
        )
        losses = forward_losses(
            model, object_encoder, loaded, args, device, generator,
            sigma=VALIDATION_SIGMAS[batch_index % len(VALIDATION_SIGMAS)],
        )
        for key in totals:
            totals[key] += float(losses[key].cpu())
    model.train()
    object_encoder.train()
    return mean_over_ranks(totals, float(args.validation_batches), device, world_size)


def validate(model, object_encoder, records, args, device, rank, world_size, environment_store) -> dict[str, float]:
    """Validate every object count separately and average by the number of videos."""
    groups = {}
    for item in records:
        groups.setdefault(len(dynamic_objects(item["record"])), []).append(item)
    reports = {
        count: _validate_records(model, object_encoder, subset, args, device, rank, world_size, environment_store)
        for count, subset in sorted(groups.items())
    }
    metrics = {
        key: sum(reports[count][key] * len(groups[count]) for count in reports) / len(records)
        for key in next(iter(reports.values()))
    }
    for count, report in reports.items():
        metrics.update({f"{count}obj/{key}": value for key, value in report.items()})
    return metrics


def adapter_metadata(args, completed_steps) -> dict:
    """Settings that rebuild the model at inference."""
    return {
        "schema": SCHEMA,
        "steps": completed_steps,
        "seed": args.seed,
        "lora": {"rank": args.lora_rank, "alpha": args.lora_alpha},
        "trajectory_stream": {"rank": args.trajectory_rank},
        "interaction_stream": environment_config(args),
    }


def capture_rng_state(device) -> dict:
    return {
        "torch_rng_state": torch.get_rng_state(),
        "numpy_rng_state": np.random.get_state(),
        "python_rng_state": random.getstate(),
        "cuda_rng_state": torch.cuda.get_rng_state(device),
    }


def restore_rng_state(state: dict, rank: int, device) -> None:
    selected = state["rng_states_by_rank"][rank]
    torch.set_rng_state(selected["torch_rng_state"].cpu())
    np.random.set_state(selected["numpy_rng_state"])
    random.setstate(selected["python_rng_state"])
    torch.cuda.set_rng_state(selected["cuda_rng_state"].cpu(), device)


def save_checkpoint(destination: Path, model, object_encoder, metadata: dict, optimizer,
                    completed_steps: int, rng_states: list[dict]) -> None:
    """Write the weights and the training state beside ``destination``, then move them into place."""
    temporary = destination.with_name(destination.name + ".tmp")
    shutil.rmtree(temporary, ignore_errors=True)
    save_adapter(temporary, unwrap(model), unwrap(object_encoder), metadata)
    torch.save(
        {
            "completed_steps": completed_steps,
            "optimizer": optimizer.state_dict(),
            "rng_states_by_rank": rng_states,
        },
        temporary / "training_state.pt",
    )
    shutil.rmtree(destination, ignore_errors=True)
    temporary.rename(destination)


def main() -> None:
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    output = args.output.resolve()
    relation_settings = environment_config(args)
    prefetch = None
    try:
        records = load_training_cache(args.cache_manifest)
        environment_store = EnvironmentStore(args.environment_cache)
        train_records = [item for item in records if item["record"]["split"] == "train"]
        validation_records = [item for item in records if item["record"]["split"] == "validation"]
        curriculum = partition_training_curriculum(train_records)
        if rank == 0:
            output.mkdir(parents=True, exist_ok=True)

        random.seed(args.seed + rank)
        np.random.seed(args.seed + rank)
        torch.manual_seed(args.seed + rank)
        torch.cuda.manual_seed(args.seed + rank)
        sys.path.insert(0, str(args.wan_repo.resolve()))
        from wan.modules.model import WanModel

        model = WanModel.from_pretrained(
            args.checkpoint.resolve(),
            torch_dtype=torch.bfloat16,
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        model.requires_grad_(False)
        object_encoder = ObjectEncoder()
        completed_steps = 0
        if args.resume is not None:
            load_adapter(args.resume.resolve(), model, object_encoder)
        else:
            inject_cross_attention_lora(model, rank=args.lora_rank, alpha=args.lora_alpha)
            attach_streams(model, rank=args.trajectory_rank)
        enable_block_checkpointing(model)
        model.to(device).train()
        object_encoder.to(device).train()
        optimizer = torch.optim.AdamW(optimizer_groups(object_encoder, model, args), betas=(0.9, 0.999), eps=1e-8)
        if args.resume is not None:
            state = torch.load(args.resume.resolve() / "training_state.pt", map_location=device, weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            completed_steps = int(state["completed_steps"])
            restore_rng_state(state, rank, device)
            if rank == 0:
                print(json.dumps({"resumed_at_step": completed_steps}), flush=True)

        if world_size > 1:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
            object_encoder = DistributedDataParallel(
                object_encoder,
                device_ids=[local_rank],
                output_device=local_rank,
                broadcast_buffers=False,
                find_unused_parameters=False,
            )
        torch.cuda.reset_peak_memory_stats(device)
        progress_path = output / "progress.jsonl"

        def log(report):
            with progress_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(report, sort_keys=True) + "\n")
            print(json.dumps(report), flush=True)

        def prepare_microbatch(step):
            batch = make_training_batch(train_records, step, rank, world_size, args.seed, curriculum=curriculum)
            draw_start = (step * world_size + rank) * 2
            return load_microbatch(
                batch,
                torch.device("cpu"),
                size_px=SIZE_PX,
                environment_store=environment_store,
                relation_settings=relation_settings,
                # The pass index of each video seeds its environment point dropout.
                augmentation_epochs=[
                    (draw_start + index) // len(train_records) for index in range(len(batch))
                ],
                augmentation_seed=args.seed,
            )

        prefetch = MicrobatchPrefetch(prepare_microbatch, completed_steps, args.steps)
        for step in range(completed_steps, args.steps):
            step_started = time.perf_counter()
            factor = learning_rate_factor(
                step,
                args.warmup_steps,
                args.minimum_learning_rate_ratio,
                schedule_steps=args.lr_schedule_steps,
            )
            learning_rates = apply_learning_rate(optimizer, factor)
            optimizer.zero_grad(set_to_none=True)
            loaded = move_microbatch(prefetch.take(), device)
            data_seconds = time.perf_counter() - step_started
            generator = torch.Generator(device=device).manual_seed(args.seed + step * 100_000 + rank)
            losses = forward_losses(model, object_encoder, loaded, args, device, generator)
            if not torch.isfinite(losses["total"]):
                raise RuntimeError("training loss is not finite")
            losses["total"].backward()

            trainable = [
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            ]
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            optimizer.step()
            completed_steps = step + 1
            metrics = mean_over_ranks(
                {key: float(value.detach().cpu()) for key, value in losses.items()}, 1.0, device, world_size
            )
            if rank == 0:
                log({
                    "step": completed_steps,
                    **metrics,
                    "grad_norm": float(grad_norm.detach().cpu()),
                    "learning_rates": learning_rates,
                    "step_seconds": time.perf_counter() - step_started,
                    "data_seconds": data_seconds,
                    "peak_memory_gib": torch.cuda.max_memory_allocated(device) / 2**30,
                })

            validation_due = bool(
                validation_records
                and (completed_steps % args.validation_every == 0 or completed_steps == args.steps)
            )
            if validation_due:
                validation = validate(
                    model, object_encoder, validation_records, args, device, rank, world_size, environment_store,
                )
                if rank == 0:
                    log({"step": completed_steps, "validation": validation})

            if completed_steps % args.save_every == 0 or completed_steps == args.steps or validation_due:
                barrier(world_size)
                rank_rng = capture_rng_state(device)
                rng_states = [None] * world_size if rank == 0 else None
                if world_size > 1:
                    dist.gather_object(rank_rng, rng_states, dst=0)
                else:
                    rng_states = [rank_rng]
                if rank == 0:
                    save_checkpoint(
                        output / "latest",
                        model,
                        object_encoder,
                        adapter_metadata(args, completed_steps),
                        optimizer,
                        completed_steps,
                        rng_states,
                    )
                barrier(world_size)

        barrier(world_size)
        if rank == 0:
            print(json.dumps({"output": str(output / "latest"), "completed_steps": completed_steps}), flush=True)
    finally:
        if prefetch is not None:
            prefetch.close()
        if world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
