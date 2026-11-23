"""Save and load the SCENARIO weights: object encoder, both streams and the Wan LoRA."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from streams import attach_streams
from wan_training import inject_cross_attention_lora, lora_state_dict

SCHEMA = "scenario.adapter"


def save_adapter(output_dir: Path, model: nn.Module, object_encoder: nn.Module, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    tensors = {
        f"wan_lora.{key}": value.contiguous()
        for key, value in lora_state_dict(model).items()
    }
    tensors.update(
        {
            f"object_encoder.{key}": value.detach().cpu().contiguous()
            for key, value in object_encoder.state_dict().items()
        }
    )
    tensors.update(
        {
            key: value.detach().cpu().contiguous()
            for key, value in model.scenario_streams.state_dict().items()
        }
    )
    save_file(tensors, output_dir / "adapter.safetensors")
    (output_dir / "adapter.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_adapter(adapter_dir: Path, model: nn.Module, object_encoder: nn.Module) -> dict:
    """Add LoRA and both streams to a Wan model and load all weights."""
    metadata = json.loads((adapter_dir / "adapter.json").read_text(encoding="utf-8"))
    tensors = load_file(str(adapter_dir / "adapter.safetensors"), device="cpu")
    lora = metadata["lora"]
    replaced = inject_cross_attention_lora(model, rank=int(lora["rank"]), alpha=float(lora["alpha"]))
    modules = dict(model.named_modules())
    with torch.no_grad():
        for name in replaced:
            for projection in ("down", "up"):
                target = getattr(modules[name], projection).weight
                target.copy_(tensors[f"wan_lora.{name}.{projection}.weight"].to(dtype=target.dtype))
    prefix = "object_encoder."
    object_encoder.load_state_dict(
        {key[len(prefix):]: value for key, value in tensors.items() if key.startswith(prefix)},
        strict=True,
    )
    streams = attach_streams(model, rank=int(metadata["trajectory_stream"]["rank"]))
    streams.load_state_dict(
        {
            key: value
            for key, value in tensors.items()
            if key.startswith(("trajectory_stream.", "interaction_stream."))
        },
        strict=True,
    )
    return metadata
