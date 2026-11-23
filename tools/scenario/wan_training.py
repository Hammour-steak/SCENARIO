"""Cross-attention LoRA and the first-frame flow matching objective of Wan2.2 TI2V."""

import math

import torch
from torch import nn

from track_maps import CHANNELS_PER_SLOT, MAX_OBJECTS


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / rank
        self.down = nn.Linear(base.in_features, rank, bias=False, dtype=torch.float32)
        self.up = nn.Linear(rank, base.out_features, bias=False, dtype=torch.float32)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        base_output = self.base(inputs)
        with torch.autocast(device_type=inputs.device.type, enabled=False):
            delta = self.up(self.down(inputs.float()))
        return base_output + delta.to(base_output.dtype) * self.scaling


def inject_cross_attention_lora(model: nn.Module, rank: int = 16, alpha: float = 16.0) -> list[str]:
    replaced = []
    for block_index, block in enumerate(model.blocks):
        attention = block.cross_attn
        for name in ("q", "k", "v", "o"):
            setattr(attention, name, LoRALinear(getattr(attention, name), rank, alpha))
            replaced.append(f"blocks.{block_index}.cross_attn.{name}")
    return replaced


def lora_parameters(model: nn.Module):
    for module in model.modules():
        if isinstance(module, LoRALinear):
            yield from module.down.parameters()
            yield from module.up.parameters()


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            result[f"{name}.down.weight"] = module.down.weight.detach().cpu()
            result[f"{name}.up.weight"] = module.up.weight.detach().cpu()
    return result


def motion_mask_from_track_map(track_map: torch.Tensor) -> torch.Tensor:
    """Object occupancy at the latent frame rate, from the object slots of the track maps."""
    visibility = track_map[CHANNELS_PER_SLOT - 1:MAX_OBJECTS * CHANNELS_PER_SLOT:CHANNELS_PER_SLOT]
    full_current = visibility.amax(dim=0)
    frame_count = int(full_current.shape[0])
    if frame_count == 1:
        current = full_current
    else:
        current = torch.cat(
            (
                full_current[:1],
                full_current[1:]
                .reshape((frame_count - 1) // 4, 4, *full_current.shape[1:])
                .amax(dim=1),
            ),
            dim=0,
        )
    return current.gt(0).unsqueeze(0).to(dtype=track_map.dtype)


def shifted_uniform_sigmas(
    batch_size: int,
    device: torch.device,
    shift: float = 5.0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    uniform = torch.rand(batch_size, device=device, generator=generator)
    return shift * uniform / (1.0 + (shift - 1.0) * uniform)


def make_ti2v_flow_batch(
    latents: list[torch.Tensor],
    sigmas: torch.Tensor,
    patch_size: tuple[int, int, int] = (1, 2, 2),
    generator: torch.Generator | None = None,
) -> dict:
    """Noise every latent frame except the first, which stays the clean first frame."""
    noisy_latents = []
    targets = []
    loss_masks = []
    timestep_rows = []
    for latent, sigma in zip(latents, sigmas):
        noise = torch.randn(
            latent.shape,
            dtype=latent.dtype,
            device=latent.device,
            generator=generator,
        )
        mask = torch.ones_like(latent)
        mask[:, 0] = 0
        sigma_value = sigma.to(dtype=latent.dtype)
        interpolated = (1.0 - sigma_value) * latent + sigma_value * noise
        noisy_latents.append((1.0 - mask) * latent + mask * interpolated)
        targets.append(noise - latent)
        loss_masks.append(mask)
        patch_mask = mask[0, :: patch_size[0], :: patch_size[1], :: patch_size[2]]
        timestep_rows.append(patch_mask.flatten().float() * sigma.float() * 1000.0)
    return {
        "noisy_latents": noisy_latents,
        "targets": targets,
        "loss_masks": loss_masks,
        "timesteps": torch.stack(timestep_rows),
        "seq_len": len(timestep_rows[0]),
    }


def masked_flow_loss(
    predictions: list[torch.Tensor],
    targets: list[torch.Tensor],
    masks: list[torch.Tensor],
) -> torch.Tensor:
    numerator = sum(
        ((prediction.float() - target.float()).square() * mask.float()).sum()
        for prediction, target, mask in zip(predictions, targets, masks)
    )
    denominator = sum(mask.float().sum() for mask in masks).clamp_min(1.0)
    return numerator / denominator


def balanced_motion_loss_mask(
    base_mask: torch.Tensor,
    motion_mask: torch.Tensor,
    foreground_share: float,
) -> torch.Tensor:
    """Give the foreground region ``foreground_share`` of the loss and the background the rest (Eq. 5)."""
    if motion_mask.shape[0] == 1:
        motion_mask = motion_mask.expand(base_mask.shape[0], -1, -1, -1)
    valid = base_mask.float()
    foreground = motion_mask.gt(0).float() * valid
    background = (1.0 - motion_mask.gt(0).float()) * valid
    foreground_count = foreground.sum()
    background_count = background.sum()
    if foreground_count.item() == 0 or background_count.item() == 0:
        return valid
    total = valid.sum()
    return foreground * (foreground_share * total / foreground_count) + background * (
        (1.0 - foreground_share) * total / background_count
    )


def source_target_motion_envelope(motion_mask: torch.Tensor) -> torch.Tensor:
    """Foreground region: object occupancy in frame 0 or in the current latent frame."""
    source = motion_mask[:, :1].gt(0).expand(-1, motion_mask.shape[1], -1, -1)
    return torch.logical_or(source, motion_mask.gt(0)).to(motion_mask.dtype)
