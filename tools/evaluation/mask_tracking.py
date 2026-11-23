"""SAM 2 tracking of object masks from a shared first frame."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np


def exclusive_masks(logits):
    values = np.asarray(logits)
    if values.ndim == 4 and values.shape[1] == 1:
        values = values[:, 0]
    winner = values.argmax(axis=0)
    foreground = values.max(axis=0) > 0
    return np.stack([(winner == o) & foreground for o in range(len(values))])


class ArrayFrames:
    """In-memory RGB frames with the SAM 2 resize and channel normalization."""

    def __init__(self, rgb, size):
        self.rgb, self.size = rgb, size

    def __len__(self):
        return len(self.rgb)

    def __getitem__(self, index):
        import torch
        frame = cv2.resize(self.rgb[index], (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        value = torch.from_numpy(frame.copy()).permute(2, 0, 1).float() / 255.
        return (value - torch.tensor([.485, .456, .406])[:, None, None]) / torch.tensor([.229, .224, .225])[:, None, None]


def new_state(predictor, rgb):
    import sam2.sam2_video_predictor as module

    def loader(**kwargs):
        return ArrayFrames(rgb, kwargs['image_size']), rgb.shape[1], rgb.shape[2]
    with patch.object(module, 'load_video_frames', side_effect=loader):
        return predictor.init_state('rgb-array', offload_video_to_cpu=True,
                                    offload_state_to_cpu=True, async_loading_frames=False)


def build_tracker(checkpoint, config, device):
    from sam2.build_sam import build_sam2_video_predictor
    return build_sam2_video_predictor(config, str(Path(checkpoint).resolve()), device=device,
                                      apply_postprocessing=False)


def initial_masks(predictor, first_rgb, boxes, foreground, minimum=16):
    """First-frame object masks from boxes, restricted to the ground-truth foreground."""
    import torch
    boxes = np.asarray(boxes, np.float32)
    if len(boxes) == 1:
        return foreground[None].copy()
    with torch.inference_mode():
        state = new_state(predictor, first_rgb[None])
        for o, box in enumerate(boxes):
            _, _, logits = predictor.add_new_points_or_box(state, frame_idx=0, obj_id=o + 1, box=box)
        masks = exclusive_masks(logits.detach().float().cpu().numpy())
    masks &= foreground[None]
    if (masks.sum(axis=(-2, -1)) < minimum).any():
        raise ValueError('an object has no first-frame mask')
    return masks


def track_video(predictor, rgb, seeds):
    """Propagate the first-frame masks through the video."""
    import torch
    masks = np.zeros((len(rgb), len(seeds), *rgb.shape[1:3]), dtype=bool)
    with torch.inference_mode():
        state = new_state(predictor, rgb)
        for o, mask in enumerate(seeds):
            predictor.add_new_mask(state, frame_idx=0, obj_id=o + 1, mask=mask)
        for t, _, logits in predictor.propagate_in_video(state, start_frame_idx=0, reverse=False):
            masks[t] = exclusive_masks(logits.detach().float().cpu().numpy())
    masks[0] = seeds
    return masks
