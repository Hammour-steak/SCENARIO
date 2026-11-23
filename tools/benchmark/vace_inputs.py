"""Point-patch trajectory and depth control inputs for VACE."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

def trajectory_bundle(meta, input_path):
    folder = Path(input_path).parent
    with np.load(folder / meta['artifacts']['points']['path'], allow_pickle=False) as archive:
        d = {k: archive[k] for k in archive.files}
    chosen = np.concatenate([np.flatnonzero(d['object_index'] == o)[:16]
                             for o in range(meta['object_count'])])
    first = folder / meta['artifacts']['first_frame']['path']
    with Image.open(first) as image:
        first_rgb = np.asarray(image.convert('RGB'))
    return dict(first=first, first_rgb=first_rgb, xy=d['xy'][:, chosen],
                retain=d['retain'][:, chosen], depth=d['depth'][:, chosen],
                source_masks=d['source_masks'][chosen], material_ids=d['material_ids'][chosen],
                object_index=d['object_index'][chosen], background_xy=d['background_xy'])


def place(rgb, mask, first, src, dst, keep=None):
    sx, sy = np.rint(src).astype(int)
    dx, dy = np.rint(dst).astype(int)
    for iy, oy in enumerate(range(-4, 4)):
        for ix, ox in enumerate(range(-4, 4)):
            if keep is not None and not keep[iy, ix]:
                continue
            ax, ay, bx, by = sx+ox, sy+oy, dx+ox, dy+oy
            if 0 <= ax < 832 and 0 <= ay < 480 and 0 <= bx < 832 and 0 <= by < 480:
                rgb[by, bx] = first[ay, ax]
                mask[by, bx] = 0


def sparse_observations(bundle):
    rgb = np.full((49, 480, 832, 3), 127, np.uint8)
    mask = np.full((49, 480, 832), 255, np.uint8)
    rgb[0] = bundle['first_rgb']
    mask[0] = 0
    for t in range(1, 49):
        for xy in bundle['background_xy']:
            place(rgb[t], mask[t], bundle['first_rgb'], xy, xy)
        for k in np.argsort(-bundle['depth'][t], kind='stable'):
            if bundle['retain'][t, k]:
                place(rgb[t], mask[t], bundle['first_rgb'], bundle['xy'][0, k],
                      bundle['xy'][t, k], bundle['source_masks'][k])
    return rgb, mask


def pipeline_inputs(meta, input_path, control, get_image_to_video_latent,
                    get_video_to_video_latent, get_image_latent):
    import torch
    first = Path(input_path).parent / meta['artifacts']['first_frame']['path']
    reference = get_image_latent(str(first), sample_size=[480, 832], padding=True)
    if meta['method'] == 'vace_trajectory':
        bundle = trajectory_bundle(meta, input_path)
        rgb, mask = sparse_observations(bundle)
        video, _, _ = get_image_to_video_latent(str(first), None, 49, [480, 832])
        mask = torch.from_numpy(mask)[None, None].float()
    else:  # vace_depth: GT inverse-depth control video
        rgb = control
        video, mask, _ = get_image_to_video_latent(None, None, 49, [480, 832])
    latent, _, _, _ = get_video_to_video_latent(rgb, 49, [480, 832], fps=12, ref_image=None)
    return dict(video=video, mask_video=mask, control_video=latent, subject_ref_images=reference)
