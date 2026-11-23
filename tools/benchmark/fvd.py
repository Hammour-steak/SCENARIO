"""FVD with the I3D detector of StyleGAN-V on the common evaluation view."""
from __future__ import annotations

import json
from pathlib import Path
import urllib.request

import numpy as np

I3D_URL = 'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'


def load_detector(path, device):
    import torch
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(I3D_URL, path)
    return torch.jit.load(str(path), map_location='cpu').eval().to(device)


def features(detector, frames, device):
    """One 400-d feature from the 48 frames after the shared first frame."""
    import torch
    clip = torch.from_numpy(np.ascontiguousarray(frames[1:])).permute(3, 0, 1, 2).unsqueeze(0).contiguous().to(device)
    with torch.inference_mode():
        return detector(clip, rescale=True, resize=True, return_features=True).cpu().numpy()[0].astype(np.float64)


def frechet_distance(a, b):
    """Frechet distance between two feature sets with population covariances."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    ca, cb = a - a.mean(0), b - b.mean(0)
    trace_sqrt = np.linalg.svd(ca @ cb.T / np.sqrt(len(a) * len(b)), compute_uv=False).sum()
    value = (np.square(a.mean(0) - b.mean(0)).sum() + np.trace(ca.T @ ca) / len(a)
             + np.trace(cb.T @ cb) / len(b) - 2 * trace_sqrt)
    return max(0.0, float(value))


def run_fvd(args, selection, outputs, common_frames, ground_truth, write_json):
    import torch
    if args.device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    detector = load_detector(args.i3d, args.device)
    cache = Path(args.run) / 'fvd_features'
    names = ['ground_truth', *selection['methods']]
    values = {name: [] for name in names}
    for entry in selection['entries']:
        case = entry['case_id']
        for name in names:
            path = cache / name / f'{case}.npy'
            if not path.exists():
                if name == 'ground_truth':
                    frames = ground_truth(selection['benchmark'], entry)
                else:
                    with np.load(outputs(args.run, case, name)[2], allow_pickle=False) as z:
                        frames = common_frames(z['rgb'], name)
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, features(detector, frames, args.device))
            values[name].append(np.load(path))
        print(case, flush=True)
    result = {m: frechet_distance(values['ground_truth'], values[m]) for m in selection['methods']}
    write_json(Path(args.run) / 'fvd.json', result)
    print(json.dumps(result, indent=2))
