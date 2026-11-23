"""Video decoding, SSIM and LPIPS for the benchmark scores."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def decode_video(path: Path) -> np.ndarray:
    capture = cv2.VideoCapture(str(path))
    try:
        values = []
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            values.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(values)


def ssim_rgb(left: np.ndarray, right: np.ndarray) -> float:
    """Wang et al. SSIM with the conventional 11x11 sigma=1.5 window."""
    x = np.asarray(left, np.float64)
    y = np.asarray(right, np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu_x = cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]
    mu_y = cv2.GaussianBlur(y, (11, 11), 1.5)[5:-5, 5:-5]
    sigma_x = cv2.GaussianBlur(x*x, (11, 11), 1.5)[5:-5, 5:-5] - mu_x*mu_x
    sigma_y = cv2.GaussianBlur(y*y, (11, 11), 1.5)[5:-5, 5:-5] - mu_y*mu_y
    sigma_xy = cv2.GaussianBlur(x*y, (11, 11), 1.5)[5:-5, 5:-5] - mu_x*mu_y
    score = ((2*mu_x*mu_y+c1)*(2*sigma_xy+c2))/((mu_x*mu_x+mu_y*mu_y+c1)*(sigma_x+sigma_y+c2))
    return float(score.mean())


def lpips_frames(model, prediction: np.ndarray, target: np.ndarray, batch_size: int = 4) -> list[float]:
    """LPIPS of every frame pair on the CPU."""
    import torch
    values = []
    for start in range(0, len(prediction), batch_size):
        pred = torch.from_numpy(prediction[start:start+batch_size].copy()).permute(0,3,1,2).float()/127.5-1
        truth = torch.from_numpy(target[start:start+batch_size].copy()).permute(0,3,1,2).float()/127.5-1
        with torch.inference_mode():
            values.extend(float(x) for x in model(pred, truth).reshape(-1).cpu())
    return values
