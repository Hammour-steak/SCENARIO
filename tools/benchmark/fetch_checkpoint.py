#!/usr/bin/env python3
"""Download the pinned DaS or VACE checkpoint from Hugging Face."""
from __future__ import annotations

import argparse
from pathlib import Path

from protocol import CHECKPOINTS


def wanted(method, name):
    if method == "das":
        return name.startswith(("vae/", "text_encoder/", "tokenizer/", "transformer/", "scheduler/")) or name in {"model_index.json", "README.md"}
    return name.startswith(("google/", "low_noise_model/", "high_noise_model/")) or name in {
        "Wan2.1_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth",
        "config.json", "configuration.json", "README.md", "README_en.md",
    }


def main():
    from huggingface_hub import HfApi, snapshot_download

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=CHECKPOINTS, required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    repo, revision = CHECKPOINTS[args.method]
    files = [s.rfilename for s in HfApi().model_info(repo, revision=revision).siblings
             if wanted(args.method, s.rfilename)]
    snapshot_download(repo_id=repo, revision=revision, local_dir=str(args.output.resolve()),
                      allow_patterns=files)
    print(f"downloaded {len(files)} files of {repo} to {args.output}")


if __name__ == "__main__":
    main()
