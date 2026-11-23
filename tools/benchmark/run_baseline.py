#!/usr/bin/env python3
"""Run one baseline on one benchmark case with its upstream code."""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from protocol import CHECKPOINTS, SAMPLING, SEED, runtime_method
from release import read_json


def upstream_module(name: str, path: Path):
    """Load one upstream source file without importing its package."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    # Dataclasses in upstream modules look up their defining module here.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def runtime_paths(config_path: Path, method: str) -> dict:
    values = read_json(config_path)["methods"][method]
    return {key: (config_path.parent / Path(values[key]).expanduser()).resolve()
            for key in ("repo", "checkpoint", "python")}


def load_hf_component(cls, checkpoint, subfolder, dtype, *, native_base_loader=False):
    kwargs = dict(subfolder=subfolder, local_files_only=True, torch_dtype=dtype, output_loading_info=True)
    if native_base_loader:
        # The DaS transformer overrides from_pretrained; use the inherited diffusers loader.
        from diffusers.models.modeling_utils import ModelMixin
        model, _ = ModelMixin.from_pretrained.__func__(cls, checkpoint, **kwargs)
    else:
        model, _ = cls.from_pretrained(checkpoint, **kwargs)
    return model


def load_control(meta: dict, input_path: Path):
    if meta["method"] in ("wan", "vace_trajectory"):
        return None
    with np.load(input_path.parent / meta["artifacts"]["control"]["path"], allow_pickle=False) as archive:
        return archive["rgb"]


def run_wan(meta, runtime, image, control, options):
    from wan import WanTI2V
    from wan.configs import WAN_CONFIGS
    profile = meta["profile"]
    pipeline = WanTI2V(WAN_CONFIGS["ti2v-5B"], str(runtime["checkpoint"]),
                      device_id=0, rank=0, t5_cpu=options["t5_cpu"], init_on_cpu=True,
                      convert_model_dtype=True)
    video = pipeline.generate(meta["prompt"], img=image, max_area=profile["width"]*profile["height"],
                              frame_num=profile["frames"], shift=options["shift"],
                              sample_solver="unipc", sampling_steps=options["steps"],
                              guide_scale=options["guidance"], seed=options["seed"],
                              offload_model=True)
    return ((video.float().clamp(-1, 1)+1)*127.5).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def run_das(meta, runtime, image, control, options):
    import torch
    from diffusers import AutoencoderKLCogVideoX, CogVideoXDDIMScheduler, CogVideoXDPMScheduler
    from transformers import T5EncoderModel, T5Tokenizer
    path = runtime["repo"] / "models/cogvideox_tracking.py"
    module = upstream_module("das_cogvideox_tracking", path)
    checkpoint = str(runtime["checkpoint"])
    tokenizer = T5Tokenizer.from_pretrained(checkpoint, subfolder="tokenizer", local_files_only=True)
    pipeline = module.CogVideoXImageToVideoPipelineTracking(
        vae=load_hf_component(AutoencoderKLCogVideoX, checkpoint, "vae", torch.bfloat16),
        text_encoder=load_hf_component(T5EncoderModel, checkpoint, "text_encoder", torch.bfloat16),
        tokenizer=tokenizer,
        transformer=load_hf_component(module.CogVideoXTransformer3DModelTracking, checkpoint, "transformer", torch.bfloat16,
                                      native_base_loader=True),
        scheduler=CogVideoXDDIMScheduler.from_pretrained(checkpoint, subfolder="scheduler", local_files_only=True),
    )
    pipeline.scheduler = CogVideoXDPMScheduler.from_config(pipeline.scheduler.config, timestep_spacing="trailing")
    pipeline.to("cuda:0", dtype=torch.bfloat16)
    pipeline.vae.enable_slicing()
    pipeline.vae.enable_tiling()
    for model in (pipeline.vae, pipeline.transformer, pipeline.text_encoder):
        model.eval()
    # As in the upstream inference, the tracking video enters the VAE in [0, 1].
    frames = torch.from_numpy(control.copy()).permute(0, 3, 1, 2).float()/255
    frames = frames.to('cuda:0', torch.bfloat16)
    first_tracking = frames[0:1]
    tracking = frames.unsqueeze(0).permute(0, 2, 1, 3, 4)
    pipeline.transformer.gradient_checkpointing = False
    with torch.no_grad():
        tracks = pipeline.vae.encode(tracking).latent_dist.sample()
        tracks = (tracks*pipeline.vae.config.scaling_factor).permute(0, 2, 1, 3, 4)
        result = pipeline(
            image=image, prompt=meta["prompt"],
            negative_prompt=options['negative_prompt'],
            height=meta["profile"]["height"], width=meta["profile"]["width"],
            num_frames=meta["profile"]["frames"], num_inference_steps=options["steps"],
            guidance_scale=options["guidance"], use_dynamic_cfg=options['use_dynamic_cfg'],
            generator=torch.Generator().manual_seed(options["seed"]),
            num_videos_per_prompt=1, tracking_maps=tracks, tracking_image=first_tracking,
        ).frames[0]
    return np.stack([np.asarray(frame.convert("RGB")) for frame in result])


def run_vace(meta, runtime, image, control, options):
    import torch
    from omegaconf import OmegaConf
    from diffusers import FlowMatchEulerDiscreteScheduler
    from transformers import AutoTokenizer
    from videox_fun.models import AutoencoderKLWan, VaceWanTransformer3DModel, WanT5EncoderModel
    from videox_fun.models.cache_utils import get_teacache_coefficients
    from videox_fun.utils.utils import get_image_to_video_latent, get_video_to_video_latent, get_image_latent, filter_kwargs
    from vace_inputs import pipeline_inputs
    module = upstream_module('videox_fun.pipeline.pipeline_wan2_2_vace_fun',
                             runtime['repo'] / 'videox_fun/pipeline/pipeline_wan2_2_vace_fun.py')
    config = OmegaConf.to_container(OmegaConf.load(runtime['repo'] / 'config/wan2.2/wan_civitai_t2v.yaml'))
    checkpoint = runtime["checkpoint"]
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint / "google/umt5-xxl"), local_files_only=True)
    models = [VaceWanTransformer3DModel.from_pretrained(
                  str(checkpoint/folder), transformer_additional_kwargs=config['transformer_additional_kwargs'],
                  low_cpu_mem_usage=True, torch_dtype=torch.bfloat16).eval()
              for folder in ('low_noise_model', 'high_noise_model')]
    vae = AutoencoderKLWan.from_pretrained(str(checkpoint / "Wan2.1_VAE.pth"),
                                             additional_kwargs=config["vae_kwargs"]).to(torch.bfloat16)
    text_encoder = WanT5EncoderModel.from_pretrained(
        str(checkpoint / "models_t5_umt5-xxl-enc-bf16.pth"), additional_kwargs=config["text_encoder_kwargs"],
        low_cpu_mem_usage=True, torch_dtype=torch.bfloat16).eval()
    pipeline = module.Wan2_2VaceFunPipeline(transformer=models[0], transformer_2=models[1], vae=vae,
        tokenizer=tokenizer, text_encoder=text_encoder,
        scheduler=FlowMatchEulerDiscreteScheduler(**filter_kwargs(FlowMatchEulerDiscreteScheduler, config['scheduler_kwargs'])))
    pipeline.enable_model_cpu_offload(gpu_id=0)
    coefficients = get_teacache_coefficients(CHECKPOINTS['vace'][0])
    pipeline.transformer.enable_teacache(coefficients, options['steps'], options['teacache_threshold'],
                                         num_skip_start_steps=options['teacache_skip'], offload=False)
    pipeline.transformer_2.share_teacache(transformer=pipeline.transformer)
    pipeline.transformer.enable_cfg_skip(options['cfg_skip_ratio'], options['steps'])
    pipeline.transformer_2.share_cfg_skip(transformer=pipeline.transformer)
    for model in (*models, vae, text_encoder):
        model.eval()
    count = meta['profile']['frames']
    inputs = pipeline_inputs(meta, Path(meta['_input_path']), control, get_image_to_video_latent,
                             get_video_to_video_latent, get_image_latent)
    with torch.no_grad():
        result = pipeline(
            meta["prompt"], negative_prompt=options['negative_prompt'],
            num_frames=count, height=image.height, width=image.width,
            generator=torch.Generator(device="cuda:0").manual_seed(options["seed"]),
            guidance_scale=options["guidance"], num_inference_steps=options["steps"],
            **inputs, boundary=options['boundary'], shift=options["shift"],
            vace_context_scale=options['vace_context_scale'], output_type='pil',
        ).videos
    return (result[0].float().clamp(0, 1)*255).round().byte().permute(1, 2, 3, 0).cpu().numpy()


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--runtime-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    meta = read_json(args.input)
    runtime = runtime_paths(args.runtime_config.resolve(), runtime_method(meta["method"]))
    control = load_control(meta, args.input)
    with Image.open(args.input.parent / meta["artifacts"]["first_frame"]["path"]) as file:
        image = file.convert("RGB")
    options = {**SAMPLING[meta["method"]], "seed": SEED}
    report = {"case_id": meta['case_id'], "method": meta["method"], "options": options, "profile": meta["profile"]}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(runtime["repo"]))
    import torch
    torch.cuda.set_device(0)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    start = time.monotonic()
    meta['_input_path'] = str(args.input.resolve())
    renderer = run_vace if runtime_method(meta['method']) == 'vace' else {'wan': run_wan, 'das': run_das}[meta['method']]
    rgb = renderer(meta, runtime, image, control, options)
    np.savez_compressed(output / "generated.npz", rgb=rgb)
    import imageio.v2 as imageio
    imageio.mimwrite(output / "generated.mp4", rgb, fps=meta['profile']['fps'], codec="libx264", quality=8, macro_block_size=1)
    report.update(elapsed_seconds=time.monotonic()-start)
    (output / "result.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
