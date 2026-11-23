"""Methods, sampling settings and upstream revisions of the SCENARIO-Bench evaluation."""
SEED = 20261008
METHODS = ('scenario', 'wan', 'das', 'vace_trajectory', 'vace_depth')
# Upstream code revisions of the baselines:
#   wan   https://github.com/Wan-Video/Wan2.2               42bf4cfaa384bc21833865abc2f9e6c0e67233dc
#   das   https://github.com/IGL-HKUST/DiffusionAsShader    81890a7594976b5cba6da525dfacc014243486a6
#   vace  https://github.com/aigc-apps/VideoX-Fun          968f0e2192ba4c7a12868bf36d73260d135424ca
CHECKPOINTS = {
    'das': ('EXCAI/Diffusion-As-Shader', '0e2f9962e1eaf7dac350712c8f292597a66826e1'),
    'vace': ('alibaba-pai/Wan2.2-VACE-Fun-A14B', '4438caabbfdd7437bbb0283d86cb200d1b7223ba'),
}
DAS_NEGATIVE = ('The video is not of a high quality, it has a low resolution. '
                'Watermark present in each frame. The background is solid. '
                'Strange body and strange trajectory. Distortion.')
VACE_NEGATIVE = ('色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，'
                 '最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，'
                 '画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，'
                 '杂乱的背景，三条腿，背景人很多，倒着走')
VACE_SAMPLING = dict(steps=50, guidance=5.0, shift=12.0,
                     scheduler='FlowMatchEulerDiscreteScheduler', boundary=0.875,
                     vace_context_scale=1.0, negative_prompt=VACE_NEGATIVE,
                     teacache_threshold=0.1, teacache_skip=5, cfg_skip_ratio=0)
SAMPLING = {
    'scenario': dict(steps=30, guidance=3.0, shift=5.0),
    'wan': dict(steps=50, guidance=5.0, shift=5.0, scheduler='unipc', t5_cpu=False),
    'das': dict(steps=30, guidance=5.0, scheduler='CogVideoXDPMScheduler_trailing',
                use_dynamic_cfg=True, negative_prompt=DAS_NEGATIVE),
    'vace_trajectory': dict(VACE_SAMPLING),
    'vace_depth': dict(VACE_SAMPLING),
}
VIDEO = {
    'wan': dict(width=832, height=480, frames=97, fps=24),
    'das': dict(width=720, height=480, frames=49, fps=12),
    'vace_trajectory': dict(width=832, height=480, frames=49, fps=12),
    'vace_depth': dict(width=832, height=480, frames=49, fps=12),
}
# Common evaluation view: 720 x 415 pixels at 12 fps; frame 0 is the shared input.
EVAL_SIZE = (720, 415)


def runtime_method(method):
    return 'vace' if method in ('vace_trajectory', 'vace_depth') else method
