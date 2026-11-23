"""Trajectory and interaction streams inside a small stand-in for Wan."""
import copy
import sys
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

import train  # noqa: E402
from adapter import load_adapter, save_adapter  # noqa: E402
from block_heads import enable_block_checkpointing  # noqa: E402
from object_encoder import ObjectEncoder, object_parameters  # noqa: E402
from scene_fixtures import record, relation_inputs  # noqa: E402
from streams import TrajectoryEncoder, attach_streams, set_conditions  # noqa: E402
from wan_training import inject_cross_attention_lora  # noqa: E402


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for n in ["q", "k", "v", "o"]:
            setattr(self, n, nn.Linear(2, 2))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = Attention()

    def forward(self, x, e, seq_lens, grid_sizes, freqs, context, context_lens):
        return x.sin() + context.mean() * 0.01


class ProbeWan(nn.Module):
    """Wan's calling convention: per-sample patch embedding, then 30 blocks."""
    dim = 3072
    patch_size = (1, 2, 2)
    text_len = 512

    def __init__(self):
        super().__init__()
        self.patch_embedding = nn.Conv3d(4, 3072, self.patch_size, stride=self.patch_size)
        self.blocks = nn.ModuleList(Block() for _ in range(30))

    def forward(self, videos):
        ps = [self.patch_embedding(v[None]) for v in videos]
        grids = [p.shape[2:] for p in ps]
        x = torch.cat([p.flatten(2).transpose(1, 2) for p in ps])
        ctx = x.new_zeros(len(ps), 2, 3072)
        for b in self.blocks:
            x = b(x, None, None, grids, None, ctx, None)
        return x


def model():
    torch.manual_seed(12)
    m = ProbeWan().requires_grad_(False)
    inject_cross_attention_lora(m, rank=2, alpha=2)
    attach_streams(m)
    return m


def object_features(encoder, objects=2):
    physics = object_parameters([record(objects)])
    return encoder(physics["parameters"], physics["gravity"], [relation_inputs(objects)])


def bind(m, features, offset=0.0, contact=True):
    maps = [torch.ones(16, 5, 2, 2) * (0.1 + offset) for _ in features]
    for value in maps:
        value[3::4] = 1
    set_conditions(m, maps, relation_inputs=[relation_inputs(contact=contact) for _ in maps],
                   object_features=features)
    return [torch.ones(4, 2, 2, 2) * 0.2 for _ in maps]


def test_zero_heads_keep_wan_output_and_both_encoders_learn():
    encoder = ObjectEncoder()
    torch.manual_seed(12)
    plain = ProbeWan()  # the same weights as the model below, without SCENARIO
    m = model()
    streams = m.scenario_streams
    out = m(bind(m, object_features(encoder)))
    torch.testing.assert_close(plain([torch.ones(4, 2, 2, 2) * 0.2]), out, atol=0, rtol=0)
    out.square().mean().backward()
    for head in streams.interaction_stream.heads.values():
        assert head.up.weight.grad.abs().sum() > 0
        assert not head.down.weight.grad.count_nonzero()
    m.zero_grad()
    encoder.zero_grad()
    with torch.no_grad():
        for p in streams.interaction_stream.heads.parameters():
            p.normal_(0, 0.01)
    m(bind(m, object_features(encoder))).square().mean().backward()
    assert encoder.object_mlp[0].weight.grad.abs().sum() > 0
    assert streams.interaction_stream.relation_attention.environment_branch.message[0].weight.grad.abs().sum() > 0
    assert sum(p.numel() for p in streams.interaction_stream.heads.parameters()) == 12779520
    assert sum(p.numel() for p in streams.trajectory_stream.heads.parameters()) == 1489920


@pytest.mark.parametrize("index", [0, 15, 29])
def test_every_block_head_backpropagates(index):
    encoder = ObjectEncoder()
    m = model()
    streams = m.scenario_streams
    with torch.no_grad():
        streams.interaction_stream.heads[str(index)].up.weight.normal_(0, 0.01)
    m(bind(m, object_features(encoder))).square().mean().backward()
    assert encoder.object_mlp[0].weight.grad.abs().sum() > 0
    assert streams.interaction_stream.relation_attention.environment_branch.message[0].weight.grad.abs().sum() > 0


def test_checkpointed_blocks_match_and_ignore_later_conditions():
    a = model()
    e = ObjectEncoder()
    with torch.no_grad():
        for p in a.scenario_streams.interaction_stream.heads.parameters():
            p.normal_(0, 0.01)
    b = copy.deepcopy(a)
    f = copy.deepcopy(e)
    enable_block_checkpointing(b)
    results = []
    for m, enc in [(a, e), (b, f)]:
        out = m(bind(m, object_features(enc)))
        m(bind(m, object_features(enc), offset=0.1))
        out.square().mean().backward()
        results.append(out)
    torch.testing.assert_close(*results, atol=0, rtol=0)
    for left, right in [(a, b), (e, f)]:
        for (n, p), (n2, q) in zip(left.named_parameters(), right.named_parameters()):
            assert n == n2
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad, atol=0, rtol=0)


def test_adapter_roundtrip_and_optimizer_groups(tmp_path):
    m = model()
    e = ObjectEncoder()
    with patch.object(sys, "argv", ["train"]):
        args = train.parse_args()
    groups = train.optimizer_groups(e, m, args)
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids))
    assert set(ids) == {id(p) for module in [m, e] for p in module.parameters() if p.requires_grad}
    metadata = train.adapter_metadata(args, 3)
    metadata["lora"] = {"rank": 2, "alpha": 2.0}
    save_adapter(tmp_path, m, e, metadata)
    restored, encoder = ProbeWan().requires_grad_(False), ObjectEncoder()
    assert load_adapter(tmp_path, restored, encoder) == metadata
    trained = {k: v for k, v in m.state_dict().items()
               if k.startswith("scenario_streams.") or k.endswith((".down.weight", ".up.weight"))}
    assert len(trained) == 30 * 4 * 2 + len(m.scenario_streams.state_dict())
    for k, v in trained.items():
        torch.testing.assert_close(v, restored.state_dict()[k], atol=0, rtol=0)
    for k, v in e.state_dict().items():
        torch.testing.assert_close(v, encoder.state_dict()[k], atol=0, rtol=0)


@pytest.mark.parametrize("frames", [5, 9, 13, 21, 93, 97])
def test_trajectory_encoder_supports_short_and_full_windows(frames):
    encoder = TrajectoryEncoder((1, 2, 2), rank=4)
    track_maps = torch.zeros(1, 16, frames, 30, 52)
    track_maps[:, 3] = 1
    output = encoder(track_maps)
    assert output.shape == (1, 4, 1 + (frames - 1) // 4, 15, 26)
    assert torch.isfinite(output).all()


def test_background_reaches_the_trajectory_encoder():
    torch.manual_seed(31)
    encoder = TrajectoryEncoder((1, 2, 2), rank=4)
    head = torch.nn.Linear(4, 8, bias=False)
    torch.nn.init.zeros_(head.weight)
    value = torch.zeros(1, 16, 5, 4, 4)
    value[:, 15] = 1
    temporal = torch.cat((value[:, :, :1], encoder.temporal_projection(value[:, :, 1:])), dim=2)
    assert temporal.shape == (1, 16, 2, 4, 4) and torch.all(temporal[:, 15] == 1)
    optimizer = torch.optim.SGD(list(encoder.parameters()) + list(head.parameters()), lr=.1)

    def forward(x):
        return head(encoder(x).flatten(2).transpose(1, 2))
    first = forward(value)
    assert not first.any()
    (first - 1).square().mean().backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    value.requires_grad_(True)
    result = forward(value)
    (result - 1).square().mean().backward()
    assert torch.isfinite(value.grad).all() and value.grad[:, 12:].abs().sum() > 0
    assert encoder.temporal_projection.weight.grad[:, 12:].abs().sum() > 0
