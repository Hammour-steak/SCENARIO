"""Training objective, sampler and data loading."""
import json
import sys
from unittest.mock import patch

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import save_file  # noqa: E402
from torch import nn  # noqa: E402

import train  # noqa: E402
from environment_cache import EnvironmentStore  # noqa: E402
from scene_fixtures import motion, point_payload, record  # noqa: E402
from visual_background import save  # noqa: E402
from wan_training import (  # noqa: E402
    LoRALinear, balanced_motion_loss_mask, inject_cross_attention_lora, lora_parameters, make_ti2v_flow_batch,
    masked_flow_loss, motion_mask_from_track_map, source_target_motion_envelope,
)

class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        for name in "qkvo":
            setattr(self, name, nn.Linear(8, 8))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross_attn = Attention()
        self.self_attn = Attention()


class TwoBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([Block(), Block()])


def test_lora_starts_as_the_identity():
    model = TwoBlocks()
    inputs = torch.randn(3, 8)
    expected = model.blocks[0].cross_attn.q(inputs).detach()
    assert len(inject_cross_attention_lora(model, rank=2, alpha=2)) == 8
    layer = model.blocks[0].cross_attn.q
    assert isinstance(layer, LoRALinear)
    actual = layer(inputs)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert all(p.grad is not None for p in (layer.down.weight, layer.up.weight))
    assert all(p.grad is None for p in layer.base.parameters())
    assert len(list(lora_parameters(model))) == 16


def test_first_latent_frame_stays_clean():
    latent = torch.randn(4, 5, 6, 8)
    batch = make_ti2v_flow_batch([latent], torch.tensor([0.7]))
    torch.testing.assert_close(batch["noisy_latents"][0][:, 0], latent[:, 0])
    assert (batch["timesteps"][0][: 3 * 4] == 0).all()
    assert batch["seq_len"] == 5 * 3 * 4
    assert float(batch["loss_masks"][0][:, 0].sum()) == 0.0
    target = torch.zeros(2, 3, 2, 2)
    prediction = torch.zeros_like(target)
    prediction[:, 0] = 100
    prediction[:, 1:] = 2
    mask = torch.ones_like(target)
    mask[:, 0] = 0
    assert float(masked_flow_loss([prediction], [target], [mask])) == 4.0


def test_foreground_covers_source_and_current_occupancy():
    mask = torch.zeros(1, 3, 4, 6)
    mask[:, 0, 2, 1] = 1
    mask[:, 1, 2, 3] = 1
    mask[:, 2, 1, 5] = 1
    envelope = source_target_motion_envelope(mask)
    assert int(envelope.sum()) == 5
    assert envelope[0, 2, 2, 1] and envelope[0, 2, 1, 5]
    weighted = balanced_motion_loss_mask(torch.ones(2, 3, 4, 6), envelope, 0.75)
    share = weighted[envelope.expand(2, -1, -1, -1).bool()].sum() / weighted.sum()
    assert abs(float(share) - 0.75) < 1e-6
    assert abs(float(weighted.sum()) - 2 * 3 * 4 * 6) < 1e-3


def test_background_never_enters_the_motion_mask():
    value = torch.zeros(16, 5, 4, 4)
    value[15] = 1
    assert not motion_mask_from_track_map(value).any()
    value[3, :, 1, 1] = 1
    mask = motion_mask_from_track_map(value)
    assert mask.shape == (1, 2, 4, 4) and mask.sum() == 2


def test_learning_rate_warms_up_and_decays():
    factors = [train.learning_rate_factor(step, 10, 0.1, schedule_steps=100) for step in range(100)]
    assert factors[0] == pytest.approx(0.1)
    assert factors[9] == pytest.approx(1.0)
    assert factors[10] > factors[50] > factors[-1]
    assert factors[-1] == pytest.approx(0.1)


@pytest.mark.parametrize("world", [1, 2, 4, 6])
def test_sampler_covers_one_shuffled_pass_before_repeating(world):
    records = [{"sample_id": str(i)} for i in range(24)]
    actual = []
    for step in range(24 // (2 * world)):
        for rank in range(world):
            actual.extend(int(r["sample_id"]) for r in train.make_training_batch(records, step, rank, world, 31))
    assert actual == torch.randperm(24, generator=torch.Generator().manual_seed(100031)).tolist()


def test_curriculum_visits_base_videos_first():
    records = [{"sample_id": f"b{i}", "record": {"sweep": {"mode": "base"}}} for i in range(4)]
    records += [{"sample_id": f"s{i}", "record": {"sweep": {"mode": "one_factor"}}} for i in range(12)]
    curriculum = train.partition_training_curriculum(records)
    order = [item["sample_id"] for step in range(8)
             for item in train.make_training_batch(records, step, 0, 1, 7, curriculum=curriculum)]
    assert sorted(order[:4]) == ["b0", "b1", "b2", "b3"]
    assert sorted(order[4:]) == sorted(f"s{i}" for i in range(12))


def test_flow_objective_balances_motion_and_skips_the_first_frame():
    class Prediction(torch.nn.Module):
        text_len = 16
        patch_size = (1, 2, 2)

        def __init__(self):
            super().__init__()
            self.value = torch.nn.Parameter(torch.ones(2, 3, 2, 2))
            with torch.no_grad():
                self.value[:, 0] = 1e4

        def forward(self, inputs, **kwargs):
            return [self.value]

    with patch.object(sys, "argv", ["train"]):
        args = train.parse_args()
    model = Prediction()
    latent = torch.arange(24).reshape(2, 3, 2, 2).float() / 10
    motion_mask = torch.zeros(1, 3, 2, 2)
    motion_mask[:, 0, 0, 0] = 1
    motion_mask[:, 1, 0, 1] = 1
    motion_mask[:, 2, 1, 1] = 1
    loaded = dict(text=[torch.zeros(1, 2)], latents=[latent], motion_masks=[motion_mask], track_maps=[],
                  relation_inputs=[], parameters=None, gravity=None)
    reference = make_ti2v_flow_batch([latent], torch.tensor([0.5]), generator=torch.Generator().manual_seed(173))
    error = (model.value - reference["targets"][0]).square()[:, 1:]
    foreground = ((motion_mask[:, :1] > 0) | (motion_mask > 0)).expand_as(latent)[:, 1:]
    expected = 0.5 * error[foreground].mean() + 0.5 * error[~foreground].mean()
    with patch.object(train, "set_conditions"):
        losses = train.forward_losses(model, lambda *a: None, loaded, args, torch.device("cpu"),
                                      torch.Generator().manual_seed(173), sigma=0.5)
    assert set(losses) == {"total", "flow_matching", "sigma"}
    torch.testing.assert_close(losses["flow_matching"], expected)
    torch.testing.assert_close(losses["total"], 2 * expected)
    losses["total"].backward()
    assert not model.value.grad[:, 0].count_nonzero()
    assert model.value.grad[:, 1:].abs().sum() > 0


def write_sample(root, count):
    """Cached inputs of one video with ``count`` objects."""
    payload, background = point_payload(count)
    np.savez(root / f"points_{count}.npz", **payload)
    np.savez(root / f"trajectory_{count}.npz", **motion(payload))
    save(root / f"background_{count}.npz", background)
    np.savez(root / f"environment_{count}.npz",
             environment_xyz_camera_m=np.array([[0., -.05, 2.]], np.float32),
             environment_normal_camera=np.array([[0., 1., 0.]], np.float32),
             environment_friction=np.full((1, 1), .5, np.float32),
             environment_restitution=np.full((1, 1), .5, np.float32))
    for name, value in [("latent", {"latent": torch.full((48, 2, 4, 4), float(count))}),
                        ("text", {"context": torch.full((4, 32), float(count))}),
                        ("track", {"point_track_map": torch.zeros(16, 5, 4, 4)})]:
        save_file(value, str(root / f"{name}_{count}.safetensors"))
    item_record = record(count)
    item_record["target"]["trajectory"] = f"trajectory_{count}.npz"
    return {"sample_id": f"sample_{count}", "base_scene_id": f"group_{count}", "record": item_record,
            "dataset_root": str(root), "artifact_root": str(root),
            "latent": {"path": f"latent_{count}.safetensors"},
            "text_context": {"path": f"text_{count}.safetensors"},
            "visual_background": {"path": f"background_{count}.npz"},
            "point_track": {"path": f"track_{count}.safetensors", "source_point_trajectory": f"points_{count}.npz"}}


def test_microbatch_with_one_two_and_three_objects(tmp_path):
    items = [write_sample(tmp_path, count) for count in (1, 2, 3)]
    (tmp_path / "environment.json").write_text(json.dumps(
        {"records": [{"base_scene_id": f"group_{n}", "path": f"environment_{n}.npz"} for n in (1, 2, 3)]}))
    loaded = train.load_microbatch(
        items, torch.device("cpu"), size_px=(32, 32),
        environment_store=EnvironmentStore(tmp_path / "environment.json"),
        relation_settings=train.relation_config(), augmentation_epochs=[0, 0, 0],
    )
    assert loaded["parameters"].shape == (3, 3, 13)
    assert [float(text.mean()) for text in loaded["text"]] == [1.0, 2.0, 3.0]
    assert [inputs.objects for inputs in loaded["relation_inputs"]] == [1, 2, 3]
    # The first object rests 5 cm above the only environment point at frame 2.
    assert all(float(inputs.environment_gate.max()) > 0 for inputs in loaded["relation_inputs"])


def test_validation_weights_object_counts_by_their_videos():
    items = [{"record": record(1)}, {"record": record(2)}, {"record": record(2)}]

    def evaluate(*args):
        count = len(args[2][0]["record"]["conditioning"]["physics"]["objects"])
        return {"total": float(count), "flow_matching": count / 2.0}
    with patch("train._validate_records", side_effect=evaluate) as call:
        result = train.validate(None, None, items, None, None, 0, 1, None)
    assert call.call_count == 2
    assert result["1obj/total"] == 1.0 and result["2obj/total"] == 2.0
    assert result["total"] == pytest.approx(5 / 3)
