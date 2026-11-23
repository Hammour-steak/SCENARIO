"""Local relation attention: neighbor queries, branches and the interaction maps."""
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from local_relation_attention import (  # noqa: E402
    LocalRelationAttention, environment_points, prepare_relation_inputs, query_environment, relation_config,
)
from object_encoder import ObjectEncoder, ObjectFeatures, object_parameters  # noqa: E402
from rigid_motion import RigidTrack, sample_kinematics  # noqa: E402
from scene_fixtures import motion, point_payload, record, relation_inputs  # noqa: E402
from streams import InteractionEncoder  # noqa: E402


def random_features(objects=2):
    return ObjectFeatures(
        torch.randn(5, objects, 256, requires_grad=True),
        torch.randn(5, 64, requires_grad=True),
        torch.zeros(objects),
        torch.tensor([0.0, -9.81, 0.0]).expand(5, 3),
    )


def floor(count=400):
    """A floor at y = -0.5 below the fixture objects, with upward normals."""
    rng = np.random.default_rng(3)
    xyz = np.c_[rng.uniform(-1.5, 1.5, count), np.full(count, -.5), rng.uniform(1.5, 2.5, count)]
    return {
        "environment_xyz_camera_m": xyz.astype(np.float32),
        "environment_normal_camera": np.tile([[0., 1., 0.]], (count, 1)).astype(np.float32),
        "environment_friction": np.full((count, 1), .4, np.float32),
        "environment_restitution": np.full((count, 1), .2, np.float32),
    }


def test_environment_neighbors_are_weighted_by_distance():
    environment = np.array([[0., 0., 0., 0., 1., 0., .5, .2], [0., .1, 0., 0., 1., 0., .5, .2]], np.float32)
    ids, edges, weights = query_environment(np.array([[0., .05, 0.], [5., 5., 5.]]), environment, .15)
    assert ids.tolist() == [0]
    np.testing.assert_allclose(weights[0, :2], (1 - (.05 / .15) ** 2) ** 2, rtol=1e-5)
    assert not weights[0, 2:].any() and not edges[0, 2:].any()
    np.testing.assert_allclose(sorted(edges[0, :2, 6]), [-1 / 3, 1 / 3], rtol=1e-5)


def test_environment_dropout_depends_only_on_sample_and_pass():
    config = relation_config()
    rows = [environment_points(floor(), config, augment=True, seed=1, sample_id="a", epoch=e) for e in range(8)]
    again = environment_points(floor(), config, augment=True, seed=1, sample_id="a", epoch=3)
    np.testing.assert_array_equal(rows[3], again)
    assert len({len(r) for r in rows}) > 1
    assert all(len(r) >= 360 for r in rows)
    assert len(environment_points(floor(), config)) == 400


def test_relation_inputs_of_a_scene_reach_the_interaction_maps():
    payload, background = point_payload(2)
    payload["points_camera_m"][..., 1] -= .45  # 5 cm above the floor
    kinematics = sample_kinematics(RigidTrack(payload, motion(payload)), payload)
    inputs = prepare_relation_inputs(payload, floor(), background, relation_config(), kinematics=kinematics,
                                     output_size=(2, 2), preprocess_size=(8, 8))
    assert len(inputs.environment_edges) and inputs.environment_gate.max() > 0
    assert len(inputs.object_edges) == 0  # the two objects are 0.75 m apart
    physics = object_parameters([record(2)])
    features = ObjectEncoder()(physics["parameters"], physics["gravity"], [inputs])[0]
    maps = LocalRelationAttention().eval()(inputs, features)
    assert maps.shape == (5, 3, 2, 2, 256) and torch.isfinite(maps).all()
    assert maps[:, 0].abs().sum() > 0 and not maps[:, 2].any()


@pytest.mark.parametrize("contact", [False, True])
def test_object_features_change_only_their_own_slot(contact):
    module = LocalRelationAttention()
    inputs = relation_inputs(contact=contact)
    a = random_features()
    b = ObjectFeatures(a.objects.detach().clone(), a.global_feature, a.log_mass, a.gravity)
    b.objects[:, 0] += 1
    x, y = module(inputs, a), module(inputs, b)
    assert not torch.equal(x[:, 0], y[:, 0])
    torch.testing.assert_close(x[:, 1:], y[:, 1:], atol=0, rtol=0)
    assert not x[:, 2].count_nonzero()
    assert x[:, 0].count_nonzero()


@pytest.mark.parametrize("contact,visible", [(True, True), (False, True), (False, False)])
def test_all_parameters_have_finite_gradients(contact, visible):
    module = LocalRelationAttention()
    encoder = InteractionEncoder((1, 2, 2))
    features = random_features()
    out = encoder(module(relation_inputs(contact=contact, visible=visible), features))
    out.square().sum().backward()
    for parameter in [*module.parameters(), *encoder.parameters()]:
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    assert features.objects.grad is not None and torch.isfinite(features.objects.grad).all()
    if not visible:
        assert not out.count_nonzero()


def test_heads_are_independent_and_ignore_absent_neighbors():
    torch.manual_seed(23)
    branch = LocalRelationAttention().environment_branch
    edges = torch.randn(3, 8, branch.message[0].in_features)
    weights = torch.rand(3, 8)
    weights[:, -2:] = 0
    with torch.no_grad():
        branch.logit.weight.zero_()
        baseline = branch(edges, weights)
        branch.logit.weight[0].fill_(2)
        result = branch(edges, weights)
        assert not torch.allclose(result[:, :128], baseline[:, :128])
        torch.testing.assert_close(result[:, 128:], baseline[:, 128:], atol=0, rtol=0)
        changed = edges.clone()
        changed[:, -2:] = torch.randn_like(changed[:, -2:]) * 20
        torch.testing.assert_close(branch(changed, weights), result)
        permutation = torch.randperm(8)
        torch.testing.assert_close(branch(edges[:, permutation], weights[:, permutation]), result)
    branch(edges, weights).square().sum().backward()
    assert (branch.logit.weight.grad.abs().sum(1) > 0).all()


class Interaction(nn.Module):
    def __init__(self):
        super().__init__()
        self.object_encoder = ObjectEncoder()
        self.relation_attention = LocalRelationAttention()
        self.encoder = InteractionEncoder((1, 2, 2))
        self.head = nn.Linear(256, 3, bias=False)
        nn.init.zeros_(self.head.weight)

    def forward(self, object_count, visible, contact):
        inputs = relation_inputs(objects=object_count, visible=visible, contact=contact)
        physics = object_parameters([record(object_count)])
        features = self.object_encoder(physics["parameters"], physics["gravity"], [inputs])[0]
        grid = self.encoder(self.relation_attention(inputs, features))
        return self.head(grid.flatten(2).transpose(1, 2))


def _distributed_worker(rank, path):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel

    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(path).as_uri(), rank=rank, world_size=4)
    try:
        module = DistributedDataParallel(Interaction())
        optimizer = torch.optim.AdamW(module.parameters(), lr=0.001)
        for step in range(3):
            optimizer.zero_grad(set_to_none=True)
            output = module(1 + rank % 3, rank != 3, rank < 2)
            (output - 1).square().mean().backward()
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in gradients)
            flat = torch.cat([g.flatten() for g in gradients])
            peers = [torch.empty_like(flat) for _ in range(4)]
            dist.all_gather(peers, flat)
            for peer in peers:
                torch.testing.assert_close(flat, peer, atol=0, rtol=0)
            if step:
                assert sum(float(p.grad.abs().sum()) for p in module.module.object_encoder.parameters()) > 0
            optimizer.step()
    finally:
        dist.destroy_process_group()


def test_four_ranks_with_different_object_counts_and_an_empty_rank(tmp_path):
    import torch.multiprocessing as mp
    mp.spawn(_distributed_worker, args=(str(tmp_path / "init"),), nprocs=4, join=True)
