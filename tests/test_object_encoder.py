"""Object encoder: per-object features from physical parameters and motion."""
import pytest

torch = pytest.importorskip("torch")

from object_encoder import ObjectEncoder, object_parameters  # noqa: E402
from scene_fixtures import record, relation_inputs  # noqa: E402


def encoder():
    torch.manual_seed(83)
    return ObjectEncoder().eval()


@pytest.mark.parametrize("count", [1, 2, 3])
def test_parameters_are_padded_to_three_objects(count):
    physics = object_parameters([record(count)])
    assert physics["parameters"].shape == (1, 3, 13)
    assert not physics["parameters"][0, count:].any()
    assert physics["parameters"][0, :count, 0].tolist() == [1.0 + i for i in range(count)]
    torch.testing.assert_close(physics["gravity"], torch.tensor([[0., -9.81, 0.]]))


def test_mixed_batch_matches_single_samples():
    model = encoder()
    records = [record(n) for n in (1, 2, 3)]
    physics = object_parameters(records)
    batch = model(physics["parameters"], physics["gravity"], [relation_inputs(n) for n in (1, 2, 3)])
    for index, item in enumerate(records):
        single = object_parameters([item])
        expected = model(single["parameters"], single["gravity"], [relation_inputs(index + 1)])[0]
        assert batch[index].objects.shape == (5, index + 1, 256)
        torch.testing.assert_close(batch[index].objects, expected.objects, atol=0, rtol=0)
        torch.testing.assert_close(batch[index].global_feature, expected.global_feature, atol=0, rtol=0)


def test_object_order_permutes_the_features():
    model = encoder()
    physics = object_parameters([record(3)])
    features = model(physics["parameters"], physics["gravity"], [relation_inputs(3)])[0]
    swapped = physics["parameters"].clone()
    swapped[0, :3] = swapped[0, :3].flip(0)
    flipped = model(swapped, physics["gravity"], [relation_inputs(3)])[0]
    torch.testing.assert_close(flipped.objects, features.objects.flip(1))
    torch.testing.assert_close(flipped.global_feature, features.global_feature)
    torch.testing.assert_close(flipped.log_mass, features.log_mass.flip(0))


def test_padding_does_not_reach_the_features_or_gradients():
    model = ObjectEncoder()
    physics = object_parameters([record(1), record(2)])
    expected = [value.detach() for value in model(physics["parameters"], physics["gravity"],
                                                  [relation_inputs(1), relation_inputs(2)])]
    poisoned = physics["parameters"].clone()
    poisoned[0, 1:] = float("nan")
    poisoned[1, 2:] = float("nan")
    poisoned.requires_grad_()
    actual = model(poisoned, physics["gravity"], [relation_inputs(1), relation_inputs(2)])
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a.objects, b.objects)
    sum(value.objects.square().sum() for value in actual).backward()
    assert torch.isfinite(poisoned.grad).all()
    assert not poisoned.grad[0, 1:].any() and not poisoned.grad[1, 2:].any()
