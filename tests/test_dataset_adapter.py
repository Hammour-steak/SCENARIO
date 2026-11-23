"""Adapting SCENARIO-Data releases of one, two and three objects."""
import argparse
import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

import adapt_dataset_release as adapter
from records import dynamic_objects

SWEEP_AXES = ("mass_kg", "contact_friction", "contact_restitution")


def write_release(root, count, target_count=1):
    release = root / "release"
    ids = [f"object_{chr(97+i)}" for i in range(count)]
    objects = []
    for i, oid in enumerate(ids):
        objects.append({
            "object_id": oid,
            "collision_proxy": {"type": "sphere", "radius_m": .1},
            "inertia_diagonal_kg_m2": [.1 * (i+1)] * 3,
            "initial_state": {"position_m": [i*.4-.4, 0., 1.], "quaternion_wxyz": [1., 0., 0., 0.],
                              "linear_velocity_m_s": [0., 0., 0.], "angular_velocity_rad_s": [0., 0., 0.]},
            "material": {"mass_kg": float(i+1), "contact_friction": .2, "contact_restitution": .3,
                         "rolling_friction": 0., "spinning_friction": 0., "linear_damping": .01, "angular_damping": .02},
        })
    base = {
        "group_id": "test_group",
        "physics": {"objects": objects, "world": {"gravity_m_s2": [0., 0., -9.81]},
                    "backend": {"adapter_id": "generic_rigid"}, "fixture": {}},
        "text": {"caption": "Several objects move"},
        "visual": {"camera": {"position_m": [0., -4., 3.], "target_m": [0., 0., 1.],
                              "focal_length_mm": 40., "sensor_width_mm": 36., "clip_start_m": .01, "clip_end_m": 100.}},
    }

    def sample(name, target=None, axis=None, level=None):
        m = deepcopy(base)
        m["scene_id"] = name
        kind = "base" if target is None else "sweep"
        if target is not None:
            obj = m["physics"]["objects"][target]
            obj["material"][axis] *= {0: .5, 1: .75, 3: 1.25, 4: 1.5}[level]
            m["sweep"] = {"parameter": axis, "level_index": level, "value": obj["material"][axis],
                          "target_object_id": ids[target]}
        p = release / kind / "generic" / name
        p.mkdir(parents=True)
        position = np.broadcast_to(np.array([obj["initial_state"]["position_m"] for obj in objects])[None], (97, count, 3)).copy()
        position[1:, :, 0] += np.arange(1, 97)[:, None] * .001
        quaternion = np.zeros((97, count, 4))
        quaternion[..., 0] = 1
        # The release stores the objects in reverse order.
        np.savez(p/"trajectory.npz", object_ids=np.asarray(ids[::-1]), time_s=np.arange(97)/24,
                 position_m=position[:, ::-1], quaternion_wxyz=quaternion[:, ::-1],
                 linear_velocity_m_s=np.zeros((97, count, 3)), angular_velocity_rad_s=np.zeros((97, count, 3)),
                 contact_count=np.zeros((97, count), dtype=np.int32))
        (p/"video.mp4").write_bytes(b"not decoded here")
        (p/"metadata.json").write_text(json.dumps(m))
        d = {"scene_id": name, "path": p.relative_to(release).as_posix()}
        if target is not None:
            d.update(parameter=axis, level_index=level)
        return d
    group = {"group_id": "test_group", "family": "generic", "base": sample("base"), "targets": []}
    for target in range(target_count):
        group["targets"].append({"target_object_id": ids[target],
                                 "sweeps": [sample(f"s_{target}_{axis}_{level}", target, axis, level)
                                            for axis in SWEEP_AXES for level in (0, 1, 3, 4)]})
    (release/"sweep/group_manifest.json").write_text(json.dumps({"group_count": 1, "records": [group]}))
    return release


def test_every_object_axis_is_reordered_by_identity(tmp_path):
    path = tmp_path / "trajectory.npz"
    payload = {"object_ids": np.asarray(["c", "a", "b"]), "time_s": np.arange(97)/24,
               "contact_count": np.broadcast_to(np.array([3, 1, 2]), (97, 3)).copy()}
    for name in ("position_m", "linear_velocity_m_s", "angular_velocity_rad_s"):
        payload[name] = np.broadcast_to(np.array([[3., 4., 5.], [1., 2., 3.], [2., 3., 4.]]), (97, 3, 3)).copy()
    payload["quaternion_wxyz"] = np.broadcast_to(np.array([[0., 1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]]), (97, 3, 4)).copy()
    np.savez(path, **payload)
    got = adapter._trajectory(path, ["a", "b", "c"])
    for name in ("position_m", "linear_velocity_m_s", "angular_velocity_rad_s", "quaternion_wxyz", "contact_count"):
        np.testing.assert_array_equal(got[name], payload[name][:, [1, 2, 0]])
    np.testing.assert_array_equal(got["object_ids"], ["a", "b", "c"])


@pytest.mark.parametrize("count,targets", [(1, 1), (2, 1), (3, 3)])
def test_adaptation_for_one_two_and_three_objects(tmp_path, count, targets):
    write_release(tmp_path, count, targets)

    def first_frame(video, output):
        output.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", adapter.IMAGE_SIZE_PX, (80, 100, 120)).save(output)
    args = argparse.Namespace(dataset_root=tmp_path, release_root=[Path("release")], output_root=Path("derived"),
                              group_id=[], seed=11)
    with patch.object(adapter, "_extract_first_frame", side_effect=first_frame):
        summary = adapter.adapt(args)
    rows = [json.loads(line) for line in (tmp_path/"derived/manifest.jsonl").read_text().splitlines()]
    assert summary["sample_count"] == len(rows) == 1 + 12*targets
    assert sum(r["sweep"]["mode"] == "base" for r in rows) == 1
    assert len({r["split"] for r in rows}) == 1
    assert len({r["conditioning"]["first_frame"] for r in rows}) == 1
    ids = [f"object_{chr(97+i)}" for i in range(count)]
    for r in rows:
        assert [o["object_id"] for o in dynamic_objects(r)] == ids
        assert r["conditioning"]["text"] == "Several objects move."
    points = json.loads((tmp_path/"derived/point_trajectories/manifest.json").read_text())["records"]
    assert [p["sample_id"] for p in points] == [r["sample_id"] for r in rows]
    with np.load(tmp_path / points[0]["path"]) as payload:
        assert payload["points_world_m"].shape == (97, count, 2048, 3)
        assert payload["object_ids"].tolist() == ids
        # Surface points lie on the 0.1 m spheres around the trajectory positions.
        radius = np.linalg.norm(payload["points_world_m"][0, 0] - [-.4, 0., 1.], axis=-1)
        np.testing.assert_allclose(radius, .1, atol=1e-6)


def test_environment_points_sample_the_visible_floor():
    from visible_environment import _rasterize_triangle
    floor = adapter.SurfaceComponent("floor", np.array([[-5., -5., 0.], [5., -5., 0.], [5., 5., 0.], [-5., 5., 0.]]),
                                     np.array([[0, 1, 2], [0, 2, 3]]), .4, .2)
    camera = {"position_m": [0., -4., 3.], "target_m": [0., 0., 0.], "focal_length_mm": 40., "sensor_width_mm": 36.}
    camera_from_world, intrinsics = adapter.camera_matrices(camera, image_size_px=(64, 36))
    # The first-frame depth of the same floor, so that every pixel is visible static surface.
    depth = np.full((36, 64), np.inf)
    faces = np.full((36, 64), -1, np.int64)
    for index, triangle in enumerate(adapter._camera_points(floor.vertices_world_m[floor.faces], camera_from_world)):
        _rasterize_triangle(triangle, intrinsics, index, depth, faces)
    assert (faces >= 0).all()
    background = {"depth_m": depth, "foreground_mask": np.zeros((36, 64), bool)}
    environment = adapter.sample_environment([floor], camera_from_world, intrinsics, .01, 100.,
                                             np.random.default_rng(0), count=200, image_size_px=(64, 36),
                                             visual_background=background)
    rotation, translation = camera_from_world[:3, :3], camera_from_world[:3, 3]
    world = (environment["xyz_camera"] - translation) @ rotation
    assert world.shape == (200, 3) and np.abs(world[:, 2]).max() < 1e-9
    np.testing.assert_allclose(environment["normal_camera"] @ rotation, np.tile([0., 0., 1.], (200, 1)), atol=1e-9)
    assert (environment["friction"] == .4).all() and (environment["restitution"] == .2).all()
