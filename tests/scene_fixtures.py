"""Small synthetic scenes shared by the tests."""
import json

import numpy as np

from track_maps import project_camera_points


def point_payload(objects=1, frames=5):
    """Objects moving left to right in front of a wall at depth 4, on an 8 x 8 image."""
    world = np.zeros((frames, objects, 2048, 3), dtype=np.float64)
    world[..., 2] = 2.
    for slot in range(objects):
        world[:, slot, :, 0] = np.linspace(-1, 1, frames)[:, None]
        world[:, slot, :, 1] = -.75 * slot
    # Camera rows are right/up/forward, left-handed relative to the world.
    camera = np.diag([1., -1., 1., 1.])
    xyz = np.einsum('ij,tonj->toni', camera[:3, :3], world) + camera[:3, 3]
    K = np.array([[4., 0, 4], [0, 4., 4], [0, 0, 1]])
    xy, valid = project_camera_points(xyz, K, (8, 8), .03, 100.)
    ids = [f'object_{i}' for i in range(objects)]
    payload = dict(time_s=np.arange(frames)/24, object_ids=np.array(ids),
                   points_world_m=world, points_camera_m=xyz, tracks_xy_px=xy,
                   depth_m=xyz[..., 2], valid=valid, initial_points_camera_m=xyz[0].copy(),
                   camera_from_world=camera, camera_intrinsics=K, image_size_px=np.array([8, 8]),
                   metadata_json=np.array(json.dumps({'object_ids': ids, 'clip_start_m': .03, 'clip_end_m': 100.})))
    depth = np.full((8, 8), 4., dtype=np.float32)
    foreground = np.zeros((8, 8), dtype=bool)
    foreground[4, 2] = True
    background = dict(depth_m=depth, foreground_mask=foreground, image_size_px=np.array([8, 8]))
    return payload, background


def motion(payload):
    """Simulated states that match ``point_payload``: constant velocity, no rotation."""
    frames, objects = payload['points_world_m'].shape[:2]
    position = payload['points_world_m'].mean(axis=2)
    velocity = np.zeros((frames, objects, 3))
    velocity[..., 0] = 2 / (frames - 1) * 24
    return dict(position_m=position, linear_velocity_m_s=velocity,
                angular_velocity_rad_s=np.zeros((frames, objects, 3)))


def object_record(index):
    return {
        "object_id": f"object_{chr(97 + index)}", "mass_kg": 1.0 + index,
        "inertia_tensor_camera_kg_m2": (np.eye(3) * (index + 1) / 100).tolist(),
        "friction": .2, "restitution": .3, "rolling_friction": 0.,
        "spinning_friction": 0., "linear_damping": .01, "angular_damping": .02,
    }


def record(count, split="train", mode="base"):
    physics = {"objects": [object_record(i) for i in range(count)],
               "world": {"gravity_camera_m_s2": [0., -9.81, 0.]}}
    return {
        "sample_id": f"sample_{count}", "base_scene_id": f"group_{count}", "split": split,
        "conditioning": {"first_frame": "first.png", "text": "Objects move.", "physics": physics},
        "target": {"video": "video.mp4", "metadata": "metadata.json", "trajectory": "trajectory.npz"},
        "sweep": {"mode": mode},
    }


def relation_inputs(objects=2, contact=True, visible=True):
    """Five frames with one visible point per object, each in its own grid cell."""
    import torch
    from local_relation_attention import RelationInputs
    from rigid_motion import Kinematics
    frames = 5
    groups = torch.arange(frames * objects)
    slots = groups % objects
    cells = (groups // objects * 3 + slots) * 4 + slots
    ids = groups + 1
    edges = torch.ones(frames * objects, 8, 15) * 0.1
    weights = torch.ones(frames * objects, 8) if contact else torch.zeros(frames * objects, 8)
    return RelationInputs(
        edges,
        weights,
        groups,
        torch.ones(frames * objects) if contact else torch.zeros(frames * objects),
        ids if visible else ids[:0],
        groups if visible else groups[:0],
        cells if visible else cells[:0],
        torch.ones(len(groups)) if visible else torch.empty(0),
        frames,
        objects,
        (2, 2),
        kinematics=Kinematics(
            torch.ones(frames, objects, 3) * 0.1,
            torch.zeros(frames, objects, 3),
            torch.eye(3).expand(frames, objects, 3, 3).clone(),
            torch.ones(frames, objects, 1, 3) * 0.1,
        ),
        object_edges=torch.empty(0, 8, 9),
        object_weights=torch.empty(0, 8),
        object_groups=torch.empty(0, dtype=torch.long),
        object_targets=torch.empty(0, 8, dtype=torch.long),
        object_queries=torch.zeros(len(groups) if visible else 0, dtype=torch.long),
        visible_velocity=torch.ones(len(groups) if visible else 0, 3) * 0.1,
    )
