"""Rigid motion of the surface points between frames and the object states it implies."""

from dataclasses import dataclass
import json

import numpy as np
import torch

from track_maps import project_camera_points


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


class RigidTrack:
    """Surface points of every object as rigid poses that can be sampled between frames."""

    def __init__(self, payload, motion):
        from scipy.spatial.transform import Rotation, Slerp
        self.source = payload
        self.motion = motion
        self.times = np.asarray(payload['time_s'], np.float64)
        self.xyz = np.asarray(payload['points_world_m'], np.float64)
        centers = self.xyz.mean(axis=2)
        local = self.xyz[0] - centers[0, :, None, :]
        # The camera is static.
        self.camera = np.asarray(payload['camera_from_world'], np.float64)
        if self.camera.ndim == 3:
            self.camera = self.camera[0]
        self.K = np.asarray(payload['camera_intrinsics'], np.float64)
        if self.K.ndim == 3:
            self.K = self.K[0]
        self.meta = json.loads(str(payload['metadata_json'].item()))
        rotations = []
        for o in range(self.xyz.shape[1]):
            Rs = []
            a = local[o]
            for t in range(len(self.times)):
                b = self.xyz[t, o] - centers[t, o]
                u, _, vh = np.linalg.svd(a.T @ b)
                correction = np.eye(3)
                correction[-1, -1] = np.linalg.det(vh.T @ u.T)
                Rs.append(vh.T @ correction @ u.T)
            rotations.append(np.stack(Rs))
        self.centers = np.asarray(motion['position_m'], np.float64)
        self.local = self.xyz[0] - self.centers[0, :, None, :]
        self.slerps = [Slerp(np.arange(len(self.times)), Rotation.from_matrix(r)) for r in rotations]

    def world(self, positions):
        positions = np.asarray(positions, np.float64)
        out = []
        for o, slerp in enumerate(self.slerps):
            rotations = slerp(positions).as_matrix()
            centers = np.stack([np.interp(positions, np.arange(len(self.times)), self.centers[:, o, k]) for k in range(3)], -1)
            out.append(np.einsum('tij,nj->tni', rotations, self.local[o]) + centers[:, None])
        result = np.stack(out, 1)
        # Integer positions keep the stored points exactly.
        integer = np.isclose(positions, np.rint(positions), rtol=0, atol=1e-10)
        result[integer] = self.xyz[np.rint(positions[integer]).astype(int)]
        return result

    def payload(self, positions):
        """A point trajectory sampled at fractional frame positions."""
        p = self.source
        positions = np.asarray(positions, np.float64)
        world = self.world(positions)
        camera = world @ self.camera[:3, :3].T + self.camera[:3, 3]
        xy, valid = project_camera_points(camera, self.K, p['image_size_px'],
                                          self.meta.get('clip_start_m', .03), self.meta.get('clip_end_m', 100.))
        integer = np.isclose(positions, np.rint(positions), rtol=0, atol=1e-10)
        indices = np.rint(positions[integer]).astype(int)
        camera[integer], xy[integer], valid[integer] = p['points_camera_m'][indices], p['tracks_xy_px'][indices], p['valid'][indices]
        return dict(p, time_s=np.interp(positions, np.arange(len(self.times)), self.times),
                    points_world_m=world, points_camera_m=camera, tracks_xy_px=xy,
                    depth_m=camera[..., 2], valid=valid, initial_points_camera_m=camera[0],
                    camera_from_world=self.camera, camera_intrinsics=self.K)


@dataclass
class Kinematics:
    velocity: torch.Tensor
    angular_velocity: torch.Tensor
    rotation: torch.Tensor
    point_velocity: torch.Tensor


def sample_kinematics(rigid, payload):
    """Object and point velocities and rotations at the timestamps of ``payload``.

    Linear and angular velocities are interpolated from the simulated center of
    mass states. Rotations are relative to the first frame of the video.
    """
    times = np.asarray(payload["time_s"], np.float64)
    positions = np.interp(times, rigid.times, np.arange(len(rigid.times)))
    objects = len(payload["object_ids"])

    def interpolate(field):
        source = np.asarray(rigid.motion[field], np.float64)
        return np.stack(
            [
                np.stack(
                    [np.interp(times, rigid.times, source[:, o, k]) for k in range(3)],
                    -1,
                )
                for o in range(objects)
            ],
            1,
        )

    center = interpolate("position_m")
    velocity = interpolate("linear_velocity_m_s")
    omega = interpolate("angular_velocity_rad_s")
    A = rigid.camera[:3, :3]
    point_world = np.asarray(payload["points_world_m"], np.float64)
    # The cross product is taken in the right-handed world frame.
    point_velocity = (
        velocity[:, :, None]
        + np.cross(omega[:, :, None], point_world - center[:, :, None])
    ) @ A.T
    rotation = np.stack([A @ s(positions).as_matrix() @ A.T for s in rigid.slerps], 1)
    values = (
        velocity @ A.T,
        omega @ (np.linalg.det(A) * A).T,
        rotation,
        point_velocity,
    )
    return Kinematics(
        *(torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32)) for v in values)
    )
