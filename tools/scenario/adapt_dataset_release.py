#!/usr/bin/env python3
"""Adapt SCENARIO-Data releases of one to three objects into training samples.

For every sweep group (a base video and its one-factor sweeps) the adapter
writes one shared first frame, and for every video one training record and the
trajectories of 2,048 surface points per object. Surface points are sampled on
the collision proxies that the simulator used.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
import trimesh

from track_maps import POINT_COUNT, project_camera_points
from visible_environment import sample_visible_triangles


ENVIRONMENT_POINT_COUNT = 8192
IMAGE_SIZE_PX = (1280, 720)


@dataclass(frozen=True)
class SurfaceComponent:
    component_id: str
    vertices_world_m: np.ndarray
    faces: np.ndarray
    friction: float
    restitution: float


@dataclass(frozen=True)
class ReleaseSample:
    metadata: dict[str, Any]
    artifacts: dict[str, Path]
    trajectory: dict[str, np.ndarray]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="SCENARIO-Data checkout; every written path is relative to it.",
    )
    parser.add_argument(
        "--release-root",
        type=Path,
        action="append",
        help="Release directory relative to --dataset-root; repeat to mix releases. Default: outputs/one_object.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("datasets/one_object"),
        help="Output directory, relative to --dataset-root.",
    )
    parser.add_argument("--group-id", action="append", default=[])
    parser.add_argument("--seed", type=int, default=20260829)
    return parser.parse_args()


def stable_seed(name: str, seed: int) -> int:
    digest = hashlib.sha256(f"{name}:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def split_for_group(group_id: str) -> str:
    bucket = int(hashlib.sha256(group_id.encode("utf-8")).hexdigest()[:8], 16) % 1000
    if bucket < 900:
        return "train"
    if bucket < 950:
        return "validation"
    return "test"


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def quaternion_matrix_wxyz(quaternion: Any) -> np.ndarray:
    value = np.asarray(quaternion, dtype=np.float64)
    w, x, y, z = value / np.linalg.norm(value)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quaternion_matrix_xyzw(quaternion: Any) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64)
    return quaternion_matrix_wxyz([w, x, y, z])


def euler_xyz_matrix_degrees(euler: Any) -> np.ndarray:
    x, y, z = np.deg2rad(np.asarray(euler, dtype=np.float64))
    cx, sx = math.cos(x), math.sin(x)
    cy, sy = math.cos(y), math.sin(y)
    cz, sz = math.cos(z), math.sin(z)
    rx = np.asarray([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    ry = np.asarray([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rz = np.asarray([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def camera_matrices(camera: dict[str, Any], image_size_px: tuple[int, int] = IMAGE_SIZE_PX) -> tuple[np.ndarray, np.ndarray]:
    position = np.asarray(camera["position_m"], dtype=np.float64)
    target = np.asarray(camera["target_m"], dtype=np.float64)
    forward = target - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.asarray([0.0, 0.0, 1.0], dtype=np.float64))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    world_to_camera_rotation = np.stack((right, up, forward), axis=0)
    camera_from_world = np.eye(4, dtype=np.float64)
    camera_from_world[:3, :3] = world_to_camera_rotation
    camera_from_world[:3, 3] = -world_to_camera_rotation @ position

    width, height = image_size_px
    focal = float(camera["focal_length_mm"]) / float(camera["sensor_width_mm"]) * width
    intrinsics = np.asarray(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return camera_from_world, intrinsics


def _apply_transform(points: np.ndarray, rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    return np.einsum("ij,nj->ni", rotation, points, optimize=True) + translation


def _mesh_arrays(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(mesh.faces, dtype=np.int64)


def _primitive_mesh(record: dict[str, Any]) -> trimesh.Trimesh | None:
    spec = _primitive_spec(record)
    if spec is None:
        return None
    shape, dimensions = spec
    if shape == "box":
        return trimesh.creation.box(extents=dimensions)
    if shape == "sphere":
        (radius,) = dimensions
        return trimesh.creation.icosphere(subdivisions=3, radius=radius)
    radius, height = dimensions
    return trimesh.creation.cylinder(radius=radius, height=height, sections=48)


def _primitive_spec(record: dict[str, Any]) -> tuple[str, tuple[float, ...]] | None:
    shape = str(record.get("primitive", record.get("shape", record.get("type", "")))).lower()
    if shape in {"box", "cuboid"}:
        if "half_extents_m" in record:
            extents = 2.0 * np.asarray(record["half_extents_m"], dtype=np.float64)
        elif "size_m" in record:
            extents = np.asarray(record["size_m"], dtype=np.float64)
        else:
            return None
        return "box", tuple(float(value) for value in extents)
    if shape == "sphere":
        if "radius_m" in record:
            radius = float(record["radius_m"])
        elif "size_m" in record:
            radius = float(record["size_m"][0]) * 0.5
        else:
            return None
        return ("sphere", (radius,)) if radius > 0.0 else None
    if shape == "cylinder":
        if "radius_m" in record:
            radius = float(record["radius_m"])
            height = float(record.get("length_m", record.get("height_m", 0.0)))
        elif "size_m" in record:
            size = np.asarray(record["size_m"], dtype=np.float64)
            radius = float(max(size[0], size[1]) * 0.5)
            height = float(size[2])
        else:
            return None
        return ("cylinder", (radius, height)) if radius > 0.0 and height > 0.0 else None
    return None


def _analytic_surface_area(record: dict[str, Any]) -> float:
    shape, dimensions = _primitive_spec(record)
    if shape == "box":
        x, y, z = dimensions
        return 2.0 * (x * y + x * z + y * z)
    if shape == "sphere":
        (radius,) = dimensions
        return 4.0 * math.pi * radius * radius
    radius, height = dimensions
    return 2.0 * math.pi * radius * (height + radius)


def _sample_analytic_primitive(
    record: dict[str, Any],
    count: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    shape, dimensions = _primitive_spec(record)
    if shape == "sphere":
        (radius,) = dimensions
        z = rng.uniform(-1.0, 1.0, size=count)
        angle = rng.uniform(0.0, 2.0 * math.pi, size=count)
        radial = np.sqrt(np.maximum(0.0, 1.0 - z * z))
        normals = np.column_stack((radial * np.cos(angle), radial * np.sin(angle), z))
        return radius * normals, normals
    if shape == "box":
        x, y, z = dimensions
        pair_areas = np.asarray([y * z, y * z, x * z, x * z, x * y, x * y])
        faces = rng.choice(6, size=count, p=pair_areas / pair_areas.sum())
        points = rng.uniform(-0.5, 0.5, size=(count, 3)) * np.asarray([x, y, z])
        normals = np.zeros((count, 3), dtype=np.float64)
        for face, (axis, sign) in enumerate(((0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1))):
            selected = faces == face
            points[selected, axis] = sign * dimensions[axis] * 0.5
            normals[selected, axis] = sign
        return points, normals

    radius, height = dimensions
    lateral_area = 2.0 * math.pi * radius * height
    cap_area = math.pi * radius * radius
    regions = rng.choice(
        3,
        size=count,
        p=np.asarray([lateral_area, cap_area, cap_area]) / (lateral_area + 2.0 * cap_area),
    )
    angle = rng.uniform(0.0, 2.0 * math.pi, size=count)
    cos_angle = np.cos(angle)
    sin_angle = np.sin(angle)
    points = np.zeros((count, 3), dtype=np.float64)
    normals = np.zeros((count, 3), dtype=np.float64)
    lateral = regions == 0
    points[lateral, 0] = radius * cos_angle[lateral]
    points[lateral, 1] = radius * sin_angle[lateral]
    points[lateral, 2] = rng.uniform(-height * 0.5, height * 0.5, size=int(lateral.sum()))
    normals[lateral, 0] = cos_angle[lateral]
    normals[lateral, 1] = sin_angle[lateral]
    for region, sign in ((1, -1.0), (2, 1.0)):
        selected = regions == region
        radial = radius * np.sqrt(rng.random(int(selected.sum())))
        points[selected, 0] = radial * cos_angle[selected]
        points[selected, 1] = radial * sin_angle[selected]
        points[selected, 2] = sign * height * 0.5
        normals[selected, 2] = sign
    return points, normals


def _allocate_counts(areas: np.ndarray, total: int, minimum: int = 0) -> np.ndarray:
    minimum = min(minimum, total // len(areas))
    remaining = total - minimum * len(areas)
    raw = areas / areas.sum() * remaining
    counts = np.floor(raw).astype(np.int64) + minimum
    remainder = total - int(counts.sum())
    if remainder:
        order = np.argsort(-(raw - np.floor(raw)), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def sample_dynamic_proxy(proxy: dict[str, Any], rng: np.random.Generator, count: int = POINT_COUNT) -> np.ndarray:
    """Area-weighted surface points on the analytic components of a collision proxy."""
    records = list(proxy.get("colliders", [])) if str(proxy.get("type", "")) == "compound" else [proxy]
    areas = np.asarray([_analytic_surface_area(record) for record in records], dtype=np.float64)
    counts = _allocate_counts(areas, count, minimum=1)
    points: list[np.ndarray] = []
    for record, component_count in zip(records, counts, strict=True):
        rotation = euler_xyz_matrix_degrees(record.get("rotation_euler_degrees", [0.0, 0.0, 0.0]))
        translation = np.asarray(record.get("position_m", [0.0, 0.0, 0.0]), dtype=np.float64)
        sampled_points, _ = _sample_analytic_primitive(record, int(component_count), rng)
        points.append(_apply_transform(sampled_points, rotation, translation))
    return np.concatenate(points, axis=0)


def _fixture_material(fixture: dict[str, Any], component_kind: str) -> tuple[float, float]:
    physical = fixture.get("physical", {})
    candidates: list[dict[str, Any]] = []
    if component_kind == "static_prop":
        candidates.append(physical.get("static_dynamics", {}).get("static_prop", {}))
    elif component_kind == "mesh":
        candidates.append(physical.get("fixture", {}).get("mesh_material", {}))
    else:
        candidates.append(physical.get("fixture", {}).get("analytic_material", {}))
    candidates.extend(
        [
            physical.get("fixture", {}).get("material", {}),
            physical.get("support_dynamics", {}),
            physical.get("support", {}).get("dynamics", {}),
            physical.get("static_dynamics", {}).get("support", {}),
            physical.get("static_dynamics", {}).get("static_prop", {}),
            physical.get("static_dynamics", {}).get("ground", {}),
        ]
    )
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        friction = candidate.get("contact_friction", candidate.get("lateral_friction"))
        restitution = candidate.get("contact_restitution", candidate.get("restitution"))
        if friction is not None and restitution is not None:
            return float(friction), float(restitution)


def implicit_environment_components(
    metadata: dict[str, Any],
    fixture: dict[str, Any],
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray,
    image_size_px: tuple[int, int] = IMAGE_SIZE_PX,
) -> list[SurfaceComponent]:
    """Static collision geometry that a backend adds but its fixture does not list.

    The asset-proxy backend simulates an infinite ground plane at world z=0,
    and the fixture stores only its material. The plane is cut to the footprint
    of the camera frustum, since environment points come from visible pixels.
    """
    adapter_id = str(
        metadata.get("physics", {}).get("backend", {}).get("adapter_id", "")
    )
    if adapter_id != "asset_proxy":
        return []
    ground = fixture["physical"]["static_dynamics"]["ground"]
    friction = ground.get("contact_friction", ground.get("lateral_friction"))
    restitution = ground.get("contact_restitution", ground.get("restitution"))

    transform = np.asarray(camera_from_world, dtype=np.float64)
    intrinsics = np.asarray(intrinsics, dtype=np.float64)
    rotation = transform[:3, :3]
    camera_origin_world = -rotation.T @ transform[:3, 3]
    width, height = image_size_px
    image_corners = (
        (0.0, 0.0),
        (float(width - 1), 0.0),
        (float(width - 1), float(height - 1)),
        (0.0, float(height - 1)),
    )
    vertices: list[np.ndarray] = []
    for pixel_x, pixel_y in image_corners:
        ray_camera = np.asarray(
            [
                (pixel_x - intrinsics[0, 2]) / intrinsics[0, 0],
                -(pixel_y - intrinsics[1, 2]) / intrinsics[1, 1],
                1.0,
            ],
            dtype=np.float64,
        )
        ray_world = rotation.T @ ray_camera
        distance = -float(camera_origin_world[2]) / float(ray_world[2])
        vertex = camera_origin_world + distance * ray_world
        vertex[2] = 0.0
        vertices.append(vertex)
    vertex_array = np.stack(vertices)
    faces = np.asarray([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    first_triangle = vertex_array[faces[0]]
    normal = np.cross(
        first_triangle[1] - first_triangle[0],
        first_triangle[2] - first_triangle[0],
    )
    if float(normal[2]) < 0.0:
        faces = faces[:, [0, 2, 1]]
    return [
        SurfaceComponent(
            "implicit/environment_floor",
            vertex_array,
            faces,
            float(friction),
            float(restitution),
        )
    ]


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    loaded = trimesh.load(path, force=None, process=False)
    if isinstance(loaded, trimesh.Scene):
        # Apply the scene-graph transforms of every instance.
        loaded = loaded.to_mesh()
    return loaded


def fixture_components(fixture: dict[str, Any], release_root: Path) -> list[SurfaceComponent]:
    components: list[SurfaceComponent] = []
    mesh_geometry: dict[Path, tuple[np.ndarray, np.ndarray]] = {}
    seen_mesh_bindings: set[
        tuple[
            str,
            tuple[float, ...],
            tuple[float, ...],
            tuple[float, ...],
        ]
    ] = set()

    physical = fixture.get("physical", {})
    prop_binding = physical.get("static_prop_binding")
    prop_record = physical.get("static_prop_record")
    if prop_binding is not None:
        colliders = prop_record.get("proxy", {}).get("colliders", [])
        parent_position = np.asarray(prop_binding["position_m"], dtype=np.float64)
        parent_rotation = euler_xyz_matrix_degrees([0.0, 0.0, float(prop_binding["yaw_degrees"])])
        friction, restitution = _fixture_material(fixture, "static_prop")
        for index, collider in enumerate(colliders):
            vertices, faces = _mesh_arrays(_primitive_mesh(collider))
            local_rotation = euler_xyz_matrix_degrees(
                collider.get("rotation_euler_degrees", [0.0, 0.0, 0.0])
            )
            local_position = np.asarray(collider.get("position_m", [0.0, 0.0, 0.0]), dtype=np.float64)
            local_vertices = _apply_transform(vertices, local_rotation, local_position)
            components.append(
                SurfaceComponent(
                    f"physical/static_prop/{collider.get('id', index)}",
                    _apply_transform(local_vertices, parent_rotation, parent_position),
                    faces,
                    friction,
                    restitution,
                )
            )

    def walk(node: Any, context: dict[str, Any], tokens: tuple[str, ...]) -> None:
        if isinstance(node, list):
            for index, item in enumerate(node):
                walk(item, context, (*tokens, str(index)))
            return
        if not isinstance(node, dict):
            return
        current = dict(context)
        if "base_position_m" in node:
            current["position"] = node["base_position_m"]
        elif "position_m" in node:
            current["position"] = node["position_m"]
        if "base_orientation_quaternion_xyzw" in node:
            current["quaternion"] = node["base_orientation_quaternion_xyzw"]
            current.pop("euler", None)
        elif "orientation_quaternion_xyzw" in node:
            current["quaternion"] = node["orientation_quaternion_xyzw"]
            current.pop("euler", None)
        elif "rotation_euler_degrees" in node:
            current["euler"] = node["rotation_euler_degrees"]
            current.pop("quaternion", None)
        if "mesh_scale" in node:
            current["scale"] = node["mesh_scale"]
        elif "scale" in node and isinstance(node["scale"], list):
            current["scale"] = node["scale"]

        # A collider hidden from the renderer can still support objects.
        if node.get("collision_enabled") is False:
            return
        primitive = _primitive_mesh(node)
        if primitive is not None:
            vertices, faces = _mesh_arrays(primitive)
            rotation = (
                quaternion_matrix_xyzw(current["quaternion"])
                if "quaternion" in current
                else euler_xyz_matrix_degrees(current.get("euler", [0.0, 0.0, 0.0]))
            )
            position = np.asarray(current.get("position", [0.0, 0.0, 0.0]), dtype=np.float64)
            friction, restitution = _fixture_material(fixture, "analytic")
            components.append(
                SurfaceComponent(
                    "/".join(tokens) or f"analytic_{len(components)}",
                    _apply_transform(vertices, rotation, position),
                    faces,
                    friction,
                    restitution,
                )
            )
            return

        mesh_value = node.get("path")
        if isinstance(mesh_value, str) and Path(mesh_value).suffix.lower() in {".obj", ".ply", ".stl"}:
            relative = Path(mesh_value)
            path = (release_root / "base" / relative).resolve()
            position = tuple(float(value) for value in current.get("position", [0.0, 0.0, 0.0]))
            scale = tuple(float(value) for value in current.get("scale", [1.0, 1.0, 1.0]))
            rotation = (
                quaternion_matrix_xyzw(current["quaternion"])
                if "quaternion" in current
                else euler_xyz_matrix_degrees(current.get("euler", [0.0, 0.0, 0.0]))
            )
            if path not in mesh_geometry:
                mesh_geometry[path] = _mesh_arrays(_load_trimesh(path))
            binding = (
                str(relative),
                position,
                scale,
                tuple(float(value) for value in rotation.reshape(-1)),
            )
            if binding not in seen_mesh_bindings:
                seen_mesh_bindings.add(binding)
                vertices, faces = mesh_geometry[path]
                vertices = vertices * np.asarray(scale, dtype=np.float64)
                friction, restitution = _fixture_material(fixture, "mesh")
                components.append(
                    SurfaceComponent(
                        "/".join(tokens),
                        _apply_transform(vertices, rotation, np.asarray(position)),
                        faces,
                        friction,
                        restitution,
                    )
                )
            return

        for key, value in node.items():
            if key in {"static_prop_binding", "static_prop_record"}:
                continue
            walk(value, current, (*tokens, str(key)))

    walk(physical, {}, ("physical",))
    return components


def _camera_points(points_world_m: np.ndarray, camera_from_world: np.ndarray) -> np.ndarray:
    return np.einsum(
        "ij,...j->...i",
        camera_from_world[:3, :3],
        points_world_m,
        optimize=True,
    ) + camera_from_world[:3, 3]


def sample_environment(
    components: list[SurfaceComponent],
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray,
    clip_start_m: float,
    clip_end_m: float,
    rng: np.random.Generator,
    count: int = ENVIRONMENT_POINT_COUNT,
    image_size_px: tuple[int, int] = IMAGE_SIZE_PX,
    *,
    visual_background: dict,
) -> dict[str, np.ndarray]:
    """Environment points with normals and materials, in camera coordinates."""
    triangles = np.concatenate([c.vertices_world_m[c.faces] for c in components])
    parts = np.concatenate([np.full(len(c.faces), i, np.int64) for i, c in enumerate(components)])
    ids, bary = sample_visible_triangles(
        _camera_points(triangles, camera_from_world), intrinsics, image_size_px, count, rng,
        near=clip_start_m, far=clip_end_m, face_groups=parts, visual_background=visual_background,
    )
    selected_part_ids = parts[ids]
    world = np.einsum("ni,nij->nj", bary, triangles[ids])
    selected_triangles = triangles[ids]
    normals_world = np.cross(selected_triangles[:, 1] - selected_triangles[:, 0],
                             selected_triangles[:, 2] - selected_triangles[:, 0])
    normals_world /= np.linalg.norm(normals_world, axis=1, keepdims=True)
    return {
        "xyz_camera": _camera_points(world, camera_from_world),
        # Rotate normals from world coordinates; a cross product in the
        # left-handed camera frame would flip them.
        "normal_camera": normals_world @ camera_from_world[:3, :3].T,
        "friction": np.asarray([c.friction for c in components])[selected_part_ids, None],
        "restitution": np.asarray([c.restitution for c in components])[selected_part_ids, None],
    }


def _find_object(metadata: dict[str, Any], object_id: str) -> dict[str, Any]:
    return next(item for item in metadata["physics"]["objects"] if str(item.get("object_id")) == object_id)


def _release_object_ids(metadata: dict[str, Any]) -> list[str]:
    return sorted(obj["object_id"] for obj in metadata["physics"]["objects"])


def _trajectory(path: Path, object_ids: list[str]) -> dict[str, np.ndarray]:
    payload = _load_npz(path)
    stored_ids = [str(value) for value in np.asarray(payload["object_ids"]).reshape(-1)]
    order = [stored_ids.index(oid) for oid in object_ids]
    # Reorder all object-axis arrays together, before any geometric conversion.
    for key in ("position_m", "quaternion_wxyz", "linear_velocity_m_s", "angular_velocity_rad_s", "contact_count"):
        payload[key] = np.asarray(payload[key])[:, order]
    payload["object_ids"] = np.asarray(object_ids)
    return payload


def build_point_trajectory_payload(
    trajectory: dict[str, np.ndarray],
    local_points_m: np.ndarray,
    camera_from_world: np.ndarray,
    intrinsics: np.ndarray,
    camera: dict[str, Any],
) -> dict[str, np.ndarray]:
    time_s = np.asarray(trajectory["time_s"], dtype=np.float64)
    object_ids = np.asarray(trajectory["object_ids"])
    position = np.asarray(trajectory["position_m"], dtype=np.float64)
    quaternion = np.asarray(trajectory["quaternion_wxyz"], dtype=np.float64)
    frame_count, object_count, _ = position.shape
    rotations = np.empty((frame_count, object_count, 3, 3), dtype=np.float64)
    for frame in range(frame_count):
        for object_index in range(object_count):
            rotations[frame, object_index] = quaternion_matrix_wxyz(quaternion[frame, object_index])
    points_world = np.einsum("toij,onj->toni", rotations, local_points_m, optimize=True) + position[:, :, None, :]
    points_camera = _camera_points(points_world, camera_from_world)
    clip_start = float(camera["clip_start_m"])
    clip_end = float(camera["clip_end_m"])
    metadata = {"clip_start_m": clip_start, "clip_end_m": clip_end}
    serialized_points_camera = points_camera.astype(np.float32)
    serialized_intrinsics = intrinsics.astype(np.float32)
    serialized_tracks, valid = project_camera_points(
        serialized_points_camera,
        serialized_intrinsics,
        IMAGE_SIZE_PX,
        clip_start,
        clip_end,
    )
    return {
        "time_s": time_s.astype(np.float32),
        "object_ids": object_ids,
        "points_world_m": points_world.astype(np.float32),
        "points_camera_m": serialized_points_camera,
        "tracks_xy_px": serialized_tracks.astype(np.float32),
        "depth_m": serialized_points_camera[..., 2],
        "valid": valid,
        "initial_points_camera_m": serialized_points_camera[0],
        "camera_from_world": camera_from_world.astype(np.float32),
        "camera_intrinsics": serialized_intrinsics,
        "image_size_px": np.asarray(IMAGE_SIZE_PX, dtype=np.int32),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True)),
    }


def _extract_first_frame(video: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-frames:v", "1", str(output)], check=True)
    with Image.open(output) as image:
        converted = image.convert("RGB") if image.mode != "RGB" else None
    if converted is not None:
        converted.save(output)


def _artifact_paths(sample_root: Path) -> dict[str, Path]:
    return {
        "video": sample_root / "video.mp4",
        "trajectory": sample_root / "trajectory.npz",
        "metadata": sample_root / "metadata.json",
    }


def _relative(dataset_root: Path, path: Path) -> str:
    return path.resolve().relative_to(dataset_root).as_posix()


def _training_prompt(metadata: dict[str, Any]) -> str:
    caption = str(metadata.get("text", {}).get("caption", "")).strip()
    if caption[-1] not in ".!?":
        caption += "."
    return caption


def _physics_condition(metadata: dict[str, Any], object_id: str, camera_from_world: np.ndarray) -> dict[str, Any]:
    obj = _find_object(metadata, object_id)
    material = obj["material"]
    world_to_camera = camera_from_world[:3, :3]
    object_to_world = quaternion_matrix_wxyz(obj["initial_state"]["quaternion_wxyz"])
    object_to_camera = world_to_camera @ object_to_world
    inertia_camera = object_to_camera @ np.diag(np.asarray(obj["inertia_diagonal_kg_m2"], dtype=np.float64)) @ object_to_camera.T
    gravity = world_to_camera @ np.asarray(metadata["physics"]["world"]["gravity_m_s2"], dtype=np.float64)
    return {
        "object": {
            "object_id": object_id,
            "mass_kg": float(material["mass_kg"]),
            "inertia_tensor_camera_kg_m2": inertia_camera.tolist(),
            "friction": float(material["contact_friction"]),
            "restitution": float(material["contact_restitution"]),
            "rolling_friction": float(material["rolling_friction"]),
            "spinning_friction": float(material["spinning_friction"]),
            "linear_damping": float(material["linear_damping"]),
            "angular_damping": float(material["angular_damping"]),
        },
        "world": {"gravity_camera_m_s2": gravity.tolist()},
    }


def _group_sample_descriptors(
    group: dict[str, Any],
) -> list[tuple[dict[str, Any], bool]]:
    result = [(group["base"], True)]
    for target in group["targets"]:
        target_object_id = target["target_object_id"]
        result += [({**descriptor, "target_object_id": target_object_id}, False)
                   for descriptor in target["sweeps"]]
    return result


def _load_release_sample(release_root: Path, descriptor: dict[str, Any]) -> ReleaseSample:
    sample_root = (release_root / str(descriptor["path"])).resolve()
    metadata = _json(sample_root / "metadata.json")
    artifacts = _artifact_paths(sample_root)
    return ReleaseSample(
        metadata=metadata,
        artifacts=artifacts,
        trajectory=_trajectory(artifacts["trajectory"], _release_object_ids(metadata)),
    )


def load_fixture(release_root: Path, metadata: dict[str, Any]) -> tuple[dict[str, Any], list[SurfaceComponent]]:
    """The static fixture of a scene and its collision surfaces."""
    fixture = _json(release_root / "base" / "fixtures" / f"{metadata['physics']['fixture']['sha256']}.json")
    return fixture, fixture_components(fixture, release_root)


def _training_record(
    *,
    dataset_root: Path,
    release_root: Path,
    group: dict[str, Any],
    object_ids: list[str],
    sample: ReleaseSample,
    first_frame_path: Path,
    camera_from_world: np.ndarray,
) -> dict[str, Any]:
    metadata = sample.metadata
    per_object = [_physics_condition(metadata, oid, camera_from_world) for oid in object_ids]
    physics = {
        "objects": [item["object"] for item in per_object],
        "world": per_object[0]["world"],
    }
    return {
        "sample_id": str(metadata["scene_id"]),
        "base_scene_id": str(group["group_id"]),
        "split": split_for_group(str(group["group_id"])),
        "conditioning": {
            "first_frame": _relative(dataset_root, first_frame_path),
            "text": _training_prompt(metadata),
            "physics": physics,
        },
        "target": {
            "video": _relative(dataset_root, sample.artifacts["video"]),
            "metadata": _relative(dataset_root, sample.artifacts["metadata"]),
            "trajectory": _relative(dataset_root, sample.artifacts["trajectory"]),
        },
        "release_root": _relative(dataset_root, release_root),
        "sweep": {"mode": "base" if metadata.get("sweep") is None else "one_factor"},
    }


def write_manifests(
    dataset_root: Path,
    output_root: Path,
    training_records: list[dict[str, Any]],
    point_records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write the training records and the point trajectory index of the adapted dataset."""
    manifest_path = output_root / "manifest.jsonl"
    point_manifest_path = output_root / "point_trajectories" / "manifest.json"
    point_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        "".join(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n" for record in training_records),
        encoding="utf-8",
    )
    point_manifest_path.write_text(json.dumps({"records": point_records}, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest": _relative(dataset_root, manifest_path),
        "group_count": len({record["base_scene_id"] for record in training_records}),
        "sample_count": len(training_records),
    }


def adapt_group(dataset_root, output_root, release_root, group, seed):
    """Write the first frame and point trajectories of one group and return its records."""
    group_id = str(group["group_id"])
    descriptors = _group_sample_descriptors(group)
    base_sample = _load_release_sample(release_root, descriptors[0][0])
    base_metadata = base_sample.metadata
    object_ids = _release_object_ids(base_metadata)
    camera = base_metadata["visual"]["camera"]
    camera_from_world, intrinsics = camera_matrices(camera)
    group_rng = np.random.default_rng(stable_seed(group_id, seed))
    local_points = np.stack([
        sample_dynamic_proxy(_find_object(base_metadata, oid)["collision_proxy"], group_rng)
        for oid in object_ids
    ])
    first_frame_path = output_root / "first_frames" / f"{group_id}.png"
    _extract_first_frame(base_sample.artifacts["video"], first_frame_path)
    training_records, point_records = [], []
    for descriptor, is_base in descriptors:
        sample = base_sample if is_base else _load_release_sample(release_root, descriptor)
        point_path = output_root / "point_trajectories" / str(descriptor["scene_id"]) / "point_trajectory.npz"
        point_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(point_path, **build_point_trajectory_payload(
            sample.trajectory, local_points, camera_from_world, intrinsics, camera,
        ))
        training_records.append(_training_record(
            dataset_root=dataset_root,
            release_root=release_root,
            group=group,
            object_ids=object_ids,
            sample=sample,
            first_frame_path=first_frame_path,
            camera_from_world=camera_from_world,
        ))
        point_records.append({
            "sample_id": str(sample.metadata["scene_id"]),
            "path": _relative(dataset_root, point_path),
        })
    return training_records, point_records


def release_work(dataset_root: Path, release_roots: list[Path], group_ids: list[str]):
    """Groups of every release, optionally restricted to ``group_ids``."""
    work = []
    for requested in release_roots:
        release_root = (dataset_root / requested).resolve()
        for group in _json(release_root / "sweep" / "group_manifest.json")["records"]:
            if not group_ids or group["group_id"] in group_ids:
                work.append((release_root, group))
    return work


def adapt(args: argparse.Namespace) -> dict[str, Any]:
    dataset_root = args.dataset_root.resolve()
    output_root = (dataset_root / args.output_root).resolve()
    work = release_work(dataset_root, args.release_root or [Path("outputs/one_object")], args.group_id)
    training_records: list[dict[str, Any]] = []
    point_records: list[dict[str, Any]] = []
    for group_index, (release_root, group) in enumerate(work, 1):
        records, points = adapt_group(dataset_root, output_root, release_root, group, args.seed)
        training_records += records
        point_records += points
        print(f"adapt {group_index}/{len(work)} {group['group_id']}", flush=True)
    return write_manifests(dataset_root, output_root, training_records, point_records)


def main() -> None:
    summary = adapt(parse_args())
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
