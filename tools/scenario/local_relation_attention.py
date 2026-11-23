"""Trajectory-anchored local relation attention (Sec. 3.2).

Every surface point queries its nearest environment points and the nearest
surface points of the other objects. The neighbor search runs on the CPU. The
environment branch, the object branch and the fusion network turn the
neighborhoods into point interaction features, which are averaged into the
interaction maps over the visible points of every object.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.utils.checkpoint import checkpoint

from object_encoder import GLOBAL_FEATURES, OBJECT_FEATURES
from rigid_motion import Kinematics, load_npz
from track_maps import MAX_OBJECTS, visible_splats

NEIGHBORS = 8
HIDDEN = 512
HEADS = 4
FEATURES = OBJECT_FEATURES
CHANNELS = MAX_OBJECTS * FEATURES
ENVIRONMENT_EDGE = 15
OBJECT_EDGE = 9
ENVIRONMENT_KEYS = (
    "environment_xyz_camera_m",
    "environment_normal_camera",
    "environment_friction",
    "environment_restitution",
)


def relation_config(*, radius_m=0.15, drop_probability=0.5, max_drop_fraction=0.1):
    """Neighbor radius and the environment point dropout used in training."""
    return dict(
        radius_m=float(radius_m),
        drop_probability=float(drop_probability),
        max_drop_fraction=float(max_drop_fraction),
    )


def load_point_trajectory(root, descriptor):
    return load_npz(Path(root) / descriptor["source_point_trajectory"])


def _numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def environment_points(environment, config, *, augment=False, seed=0, sample_id="", epoch=0):
    """Unique environment rows (xyz, normal, friction, restitution); training drops a few."""
    rows = np.concatenate([_numpy(environment[key]) for key in ENVIRONMENT_KEYS], axis=1)
    rows = np.unique(rows.astype(np.float32), axis=0)
    if augment and len(rows):
        binding = f"{int(seed)}\0{sample_id}\0{int(epoch)}".encode("utf-8")
        rng = np.random.default_rng(
            int.from_bytes(hashlib.sha256(binding).digest()[:8], "little")
        )
        if rng.random() < config["drop_probability"]:
            keep = max(
                1,
                math.ceil(
                    len(rows) * (1 - rng.uniform(0, config["max_drop_fraction"]))
                ),
            )
            rows = rows[np.sort(rng.choice(len(rows), keep, replace=False))]
    return rows


def query_environment(points, environment, radius_m, *, chunk_size=32768):
    """Environment neighbors of every surface point, visible or hidden."""
    points = np.asarray(points, np.float64)
    environment = np.asarray(environment, np.float32)
    valid_ids = np.flatnonzero(np.isfinite(points).all(axis=1))
    ids, features, weights = [], [], []
    if len(environment):
        tree = cKDTree(environment[:, :3])
        for start in range(0, len(valid_ids), chunk_size):
            selected = valid_ids[start : start + chunk_size]
            distance, neighbor = tree.query(
                points[selected], k=NEIGHBORS, distance_upper_bound=radius_m, workers=1
            )
            present = np.isfinite(distance) & (distance < radius_m)
            active = present.any(axis=1)
            if not active.any():
                continue
            selected, neighbor, distance, present = (
                x[active] for x in (selected, neighbor, distance, present)
            )
            rows = environment[np.minimum(neighbor, len(environment) - 1)]
            delta = (points[selected, None] - rows[..., :3]) / radius_m
            normal = rows[..., 3:6]
            signed = np.sum(delta * normal, axis=-1, keepdims=True)
            tangent = np.linalg.norm(delta - signed * normal, axis=-1, keepdims=True)
            edge = np.concatenate(
                (
                    delta,
                    normal,
                    signed,
                    tangent,
                    np.log1p(rows[..., 6:7]),
                    rows[..., 7:8],
                ),
                axis=-1,
            )
            edge[~present] = 0
            weight = np.zeros(distance.shape, np.float32)
            weight[present] = np.square(1 - np.square(distance[present] / radius_m))
            ids.append(selected)
            features.append(edge.astype(np.float32))
            weights.append(weight)
    if not ids:
        return (
            np.empty(0, np.int64),
            np.empty((0, NEIGHBORS, 10), np.float32),
            np.empty((0, NEIGHBORS), np.float32),
        )
    return np.concatenate(ids), np.concatenate(features), np.concatenate(weights)


def query_objects(points, velocity, radius_m):
    """Neighbors among the surface points of the other objects at the same frame."""
    T, O, N, _ = points.shape
    ids, edges, weights, targets = [], [], [], []
    for t in range(T):
        for o in range(O):
            others = [j for j in range(O) if j != o]
            if not others:
                continue
            xyz = points[t, others].reshape(-1, 3)
            vel = velocity[t, others].reshape(-1, 3)
            target = np.repeat(np.asarray(others), N) + t * O
            distance, index = cKDTree(xyz).query(
                points[t, o], k=NEIGHBORS, distance_upper_bound=radius_m, workers=1
            )
            present = np.isfinite(distance) & (distance < radius_m)
            active = present.any(1)
            if not active.any():
                continue
            q = np.flatnonzero(active)
            present, distance, index = present[active], distance[active], index[active]
            index = np.minimum(index, len(xyz) - 1)
            delta = points[t, o, q, None] - xyz[index]
            direction = delta / np.maximum(
                np.linalg.norm(delta, axis=-1, keepdims=True), 1e-8
            )
            relative = velocity[t, o, q, None] - vel[index]
            normal = (relative * direction).sum(-1, keepdims=True)
            tangent = np.linalg.norm(
                relative - normal * direction, axis=-1, keepdims=True
            )
            edge = np.concatenate(
                (
                    delta / radius_m,
                    np.linalg.norm(delta, axis=-1, keepdims=True) / radius_m,
                    np.arcsinh(relative),
                    np.arcsinh(normal),
                    np.arcsinh(tangent),
                ),
                -1,
            )
            edge[~present] = 0
            weight = np.zeros(distance.shape, np.float32)
            weight[present] = (1 - (distance[present] / radius_m) ** 2) ** 2
            ids.append((t * O + o) * N + q)
            edges.append(edge.astype(np.float32))
            weights.append(weight)
            targets.append(target[index])
    if not ids:
        return (
            np.empty(0, np.int64),
            np.empty((0, NEIGHBORS, OBJECT_EDGE), np.float32),
            np.empty((0, NEIGHBORS), np.float32),
            np.empty((0, NEIGHBORS), np.int64),
        )
    return tuple(np.concatenate(v) for v in (ids, edges, weights, targets))


@dataclass
class RelationInputs:
    """Neighborhoods of one window and where its visible points land on the grid.

    Groups index (frame, object) pairs. Queries index the rows of the branch
    messages, with 0 for a point without neighbors.
    """
    environment_edges: torch.Tensor
    environment_weights: torch.Tensor
    environment_groups: torch.Tensor
    environment_gate: torch.Tensor
    environment_queries: torch.Tensor
    visible_groups: torch.Tensor
    cells: torch.Tensor
    splat_weights: torch.Tensor
    frames: int
    objects: int
    output_size: tuple[int, int]
    tail_padding: int = 0
    kinematics: Kinematics = field(kw_only=True)
    object_edges: torch.Tensor = field(kw_only=True)
    object_weights: torch.Tensor = field(kw_only=True)
    object_groups: torch.Tensor = field(kw_only=True)
    object_targets: torch.Tensor = field(kw_only=True)
    object_queries: torch.Tensor = field(kw_only=True)
    visible_velocity: torch.Tensor = field(kw_only=True)


def prepare_relation_inputs(
    payload,
    environment,
    background,
    config,
    *,
    kinematics,
    output_size=(52, 30),
    preprocess_size=(832, 480),
    tail_padding=0,
    augment=False,
    seed=0,
    sample_id="",
    epoch=0,
):
    points = np.asarray(payload["points_camera_m"])
    frames, objects, point_count, _ = points.shape
    velocity = _numpy(kinematics.point_velocity)
    rows = environment_points(
        environment, config, augment=augment, seed=seed, sample_id=sample_id, epoch=epoch
    )
    query_ids, edges, weights = query_environment(points.reshape(-1, 3), rows, config["radius_m"])
    if len(query_ids):
        # Split the anchor velocity along the neighbor normal.
        speed = velocity.reshape(-1, 3)[query_ids, None]
        normal = edges[..., 3:6]
        vn = (speed * normal).sum(-1, keepdims=True)
        vt = np.linalg.norm(speed - vn * normal, axis=-1, keepdims=True)
        extra = np.concatenate(
            (
                np.broadcast_to(np.arcsinh(speed), (*weights.shape, 3)),
                np.arcsinh(vn),
                np.arcsinh(vt),
            ),
            -1,
        )
        extra[weights <= 0] = 0
        edges = np.concatenate((edges, extra), -1)
    else:
        edges = np.empty((0, NEIGHBORS, ENVIRONMENT_EDGE), np.float32)
    object_ids, object_edges, object_weights, object_targets = query_objects(
        points, velocity, config["radius_m"]
    )
    object_lookup = np.zeros(frames * objects * point_count, np.int64)
    object_lookup[object_ids] = np.arange(len(object_ids)) + 1
    groups = query_ids // point_count
    gate = np.zeros(frames * objects, np.float32)
    if len(query_ids):
        np.maximum.at(gate, groups, weights.max(axis=1))
    lookup = np.zeros(frames * objects * point_count, np.int64)
    lookup[query_ids] = np.arange(len(query_ids)) + 1
    width, height = output_size
    pw, ph = preprocess_size
    raster_points, raster_cells, raster_weights = [], [], []
    for frame, x, y, obj, point in visible_splats(payload, background, preprocess_size):
        cell = (
            np.minimum(((y + 0.5) * height / ph).astype(np.int64), height - 1) * width
        )
        cell += np.minimum(((x + 0.5) * width / pw).astype(np.int64), width - 1)
        flat_point = (frame * objects + obj) * point_count + point
        # A point covering several pixels of one cell counts once per pixel.
        pairs, count = np.unique(
            flat_point * (width * height) + cell, return_counts=True
        )
        point_ids, spatial = np.divmod(pairs, width * height)
        slots = point_ids // point_count % objects
        cells = (frame * MAX_OBJECTS + slots) * (width * height) + spatial
        total = np.bincount(
            cells, weights=count, minlength=frames * MAX_OBJECTS * width * height
        )
        raster_points.append(point_ids)
        raster_cells.append(cells)
        raster_weights.append((count / total[cells]).astype(np.float32))
    visible = np.concatenate(raster_points) if raster_points else np.empty(0, np.int64)
    cells = np.concatenate(raster_cells) if raster_cells else np.empty(0, np.int64)
    splats = (
        np.concatenate(raster_weights) if raster_weights else np.empty(0, np.float32)
    )
    return RelationInputs(
        *(
            torch.from_numpy(np.ascontiguousarray(value))
            for value in (
                edges,
                weights,
                groups,
                gate,
                lookup[visible],
                visible // point_count,
                cells,
                splats,
            )
        ),
        frames=frames,
        objects=objects,
        output_size=output_size,
        tail_padding=tail_padding,
        kinematics=kinematics,
        object_edges=torch.from_numpy(object_edges),
        object_weights=torch.from_numpy(object_weights),
        object_groups=torch.from_numpy(object_ids // point_count),
        object_targets=torch.from_numpy(object_targets),
        object_queries=torch.from_numpy(object_lookup[visible]),
        visible_velocity=torch.from_numpy(
            np.ascontiguousarray(velocity.reshape(-1, 3)[visible])
        ),
    )


class RelationBranch(nn.Module):
    """Distance-weighted multi-head attention over one type of neighbor (Eq. 2)."""

    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(
            nn.Linear(width, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.ReLU(),
        )
        self.logit = nn.Linear(HIDDEN, HEADS, bias=False)
        # Gamma in Eq. 3: maps [message, object max-pool] to the branch output.
        self.projection = nn.Linear(2 * HIDDEN, FEATURES)

    def forward(self, edges, weights):
        values = self.message(edges)
        logits = self.logit(values).float()
        present = (weights > 0)[..., None]
        logits = logits.masked_fill(~present, -torch.inf)
        maximum = torch.where(
            present.any(1, keepdim=True), logits.amax(1, keepdim=True), 0.0
        )
        numerator = torch.exp(logits - maximum) * weights[..., None]
        attention = numerator / numerator.sum(1, keepdim=True).clamp_min(1e-20)
        values = values.reshape(*values.shape[:2], HEADS, HIDDEN // HEADS)
        return (values * attention[..., None].to(values.dtype)).sum(1).flatten(
            1
        ) * weights.amax(1, keepdim=True)


class ResidualMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(FEATURES)
        self.mlp = nn.Sequential(
            nn.Linear(FEATURES, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, FEATURES),
        )

    def forward(self, features):
        return features + self.mlp(self.norm(features))


class LocalRelationAttention(nn.Module):
    """Environment branch, object branch and fusion network Phi (Eqs. 1-3)."""

    def __init__(self):
        super().__init__()
        # Edge input, plus normal-gravity cosine (environment) or log mass ratio
        # (object), plus the object and global features of the anchor and its neighbor.
        self.environment_branch = RelationBranch(
            ENVIRONMENT_EDGE + 1 + OBJECT_FEATURES + GLOBAL_FEATURES
        )
        self.object_branch = RelationBranch(
            OBJECT_EDGE + 1 + 2 * OBJECT_FEATURES + GLOBAL_FEATURES
        )
        self.fusion = nn.Sequential(
            nn.Linear(2 * FEATURES + OBJECT_FEATURES + GLOBAL_FEATURES + 3 + 2, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, FEATURES),
            ResidualMLP(),
        )

    def _gated_messages(self, branch, edges, weights, groups, targets, query, object_frame,
                        inputs, features, is_environment):
        """Messages of one branch, max-pooled per object and frame and gated (Eq. 3)."""
        device = self.fusion[0].weight.device
        dtype = self.fusion[0].weight.dtype
        edges = edges.to(device=device, dtype=dtype)
        weights = weights.to(device)
        groups = groups.to(device)
        if targets is not None:
            targets = targets.to(device)
        if not len(edges):
            width = ENVIRONMENT_EDGE if is_environment else OBJECT_EDGE
            edges = torch.zeros((1, NEIGHBORS, width), device=device, dtype=dtype)
            weights = torch.zeros((1, NEIGHBORS), device=device)
            groups = torch.zeros(1, device=device, dtype=torch.long)
            targets = torch.zeros((1, NEIGHBORS), device=device, dtype=torch.long)
        local = []
        # Pass features explicitly so that checkpoint recomputation keeps their gradients.
        objects = features.objects.to(device).reshape(-1, OBJECT_FEATURES)
        global_feature = features.global_feature.to(device)
        gravity = features.gravity.to(device)
        mass = features.log_mass.to(device)

        def aggregate(edge, w, g, target, obj, glob, grav, logmass):
            source = obj[g][:, None].expand(-1, NEIGHBORS, -1)
            global_value = glob[g // inputs.objects][:, None].expand(-1, NEIGHBORS, -1)
            if is_environment:
                direction = torch.nn.functional.normalize(grav[g // inputs.objects], dim=-1)
                alignment = (edge[..., 3:6] * direction[:, None]).sum(-1, keepdim=True)
                parts = (edge, alignment, source, global_value)
            else:
                ratio = (logmass[g % inputs.objects, None] - logmass[target % inputs.objects])[..., None]
                parts = (edge, ratio, source, obj[target], global_value)
            return branch(torch.cat(parts, -1), w)

        for start in range(0, len(edges), 1024):
            sl = slice(start, start + 1024)
            target = (
                targets[sl]
                if targets is not None
                else groups[sl, None].expand(-1, NEIGHBORS)
            )
            args = (
                edges[sl],
                weights[sl],
                groups[sl],
                target,
                objects,
                global_feature,
                gravity,
                mass,
            )
            local.append(
                checkpoint(aggregate, *args, use_reentrant=False)
                if self.training and torch.is_grad_enabled()
                else aggregate(*args)
            )
        local = torch.cat(local)
        pooled = local.new_zeros(
            (inputs.frames * inputs.objects, HIDDEN)
        ).scatter_reduce(
            0, groups[:, None].expand_as(local), local, reduce="amax", include_self=True
        )
        gate = (
            inputs.environment_gate.to(device)
            if is_environment
            else weights.new_zeros(inputs.frames * inputs.objects).scatter_reduce(
                0, groups, weights.amax(1), reduce="amax", include_self=True
            )
        )[object_frame, None]
        local = torch.cat((local.new_zeros((1, HIDDEN)), local))
        return branch.projection(
            torch.cat((local[query], pooled[object_frame]), -1)
        ) * gate, gate

    def forward(self, inputs: RelationInputs, features) -> torch.Tensor:
        """Interaction maps of shape (frames, object slots, height, width, features)."""
        device = self.fusion[0].weight.device
        dtype = self.fusion[0].weight.dtype
        environment_query = inputs.environment_queries.to(device)
        object_query = inputs.object_queries.to(device)
        group = inputs.visible_groups.to(device)
        cells = inputs.cells.to(device)
        weights = inputs.splat_weights.to(device)
        velocity = inputs.visible_velocity.to(device)
        if not len(cells):
            environment_query = object_query = group = cells = torch.zeros(1, device=device, dtype=torch.long)
            weights = torch.zeros(1, device=device)
            velocity = torch.zeros((1, 3), device=device)
        parts = []
        gates = []
        for branch, edges, w, g, target, query, is_environment in (
            (self.environment_branch, inputs.environment_edges, inputs.environment_weights,
             inputs.environment_groups, None, environment_query, True),
            (self.object_branch, inputs.object_edges, inputs.object_weights, inputs.object_groups,
             inputs.object_targets, object_query, False),
        ):
            value, gate = self._gated_messages(
                branch, edges, w, g, target, query, group, inputs, features, is_environment
            )
            parts.append(value)
            gates.append(gate)
        parts.extend(
            (
                features.objects.to(device).reshape(-1, OBJECT_FEATURES)[group],
                features.global_feature.to(device)[group // inputs.objects],
            )
        )
        parts.extend((torch.asinh(velocity), *gates))
        values = torch.cat(parts, -1).to(dtype)
        chunks = []
        for start in range(0, len(values), 4096):
            x = values[start : start + 4096]
            chunks.append(
                checkpoint(self.fusion, x, use_reentrant=False)
                if self.training and torch.is_grad_enabled()
                else self.fusion(x)
            )
        point_features = torch.cat(chunks).float() * weights[:, None]
        width, height = inputs.output_size
        output = point_features.new_zeros(
            (inputs.frames * MAX_OBJECTS * width * height, FEATURES)
        )
        output = output.index_add(0, cells, point_features).view(
            inputs.frames, MAX_OBJECTS, height, width, FEATURES
        )
        if inputs.tail_padding:
            output = torch.cat(
                (output, output[-1:].expand(inputs.tail_padding, -1, -1, -1, -1)), 0
            )
        return output
