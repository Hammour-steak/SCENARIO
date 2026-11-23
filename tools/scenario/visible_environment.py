"""Environment points on the static surfaces visible in the first frame.

The static collision meshes are rasterized with pixel-center rays. A pixel
counts as visible static surface where the first-hit depth agrees with the
rendered first-frame depth. Behind the object mask, a surface extends a bounded
number of pixels within its own plane.
"""
from __future__ import annotations

import numpy as np


COMPLETION_RADIUS_PX = 16  # at 720px image height; scale with the smaller dimension
NO_VISIBLE_SURFACE = "no static surface is visible in the first frame"


def _visual_visibility(triangles, intrinsic, depth, faces, background, face_groups):
    """Static pixels whose first hit matches the first-frame depth, plus a bounded
    in-plane extension behind the object mask."""
    height, width = depth.shape
    visual = np.asarray(background['depth_m'], dtype=np.float64)
    foreground = np.asarray(background['foreground_mask'], dtype=bool)
    hit = faces >= 0
    known = visual > 0
    tolerance = np.maximum(.02, .01 * visual)
    matched = hit & known & ~foreground & (np.abs(depth - visual) <= tolerance)
    eligible = matched.copy()
    # Extend from depth-matched anchors, checked against the anchor's own plane.
    candidate = hit & known & foreground & (depth >= visual - tolerance)
    ys, xs = np.nonzero(candidate)
    radius = max(1, round(COMPLETION_RADIUS_PX * min(height, width) / 720))
    if len(xs) and matched.any():
        anchors = np.where(matched, faces, -1)
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        normals = np.divide(normals, lengths, out=np.zeros_like(normals), where=lengths > 0)
        offsets = np.einsum('ij,ij->i', normals, triangles[:, 0])
        rays = np.column_stack((xs, ys, np.ones(len(xs)))) @ np.linalg.inv(intrinsic).T
        points = rays * depth[ys, xs, None] * [1., -1., 1.]
        own_faces = faces[ys, xs]
        for _ in range(radius):
            next_anchor = np.full(len(xs), -1, dtype=np.int64)
            unfilled = anchors[ys, xs] < 0
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = ys + dy, xs + dx
                inside = unfilled & (next_anchor < 0) & (ny >= 0) & (ny < height) & (nx >= 0) & (nx < width)
                ix = np.flatnonzero(inside)
                source = anchors[ny[ix], nx[ix]]
                ix, source = ix[source >= 0], source[source >= 0]
                if not len(ix):
                    continue
                coplanar = np.abs(np.einsum('ij,ij->i', normals[source], normals[own_faces[ix]])) >= np.cos(np.deg2rad(5))
                plane_error = np.abs(np.einsum('ij,ij->i', points[ix], normals[source]) - offsets[source])
                coplanar &= plane_error <= .005
                coplanar &= face_groups[source] == face_groups[own_faces[ix]]
                next_anchor[ix[coplanar]] = source[coplanar]
            accepted = next_anchor >= 0
            if not accepted.any():
                break
            anchors[ys[accepted], xs[accepted]] = next_anchor[accepted]
        eligible[ys, xs] = anchors[ys, xs] >= 0
    return eligible


def _clip_z(polygon: np.ndarray, bound: float, keep_greater: bool) -> np.ndarray:
    """Sutherland-Hodgman clipping; preserves partially visible triangles."""
    result = []
    previous = polygon[-1]
    previous_in = previous[2] >= bound if keep_greater else previous[2] <= bound
    for current in polygon:
        current_in = current[2] >= bound if keep_greater else current[2] <= bound
        if previous_in != current_in:
            t = (bound - previous[2]) / (current[2] - previous[2])
            result.append(previous + t * (current - previous))
        if current_in:
            result.append(current)
        previous, previous_in = current, current_in
    return np.asarray(result, dtype=np.float64).reshape(-1, 3)


def _rasterize_triangle(triangle, intrinsic, face_id, depth, faces):
    height, width = depth.shape
    projected = (triangle * [1.0, -1.0, 1.0]) @ intrinsic.T
    xy = projected[:, :2] / projected[:, 2:3]
    lower = np.maximum(np.ceil(xy.min(0) - 1e-9), [0, 0])
    upper = np.minimum(np.floor(xy.max(0) + 1e-9), [width - 1, height - 1])
    if np.any(lower > upper):
        return
    x0, y0 = lower.astype(np.int64)
    x1, y1 = upper.astype(np.int64)
    a, b, c = xy
    denominator = (b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])
    if abs(denominator) < 1e-12:
        return
    xs = np.arange(x0, x1 + 1, dtype=np.float64)[None, :]
    # Bound transient memory even for a near-plane-clipped, screen-filling face.
    for start_y in range(y0, y1 + 1, 64):
        stop_y = min(start_y + 64, y1 + 1)
        ys = np.arange(start_y, stop_y, dtype=np.float64)[:, None]
        w0 = ((b[1] - c[1]) * (xs - c[0]) + (c[0] - b[0]) * (ys - c[1])) / denominator
        w1 = ((c[1] - a[1]) * (xs - c[0]) + (a[0] - c[0]) * (ys - c[1])) / denominator
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-10) & (w1 >= -1e-10) & (w2 >= -1e-10)
        inverse_z = w0 / triangle[0, 2] + w1 / triangle[1, 2] + w2 / triangle[2, 2]
        z = np.full_like(inverse_z, np.inf)
        np.divide(1.0, inverse_z, out=z, where=inside & (inverse_z > 0))
        old = depth[start_y:stop_y, x0:x1 + 1]
        update = inside & (z < old)
        old[update] = z[update]
        faces[start_y:stop_y, x0:x1 + 1][update] = face_id


def sample_visible_triangles(
    triangles_camera: np.ndarray,
    intrinsic: np.ndarray,
    image_size_px: tuple[int, int],
    count: int,
    rng: np.random.Generator,
    *,
    near: float,
    far: float,
    face_groups: np.ndarray,
    visual_background: dict,
) -> tuple[np.ndarray, np.ndarray]:
    """Face IDs and barycentric coordinates of points sampled on visible pixels.

    Sampling is uniform over visible pixels, with up to eight pixels reserved
    for every face group so that thin structures are kept. With fewer visible
    pixels than ``count`` the visible pixels repeat.
    """
    triangles = np.asarray(triangles_camera, dtype=np.float64)
    intrinsic = np.asarray(intrinsic, dtype=np.float64)
    face_groups = np.asarray(face_groups)
    width, height = map(int, image_size_px)
    depth = np.full((height, width), np.inf)
    faces = np.full((height, width), -1, np.int64)
    for face_id, triangle in enumerate(triangles):
        if triangle[:, 2].max() < near or triangle[:, 2].min() > far:
            continue
        polygon = triangle
        if polygon[:, 2].min() < near:
            polygon = _clip_z(polygon, near, True)
        if len(polygon) < 3:
            continue
        if polygon[:, 2].max() > far:
            polygon = _clip_z(polygon, far, False)
        for i in range(1, len(polygon) - 1):
            _rasterize_triangle(polygon[[0, i, i + 1]], intrinsic, face_id, depth, faces)
    eligible = _visual_visibility(triangles, intrinsic, depth, faces, visual_background, face_groups)
    visible = np.flatnonzero(eligible.ravel())
    if not len(visible):
        raise ValueError(NO_VISIBLE_SURFACE)
    groups = face_groups[faces.ravel()[visible]]
    unique = np.unique(groups)
    quota = min(8, count // len(unique))
    reserved = []
    for group in unique:
        choices = visible[groups == group]
        reserved.extend(rng.choice(choices, min(quota, len(choices)), replace=False))
    selected = np.asarray(reserved, dtype=np.int64)
    pool = np.setdiff1d(visible, selected, assume_unique=True)
    take = min(count - len(selected), len(pool))
    selected = np.concatenate((selected, rng.choice(pool, take, replace=False)))
    if len(selected) < count:
        selected = np.concatenate((selected, rng.choice(visible, count - len(selected), replace=True)))
    ids = faces.ravel()[selected]
    ys, xs = np.divmod(selected, width)
    rays = np.column_stack((xs, ys, np.ones(count))) @ np.linalg.inv(intrinsic).T
    points = rays * depth.ravel()[selected, None] * [1.0, -1.0, 1.0]
    # Barycentric coordinates in the original triangle, also after near-plane clipping.
    tri = triangles[ids]
    e0, e1, v = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], points - tri[:, 0]
    cross = np.cross(e0, e1)
    denominator = np.einsum("ni,ni->n", cross, cross)
    w1 = np.einsum("ni,ni->n", np.cross(v, e1), cross) / denominator
    w2 = np.einsum("ni,ni->n", np.cross(e0, v), cross) / denominator
    bary = np.clip(np.column_stack((1 - w1 - w2, w1, w2)), 0, 1)
    bary /= bary.sum(1, keepdims=True)
    return ids, bary
