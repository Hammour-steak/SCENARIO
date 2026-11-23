"""Project surface points through one z-buffer and rasterize the track maps.

Following DaS, every surface point carries a constant identity code: its normalized
image coordinates and inverse depth at frame 0. Each cell of the track maps
stores the mean code and an occupancy flag for every object slot and for the
background pixels visible in the first frame.
"""

from __future__ import annotations

import json

import numpy as np

POINT_COUNT = 2048
MAX_OBJECTS = 3
CHANNELS_PER_SLOT = 4
TRACK_CHANNELS = (MAX_OBJECTS + 1) * CHANNELS_PER_SLOT


def trajectory_metadata(payload: dict[str, np.ndarray]) -> dict:
    text = np.asarray(payload["metadata_json"]).reshape(()).item()
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    return json.loads(str(text))


def clip_range(payload: dict[str, np.ndarray]) -> tuple[float, float]:
    meta = trajectory_metadata(payload)
    return float(meta.get("clip_start_m", .03)), float(meta.get("clip_end_m", 100.))


def project_camera_points(
    points_camera_m: np.ndarray,
    camera_intrinsics: np.ndarray,
    image_size_px: np.ndarray | tuple[int, int],
    clip_start_m: float,
    clip_end_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project camera points; a point is valid inside the image and clip range."""
    points_camera = np.asarray(points_camera_m, dtype=np.float64)
    intrinsic_sequence = np.asarray(camera_intrinsics, dtype=np.float64)
    if intrinsic_sequence.ndim == 2:
        intrinsic_sequence = np.broadcast_to(
            intrinsic_sequence, (points_camera.shape[0], 3, 3)
        )
    image_size = np.asarray(image_size_px).reshape(-1)
    projection_points = points_camera.copy()
    projection_points[..., 1] *= -1.0
    projected = np.einsum(
        "tij,tonj->toni", intrinsic_sequence, projection_points, optimize=True
    )
    tracks = np.zeros(points_camera.shape[:-1] + (2,), dtype=np.float64)
    nonzero_projection = np.abs(projected[..., 2]) > 1.0e-12
    np.divide(
        projected[..., :2],
        projected[..., 2:3],
        out=tracks,
        where=nonzero_projection[..., None],
    )
    width, height = [int(value) for value in image_size]
    valid = (
        np.isfinite(tracks).all(axis=-1)
        & np.isfinite(points_camera).all(axis=-1)
        & (points_camera[..., 2] > float(clip_start_m))
        & (points_camera[..., 2] < float(clip_end_m))
        & (tracks[..., 0] >= 0.0)
        & (tracks[..., 0] < width)
        & (tracks[..., 1] >= 0.0)
        & (tracks[..., 1] < height)
    )
    return tracks, valid


def cover_center_crop_coordinates(
    coordinates_xy_px: np.ndarray,
    source_size_px: tuple[int, int],
    target_size_px: tuple[int, int],
) -> np.ndarray:
    """Map pixel coordinates through the cover-resize and center crop of the video."""
    coordinates = np.asarray(coordinates_xy_px, dtype=np.float64)
    source_width, source_height = [int(value) for value in source_size_px]
    target_width, target_height = [int(value) for value in target_size_px]
    scale = max(target_width / source_width, target_height / source_height)
    resized_width = max(target_width, round(source_width * scale))
    resized_height = max(target_height, round(source_height * scale))
    scale_x = resized_width / source_width
    scale_y = resized_height / source_height
    crop_x = (resized_width - target_width) // 2
    crop_y = (resized_height - target_height) // 2
    transformed = coordinates.copy()
    # OpenCV resizes with half-pixel centers.
    transformed[..., 0] = (transformed[..., 0] + 0.5) * scale_x - 0.5 - crop_x
    transformed[..., 1] = (transformed[..., 1] + 0.5) * scale_y - 0.5 - crop_y
    return transformed


def resample_depth(background: dict, size: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Nearest-pixel depth and foreground mask on the cropped video grid."""
    width, height = size
    source_size = tuple(int(x) for x in background["image_size_px"])
    affine = cover_center_crop_coordinates(np.array([[0., 0.], [1., 1.]]), source_size, size)
    scale = affine[1] - affine[0]
    x = np.clip(np.floor((np.arange(width) - affine[0, 0]) / scale[0] + .5).astype(int), 0, source_size[0]-1)
    y = np.clip(np.floor((np.arange(height) - affine[0, 1]) / scale[1] + .5).astype(int), 0, source_size[1]-1)
    return background["depth_m"][y[:, None], x], background["foreground_mask"][y[:, None], x]


def _expand_pixel_splats(x, y, depth, objects, points, radius_px):
    if not len(x) or radius_px == 0:
        return x, y, depth, objects, points
    offsets = np.arange(-radius_px, radius_px + 1, dtype=np.int64)
    offset_x, offset_y = np.meshgrid(offsets, offsets, indexing="xy")
    offset_x = offset_x.reshape(1, -1)
    offset_y = offset_y.reshape(1, -1)
    repeats = offset_x.shape[1]
    return (
        (x[:, None] + offset_x).reshape(-1),
        (y[:, None] + offset_y).reshape(-1),
        np.repeat(depth, repeats),
        np.repeat(objects, repeats),
        np.repeat(points, repeats),
    )


def _nearest_object_splats(xy, depth, valid, *, size, object_indices, point_indices, point_radius_px):
    """Keep the nearest object point per pixel."""
    width, height = [int(value) for value in size]
    x = np.rint(xy[..., 0]).astype(np.int64)
    y = np.rint(xy[..., 1]).astype(np.int64)
    inside = (
        valid
        & np.isfinite(xy).all(axis=-1)
        & np.isfinite(depth)
        & (depth > 1.0e-6)
        & (x >= 0)
        & (x < width)
        & (y >= 0)
        & (y < height)
    )
    x, y, depth, objects, points = _expand_pixel_splats(
        x[inside], y[inside], depth[inside], object_indices[inside],
        point_indices[inside], point_radius_px,
    )
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    x, y, depth, objects, points = x[inside], y[inside], depth[inside], objects[inside], points[inside]
    if not len(x):
        empty = np.empty(0, dtype=np.int64)
        return empty, empty, empty, empty
    pixels = y * width + x
    order = np.lexsort((points, objects, depth, pixels))
    sorted_pixels = pixels[order]
    nearest = np.concatenate((np.array([True]), sorted_pixels[1:] != sorted_pixels[:-1]))
    visible = order[nearest]
    return x[visible], y[visible], objects[visible], points[visible]


def visible_splats(payload, background, size, *, frame_indices=None, point_radius_px=1):
    """Visible object points per frame, shared by the track and interaction maps.

    Yields the frame index and the pixel, object and point index of every
    visible splat. The first-frame static depth wins depth ties.
    """
    width, height = map(int, size)
    depth, foreground = resample_depth(background, (width, height))
    depth = np.asarray(depth, dtype=np.float64)
    near, far = clip_range(payload)
    known = (depth > near) & (depth < far)
    background_z = np.where(known & ~foreground, depth, np.inf)
    xy = cover_center_crop_coordinates(
        np.asarray(payload["tracks_xy_px"], dtype=np.float64),
        tuple(payload["image_size_px"]), (width, height),
    )
    initial_z = np.asarray(payload["initial_points_camera_m"], dtype=np.float64)[..., 2]
    frames, count, points = np.shape(payload["depth_m"])
    indices = list(range(frames)) if frame_indices is None else list(frame_indices)
    objects = np.broadcast_to(np.arange(count)[:, None], (count, points))
    point_ids = np.broadcast_to(np.arange(points), (count, points))
    for frame in indices:
        z = np.asarray(payload["depth_m"][frame], dtype=np.float64)
        valid = np.asarray(payload["valid"][frame], bool) & (initial_z > 1e-6)
        x, y, obj, point = _nearest_object_splats(
            xy[frame], z, valid, size=(width, height), object_indices=objects,
            point_indices=point_ids, point_radius_px=point_radius_px)
        visible = z[obj, point] < background_z[y, x]
        yield frame, x[visible], y[visible], obj[visible], point[visible]


def rasterize_track_maps(payload, background, output_size_px, *, preprocess_size_px,
                         frame_indices=None, point_radius_px=1):
    """Track maps of shape (16, frames, height, width): three object slots and the background."""
    width, height = map(int, preprocess_size_px)
    ow, oh = map(int, output_size_px)
    depth, foreground = resample_depth(background, (width, height))
    depth = np.asarray(depth, dtype=np.float64)
    near, far = clip_range(payload)
    known = (depth > near) & (depth < far)
    inverse = np.zeros(depth.shape, dtype=np.float64)
    np.divide(1., depth, out=inverse, where=known)
    low, high = np.percentile(inverse[known], [2., 98.])

    def blue(z):
        return np.full(np.shape(z), .5) if high-low <= 1e-6 else np.clip((1./np.maximum(z, 1e-6)-low)/(high-low), 0, 1)

    initial_xy = cover_center_crop_coordinates(
        np.asarray(payload["tracks_xy_px"][0], dtype=np.float64),
        tuple(payload["image_size_px"]), (width, height),
    )
    initial_z = np.asarray(payload["initial_points_camera_m"], dtype=np.float64)[..., 2]
    colors = np.stack([np.clip(initial_xy[..., 0]/width, 0, 1), np.clip(initial_xy[..., 1]/height, 0, 1), blue(initial_z)], -1)
    yy, xx = np.indices((height, width))
    background_colors = np.stack([xx/width, yy/height, blue(depth)], -1)
    background_known = known & ~foreground
    T, O, N = np.shape(payload["depth_m"])
    indices = list(range(T)) if frame_indices is None else list(frame_indices)
    output = np.zeros((TRACK_CHANNELS, len(indices), oh, ow), dtype=np.float32)
    cells = (np.minimum(((yy+.5)*oh/height).astype(int), oh-1)*ow
             + np.minimum(((xx+.5)*ow/width).astype(int), ow-1))

    def aggregate(target, flat_cells, rgb):
        count = np.bincount(flat_cells, minlength=oh*ow)
        occupied = count > 0
        for c in range(3):
            sums = np.bincount(flat_cells, weights=rgb[:, c], minlength=oh*ow)
            target[c].reshape(-1)[occupied] = sums[occupied]/count[occupied]
        target[3].reshape(-1)[occupied] = 1

    background_slot = MAX_OBJECTS * CHANNELS_PER_SLOT
    for j, (_, x, y, obj, point) in enumerate(visible_splats(
            payload, background, (width, height), frame_indices=indices,
            point_radius_px=point_radius_px)):
        background_visible = background_known.copy()
        background_visible[y, x] = False
        for slot in range(O):
            chosen = obj == slot
            aggregate(output[slot*4:slot*4+4, j], cells[y[chosen], x[chosen]], colors[slot, point[chosen]])
        aggregate(output[background_slot:background_slot+4, j], cells[background_visible], background_colors[background_visible])
    return output
