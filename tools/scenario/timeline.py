"""Dense timeline and windowed generation at inference.

Frame intervals in which a visible surface point moves more than a pixel
threshold receive rigidly interpolated poses. The dense timeline is split into
windows that each fit one Wan pass, and only frames at the original timestamps
are kept. Static regions of the assembled video are then stabilized in time.
"""
import time

import cv2
import numpy as np

from track_maps import cover_center_crop_coordinates, rasterize_track_maps

STATIC_CHANGE = 8  # largest channel change between frames of a static pixel
MOTION_DILATION = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def window_ranges(required, capacity=96):
    required = np.asarray(required).astype(np.int64)
    result, start, used = [], 0, 0
    for i, n in enumerate(required):
        if used and used + n > capacity:
            result.append((start, i)); start, used = i, 0
        used += n
    result.append((start, len(required)))
    return result


def time_map(required, start, end):
    """Map model frames to original frame positions; only fast intervals gain samples."""
    weights = np.asarray(required[start:end], np.int64)
    inverse = np.r_[0, np.cumsum(weights)]
    forward = np.interp(np.arange(int(inverse[-1])+1), inverse, np.arange(start, end+1))
    return forward, inverse


def select_physical_frames(frames, window):
    """Keep the generated frames at the original timestamps."""
    positions = np.asarray(window['source_to_model'], np.int64)
    return np.asarray(frames)[positions].copy()


def projected_speed(payload):
    xy = cover_center_crop_coordinates(payload['tracks_xy_px'], tuple(payload['image_size_px']), (832, 480))
    visible = payload['valid'] & (xy[..., 0] >= 0) & (xy[..., 0] < 832) & (xy[..., 1] >= 0) & (xy[..., 1] < 480)
    d = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    v = visible[:-1] & visible[1:]
    return np.array([x[m].max() if m.any() else 0. for x, m in zip(d, v)])


def plan(rigid, threshold=16., max_model_frames=97):
    capacity = max_model_frames-1
    required = np.maximum(1, np.ceil(projected_speed(rigid.source)/threshold)).astype(np.int64)
    # Projection and rotation are nonlinear, so check the interpolated samples.
    for interval in np.flatnonzero(required > 1):
        while True:
            count = int(required[interval])
            if count > capacity:
                raise ValueError('One physical interval exceeds the model-window capacity')
            payload = rigid.payload(np.linspace(interval, interval+1, count+1))
            if float(projected_speed(payload).max()) <= threshold+1e-3:
                break
            required[interval] += 1
    windows = []
    for start, end in window_ranges(required, capacity=capacity):
        forward, inverse = time_map(required, start, end)
        valid_frames = len(forward)
        model_frames = 1+4*((valid_frames-1+3)//4)
        windows.append(dict(start=start, end=end, model_to_source=forward.tolist(),
                            source_to_model=inverse.tolist(),
                            max_step_px=float(projected_speed(rigid.payload(forward)).max()),
                            valid_model_frame_count=valid_frames, model_frame_count=model_frames,
                            tail_padding_frames=model_frames-valid_frames))
    return dict(threshold_px=threshold, required=required.tolist(), windows=windows,
                high_speed_interval_indices=np.flatnonzero(required > 1).tolist(),
                generated_frame_count=sum(w['model_frame_count'] for w in windows))


def prepare_windows(payload, motion, visual_background):
    """Plan the windows and build the track maps and kinematics of each one."""
    from rigid_motion import RigidTrack, sample_kinematics
    rigid = RigidTrack(payload, motion)
    timeline = plan(rigid)
    prepared = []
    for window in timeline['windows']:
        tracks = rigid.payload(window['model_to_source'])
        track_map = rasterize_track_maps(tracks, visual_background, (52, 30), preprocess_size_px=(832, 480))
        padding = window['tail_padding_frames']
        if padding:
            track_map = np.concatenate([track_map, np.repeat(track_map[:, -1:], padding, axis=1)], axis=1)
        prepared.append(dict(kinematics=sample_kinematics(rigid, tracks), track_map=track_map,
                             point_trajectory=tracks, tail_padding=padding))
    return timeline, prepared


def render_plan(timeline, first_frame, generate_window, on_window=None):
    """Generate every window from the last kept frame of the previous one."""
    anchor = np.asarray(first_frame).copy()
    output, reports = [], []
    for index, window in enumerate(timeline['windows']):
        started = time.perf_counter()
        raw = np.asarray(generate_window(index, window, anchor.copy()))
        physical = select_physical_frames(raw, window)
        if index == 0:
            physical[0] = anchor
        output.extend(physical[1:] if index else physical)
        anchor = physical[-1].copy()
        report = dict(window=index, start=window['start'], end=window['end'],
                      model_frames=window['model_frame_count'],
                      seconds=time.perf_counter()-started)
        reports.append(report)
        if on_window is not None:
            on_window(report)
    return np.stack(output), reports


def stabilize_static_regions(frames):
    """Keep static regions consistent across frames and windows.

    Every frame passes an edge-preserving filter, and pixels that stay static
    between neighboring frames are averaged over them with weights 1/4, 1/2, 1/4.
    Moving regions keep the generated frames.
    """
    spatial = np.stack([cv2.bilateralFilter(frame, 3, 5, 1) for frame in np.asarray(frames)])
    if len(spatial) < 3:
        return spatial
    value = spatial.astype(np.float32)
    previous, current, following = value[:-2], value[1:-1], value[2:]
    change = np.maximum(np.abs(current - previous), np.abs(following - current)).max(axis=-1)
    moving = np.stack([
        cv2.dilate((step > STATIC_CHANGE).astype(np.uint8), MOTION_DILATION).astype(bool)
        for step in change
    ])
    averaged = 0.25 * previous + 0.5 * current + 0.25 * following
    value[1:-1] = np.where(moving[..., None], current, averaged)
    return np.ascontiguousarray(np.clip(np.rint(value), 0, 255).astype(np.uint8))
