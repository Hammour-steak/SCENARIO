"""Track maps: object slots, background and the shared z-buffer."""
import numpy as np
import pytest

from scene_fixtures import point_payload
from track_maps import cover_center_crop_coordinates, project_camera_points, rasterize_track_maps


def render(payload, background):
    return rasterize_track_maps(payload, background, (8, 8), preprocess_size_px=(8, 8), point_radius_px=0)


@pytest.mark.parametrize('objects', [1, 2, 3])
def test_three_object_slots_and_the_background(objects):
    payload, background = point_payload(objects)
    value = render(payload, background)
    assert value.shape == (16, 5, 8, 8)
    assert not value[4*objects:12].any()
    assert value[15].any()


def test_occlusion_and_disocclusion_keep_the_background_code():
    payload, background = point_payload()
    value = render(payload, background)
    assert value[15, 0, 4, 4] == value[15, 4, 4, 4] == 1
    assert value[15, 2, 4, 4] == 0  # The object passes in front of the wall.
    assert value[3, 2, 4, 4] == 1
    np.testing.assert_array_equal(value[12:15, 0, 4, 4], value[12:15, 4, 4, 4])
    assert not value[12:15, 2, 4, 4].any()
    # A closer static surface hides the object.
    background['depth_m'][4, 4] = 1.
    near = render(payload, background)
    assert near[15, 2, 4, 4] == 1 and near[3, 2, 4, 4] == 0


@pytest.mark.parametrize('objects', [1, 2, 3])
def test_matches_a_per_pixel_z_buffer(objects):
    payload, background = point_payload(objects)
    value = render(payload, background)
    for t in range(5):
        reference = np.zeros((16, 8, 8))
        zbuffer = np.full((8, 8), np.inf)
        for y in range(8):
            for x in range(8):
                if not background['foreground_mask'][y, x]:
                    zbuffer[y, x] = 4.
                    reference[12:16, y, x] = [x/8, y/8, .5, 1]
        for o in range(objects):
            # All points of an object coincide here; ties keep point 0.
            for n in range(2048):
                x, y = np.rint(payload['tracks_xy_px'][t, o, n]).astype(int)
                z = payload['depth_m'][t, o, n]
                if payload['valid'][t, o, n] and z < zbuffer[y, x]:
                    reference[:, y, x] = 0
                    u0, v0 = payload['tracks_xy_px'][0, o, n]
                    reference[4*o:4*o+4, y, x] = [u0/8, v0/8, .5, 1]
                    zbuffer[y, x] = z
        np.testing.assert_allclose(value[:, t], reference, atol=1e-7, rtol=0)


def test_objects_out_of_view_leave_only_the_visible_background():
    payload, background = point_payload()
    for key in ('points_world_m', 'points_camera_m', 'initial_points_camera_m'):
        payload[key][..., 0] += 100
    payload['tracks_xy_px'], payload['valid'] = project_camera_points(
        payload['points_camera_m'], payload['camera_intrinsics'], (8, 8), .03, 100.)
    value = render(payload, background)
    assert value.shape == (16, 5, 8, 8) and not value[:12].any()
    assert value[15].sum() == 63*5
    assert not value[12:, :, 4, 2].any()  # The first-frame object mask stays unknown.


def test_crop_coordinates_follow_the_video_resize():
    # 1280 x 720 is resized to 853 x 480, and 10 columns are cropped on the left.
    corners = cover_center_crop_coordinates(np.array([[-.5, -.5], [1279.5, 719.5]]), (1280, 720), (832, 480))
    np.testing.assert_allclose(corners, [[-10.5, -.5], [842.5, 479.5]])
    # The image center stays the center.
    center = cover_center_crop_coordinates(np.array([[319.5, 239.5]]), (640, 480), (832, 480))
    np.testing.assert_allclose(center, [[415.5, 239.5]])
