"""Dense timeline and windowed generation at inference."""
import numpy as np
import pytest

import timeline


class LinearTrack:
    """A one-dimensional stand-in for RigidTrack whose speed is the step size."""

    def __init__(self, steps):
        self.x = np.r_[0., np.cumsum(steps)]
        self.source = {'x': self.x}

    def payload(self, positions):
        return {'x': np.interp(positions, np.arange(len(self.x)), self.x)}


@pytest.fixture
def linear_speed(monkeypatch):
    monkeypatch.setattr(timeline, 'projected_speed', lambda payload: np.abs(np.diff(payload['x'])))


def test_slow_motion_keeps_the_original_frames(linear_speed):
    plan = timeline.plan(LinearTrack(np.ones(96)))
    assert plan['high_speed_interval_indices'] == []
    assert plan['generated_frame_count'] == 97
    assert len(plan['windows']) == 1
    window = plan['windows'][0]
    assert window['model_to_source'] == list(range(97))
    assert window['source_to_model'] == list(range(97))
    assert window['tail_padding_frames'] == 0


@pytest.mark.parametrize('speed,required', [(0, 1), (16, 1), (16.01, 2), (32, 2), (40, 3)])
def test_threshold_boundary(linear_speed, speed, required):
    plan = timeline.plan(LinearTrack([speed]), max_model_frames=9)
    assert plan['required'] == [required]


def test_only_fast_intervals_get_extra_samples(linear_speed):
    plan = timeline.plan(LinearTrack([8, 40, 8]))
    window = plan['windows'][0]
    assert plan['required'] == [1, 3, 1]
    assert plan['high_speed_interval_indices'] == [1]
    assert window['source_to_model'] == [0, 1, 4, 5]
    assert window['valid_model_frame_count'] == 6
    assert window['model_frame_count'] == 9
    assert window['tail_padding_frames'] == 3


def test_windows_fill_96_intervals(linear_speed):
    steps = np.ones(96)
    steps[0] = 40
    plan = timeline.plan(LinearTrack(steps))
    assert [(w['start'], w['end']) for w in plan['windows']] == [(0, 94), (94, 96)]
    assert [w['model_frame_count'] for w in plan['windows']] == [97, 5]
    assert plan['generated_frame_count'] == 102


def test_an_interval_beyond_one_window_is_an_error(linear_speed):
    with pytest.raises(ValueError, match='capacity'):
        timeline.plan(LinearTrack([2000]))


def test_short_tail_is_not_stretched(linear_speed):
    tail = timeline.plan(LinearTrack(np.ones(100)))['windows'][-1]
    assert tail['model_frame_count'] == 5
    assert tail['model_to_source'] == [96, 97, 98, 99, 100]
    assert tail['source_to_model'] == [0, 1, 2, 3, 4]


def test_refinement_checks_the_interpolated_motion(linear_speed):
    class CurvedTrack(LinearTrack):
        def payload(self, positions):
            positions = np.asarray(positions)
            x = super().payload(positions)['x']
            active = (positions > 1) & (positions < 2)
            x[active] += 30*np.sin(np.pi*(positions[active]-1))
            return {'x': x}
    plan = timeline.plan(CurvedTrack([1, 20, 1]))
    assert plan['required'][0] == plan['required'][2] == 1
    assert plan['required'][1] > 2
    assert all(w['max_step_px'] <= 16.001 for w in plan['windows'])


def test_padding_is_neither_kept_nor_used_as_the_next_anchor(linear_speed):
    window = timeline.plan(LinearTrack([8, 40, 8]))['windows'][0]
    raw = np.arange(window['model_frame_count'], dtype=np.uint8)
    physical = timeline.select_physical_frames(raw, window)
    assert physical.tolist() == [0, 1, 4, 5]
    assert physical[-1] == raw[window['valid_model_frame_count']-1]


def test_time_maps_keep_every_original_timestamp():
    rng = np.random.default_rng(20261006)
    for _ in range(100):
        requirements = rng.integers(1, 5, size=int(rng.integers(1, 250)))
        covered = []
        for index, (start, end) in enumerate(timeline.window_ranges(requirements)):
            forward, inverse = timeline.time_map(requirements, start, end)
            assert np.array_equal(np.diff(inverse), requirements[start:end])
            assert np.array_equal(forward[inverse], np.arange(start, end+1))
            covered.extend(forward[inverse][1:] if index else forward[inverse])
        assert np.array_equal(covered, np.arange(len(requirements)+1))


def test_windows_continue_from_the_last_kept_frame(linear_speed):
    steps = np.ones(96)
    steps[94] = 40
    plan = timeline.plan(LinearTrack(steps))
    first_frame = np.full((2, 3, 3), 222, np.uint8)
    anchors = []

    def generate(index, window, anchor):
        anchors.append(anchor.copy())
        values = np.arange(window['model_frame_count'], dtype=np.uint8)+index*100
        return np.broadcast_to(values[:, None, None, None], (len(values), 2, 3, 3)).copy()
    result, reports = timeline.render_plan(plan, first_frame, generate)
    assert result.shape == (97, 2, 3, 3)
    assert np.all(result[0] == 222)
    assert np.all(anchors[1] == 94)  # Not the padded frame 96.
    assert result[-3:, 0, 0, 0].tolist() == [94, 103, 104]
    assert [report['window'] for report in reports] == [0, 1]


def test_static_regions_are_stabilized_and_motion_is_kept():
    frames = np.full((5, 32, 32, 3), 100, np.uint8)
    frames[2, :, :16] = 104  # a static region with a small change
    frames[2:, :, 24:] = 200  # a region that changes
    stable = timeline.stabilize_static_regions(frames)
    assert stable.shape == frames.shape and stable.dtype == np.uint8
    assert stable[2, 16, 4, 0] == 102
    assert stable[3, 16, 28, 0] == 200
    assert stable[1, 16, 28, 0] == 100
    np.testing.assert_array_equal(timeline.stabilize_static_regions(frames[:2]), frames[:2])


def test_rigid_track_samples_between_frames():
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from rigid_motion import RigidTrack, sample_kinematics
    from scene_fixtures import motion, point_payload
    payload, _ = point_payload(2)
    rigid = RigidTrack(payload, motion(payload))
    half = rigid.payload([0, .5, 1])
    np.testing.assert_array_equal(half['points_camera_m'][0], payload['points_camera_m'][0])
    np.testing.assert_allclose(half['points_world_m'][1], payload['points_world_m'][:2].mean(0), atol=1e-12)
    kinematics = sample_kinematics(rigid, half)
    assert kinematics.velocity.shape == (3, 2, 3)
    assert kinematics.point_velocity.shape == (3, 2, 2048, 3)
    np.testing.assert_allclose(kinematics.rotation.numpy(), np.broadcast_to(np.eye(3), (3, 2, 3, 3)), atol=1e-6)


def test_windows_of_a_scene_carry_track_maps_and_kinematics():
    pytest.importorskip("torch")
    pytest.importorskip("scipy")
    from scene_fixtures import motion, point_payload
    payload, background = point_payload(2)
    plan, windows = timeline.prepare_windows(payload, motion(payload), background)
    # One pixel per frame on the 8-pixel image is 104 pixels at 832 x 480.
    assert plan['required'] == [7, 7, 7, 7]
    (window,) = windows
    assert window['track_map'].shape == (16, 29, 30, 52) and window['tail_padding'] == 0
    assert window['kinematics'].velocity.shape == (29, 2, 3)
    assert window['point_trajectory']['points_camera_m'].shape == (29, 2, 2048, 3)
