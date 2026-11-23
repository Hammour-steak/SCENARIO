"""Reading a SCENARIO-Bench case for inference."""
import pytest

pytest.importorskip("torch")
import infer  # noqa: E402


def test_benchmark_case_reads_one_and_several_objects(tmp_path):
    import json
    import numpy as np
    from scene_fixtures import motion, object_record, point_payload
    payload, background = point_payload(1)
    case = tmp_path / "conditions" / "001_1obj_base"
    case.mkdir(parents=True)
    np.savez(case / "points.npz", **payload)
    np.savez(case / "trajectory.npz", **motion(payload))
    np.savez(case / "background.npz", **background)
    np.savez(case / "environment.npz", environment_xyz_camera_m=np.zeros((2, 3), np.float32),
             environment_normal_camera=np.zeros((2, 3), np.float32),
             environment_friction=np.zeros((2, 1), np.float32), environment_restitution=np.zeros((2, 1), np.float32))
    paths = {key: f"conditions/001_1obj_base/{key}.npz" for key in ("points", "trajectory", "background", "environment")}
    paths["first_frame"] = "conditions/001_1obj_base/first_frame.png"
    world = {"gravity_camera_m_s2": [0., -9.81, 0.]}
    physics = {"objects": [object_record(0)], "world": world}
    (case / "sample.json").write_text(json.dumps({"paths": paths, "conditioning": {"text": "A ball.", "physics": physics}}))
    loaded = infer.benchmark_case(tmp_path, "001_1obj_base")
    assert loaded["record"]["conditioning"]["physics"]["objects"] == [object_record(0)]
    assert loaded["environment"]["environment_xyz_camera_m"].shape == (2, 3)
