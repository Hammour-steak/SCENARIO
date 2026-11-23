#!/usr/bin/env python3
"""Blender worker: first-frame depth and object mask from the render meshes.

The scene is rebuilt with the render code of SCENARIO-Data, and one ray per
pixel of the first frame gives the camera depth of the first opaque hit and
whether that hit belongs to an object.
"""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from visual_background import from_depth, save


class _BoundScene(Exception):
    """Carries the bound scene out of ``bind_scene`` in place of writing it."""


def _raise_bound_scene(path, value):
    raise _BoundScene(value)


def bound_json(root: Path, binding: dict) -> dict:
    return json.loads((root / binding["path"]).read_text())


def build_scene(root: Path, job: dict, source: dict, release: dict, trajectory: dict) -> list:
    """Rebuild the render scene with the constructors that rendered the release."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    camera = copy.deepcopy(release["visual"]["camera"])
    adapter = job["adapter_id"]
    if adapter == "generic_rigid":
        binder = importlib.import_module("tools.rendering.bind_pybullet_visuals")
        renderer = importlib.import_module("tools.rendering.render_pybullet_rigid")
        renderer.configure_project_root(root)
        simulation_path = root / job["simulation_record"]
        simulation = json.loads(simulation_path.read_text())
        # Use the released camera, and keep the bound scene instead of writing it.
        with patch.object(binder, "solve_camera", lambda *args, **kwargs: copy.deepcopy(camera)), \
                patch.object(binder, "write_json", _raise_bound_scene):
            try:
                binder.bind_scene(root, root / job["source_metadata"], simulation_path,
                                  Path(simulation["trajectory_path"]),
                                  root / "datasets/scenario_visual_binding", {}, (1280, 720), 1)
            except _BoundScene as bound_scene:
                bound = bound_scene.args[0]
        renderer.setup_scene(bound["visualization"]["render"])
        materials = renderer.build_static_scene(bound, bound["visualization"])
        converter = importlib.import_module("tools.dataset_contract.trajectory_contract")
        dynamic = renderer.add_dynamic_animation(bound,
                    converter.object_trajectory_view(bound, trajectory), materials["dynamic_objects"])
    elif adapter in {"asset_proxy", "billiards"}:
        renderer = importlib.import_module("tools.rendering.render_asset_proxy_scene")
        renderer.configure_project_root(root)
        renderer.setup_scene(source)
        registry = {r["asset_id"]: r for r in bound_json(root, source["registry"])["records"]}
        native = dict(trajectory)
        native["quaternion_xyzw"] = trajectory["quaternion_wxyz"][..., [1, 2, 3, 0]]
        if adapter == "asset_proxy":
            renderer.add_support(source["physics"]["static_support_binding"])
            prop = source["assets"].get("static_prop_asset_id")
            if prop:
                renderer.add_static_prop(registry[prop], source["physics"]["static_prop"])
            native["position_m"] = native["position_m"][:, 0]
            native["quaternion_xyzw"] = native["quaternion_xyzw"][:, 0]
            dynamic = renderer.add_dynamic(registry[source["assets"]["dynamic_asset_id"]], native)
        else:
            billiards = importlib.import_module("tools.rendering.render_billiards_scene")
            meshes = renderer.add_support(source["physics"]["static_support_binding"], include_all_source_meshes=True)
            composition = next(r for r in bound_json(root, source["composition_rules"])["records"]
                               if r["asset_id"] == source["assets"]["support_asset_id"])
            materials = billiards.hidden_ball_materials(meshes, composition["component_policy"])
            roles = [str(r["object_id"]) for r in source["physics"]["initial_states"]]
            dynamic = billiards.add_balls(materials, native, float(source["physics"]["ball_radius_m"]), roles)
        renderer.add_environment(source["render"]["environment"], camera)
        importlib.import_module("tools.rendering.render_billiards_scene").add_camera(camera)
    elif adapter in {"marble_run", "passive_pinball"}:
        suffix = "marble_run" if adapter == "marble_run" else "passive_pinball"
        renderer = importlib.import_module(f"tools.rendering.render_{suffix}_scene")
        renderer.PROJECT_ROOT = Path(job["source_asset_root"])
        renderer.configure_scene(source)
        renderer.add_fixture(source)
        native = dict(trajectory)
        native["quaternion_xyzw"] = trajectory["quaternion_wxyz"][..., [1, 2, 3, 0]]
        constructor = renderer.add_marble if adapter == "marble_run" else renderer.add_ball
        dynamic = [constructor(source, native)]
        renderer.add_camera(camera)
    elif int(trajectory['position_m'].shape[1]) in (2, 3) and source.get('semantics', {}).get('scene_family') in {'billiards', 'marble_run', 'passive_pinball'}:
        shared = importlib.import_module('tools.rendering.specialized_sphere_rendering')
        shared.PROJECT_ROOT = Path(job['source_asset_root'])
        shared.configure_project_root(shared.PROJECT_ROOT)
        shared._setup(source)
        family = source['semantics']['scene_family']
        _, materials = shared._fixture(source, family)
        native = dict(trajectory)
        native['quaternion_xyzw'] = trajectory['quaternion_wxyz'][..., [1, 2, 3, 0]]
        dynamic = shared._add_spheres(source, native, materials, object_count=int(trajectory['position_m'].shape[1]))
        shared._camera(camera)
        shared.add_environment(source['render']['environment'], camera)
    bpy.context.scene.frame_set(1)
    for obj in bpy.context.scene.objects:
        for modifier in obj.modifiers:
            modifier.show_viewport = modifier.show_render
    bpy.context.view_layer.update()
    return dynamic


def opaque_material(material) -> bool:
    """Glass, transparent and refractive materials are not depth targets."""
    if material is None:
        return True
    if getattr(material, "blend_method", "OPAQUE") != "OPAQUE":
        return False
    if material.use_nodes:
        for node in material.node_tree.nodes:
            if node.type in {"BSDF_GLASS", "BSDF_TRANSPARENT", "BSDF_REFRACTION"}:
                return False
            if node.type == "BSDF_PRINCIPLED":
                for name, limit in (("Transmission", 0.0), ("Alpha", 1.0)):
                    socket = node.inputs.get(name)
                    if socket is not None and (socket.is_linked or float(socket.default_value) != limit):
                        return False
    return True


def evaluated_mesh(objects: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import bpy
    vertices, faces, opaque = [], [], []
    offset = 0
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for obj in sorted(objects, key=lambda x: x.name):
        if obj.type != "MESH" or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            xyz = np.array([v.co[:] for v in mesh.vertices], dtype=np.float64)
            matrix = np.asarray(evaluated.matrix_world, dtype=np.float64)
            xyz = xyz @ matrix[:3, :3].T + matrix[:3, 3]
            triangles = np.array([t.vertices[:] for t in mesh.loop_triangles], dtype=np.int64).reshape(-1, 3)
            materials = [opaque_material(m) for m in mesh.materials]
            flags = np.array([materials[t.material_index] if t.material_index < len(materials) else True
                              for t in mesh.loop_triangles], dtype=bool)
            vertices.append(xyz)
            faces.append(triangles + offset)
            opaque.append(flags)
            offset += len(xyz)
        finally:
            evaluated.to_mesh_clear()
    if not vertices:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int64), np.empty(0, dtype=bool)
    return np.concatenate(vertices), np.concatenate(faces), np.concatenate(opaque)


def export(root, job):
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    root = Path(root).resolve()
    source = json.loads((root/job['source_metadata']).read_text())
    release = json.loads((root/job['release_metadata']).read_text())
    with np.load(root/job['trajectory'], allow_pickle=False) as z:
        motion = {k: z[k] for k in z.files}
    with np.load(root/job['point_trajectory'], allow_pickle=False) as z:
        payload = {k: z[k] for k in z.files}
    dynamic = build_scene(root, job, source, release, motion)
    static = [o for o in bpy.context.scene.objects if o.type == 'MESH' and o not in dynamic]
    dv, df, do = evaluated_mesh(dynamic)
    sv, sf, so = evaluated_mesh(static)
    vertices = np.concatenate((dv, sv))
    faces = np.concatenate((df, sf+len(dv)))
    opaque = np.concatenate((do, so))
    bvh = BVHTree.FromPolygons(vertices.tolist(), faces.tolist(), all_triangles=True)
    width, height = map(int, payload['image_size_px'])
    K = np.asarray(payload['camera_intrinsics']); K = K[0] if K.ndim == 3 else K
    C = np.asarray(payload['camera_from_world']); C = C[0] if C.ndim == 3 else C
    world_from_camera = np.linalg.inv(C)
    origin = Vector(world_from_camera[:3, 3])
    meta = json.loads(str(payload['metadata_json'].item()))
    near, far = float(meta.get('clip_start_m', .03)), float(meta.get('clip_end_m', 100.))
    yy, xx = np.indices((height, width))
    rays = np.stack((xx, yy, np.ones_like(xx)), -1).astype(np.float64) @ np.linalg.inv(K).T
    rays[..., 1] *= -1.0  # image down -> camera up
    rays = rays @ world_from_camera[:3, :3].T
    depth = np.zeros((height, width), np.float32)
    foreground = np.zeros((height, width), bool)
    for i, ray in enumerate(rays.reshape(-1, 3)):
        direction = Vector(ray).normalized()
        # Rays start and end at the clip planes.
        length = float(np.linalg.norm(ray))
        start = origin + direction*(near*length)
        location, normal, triangle, distance = bvh.ray_cast(start, direction, (far-near)*length)
        if triangle is None:
            continue
        foreground.flat[i] = triangle < len(df)
        if opaque[triangle]:
            camera_z = float(C[2, :3] @ np.asarray(location) + C[2, 3])
            if near < camera_z < far:
                depth.flat[i] = camera_z
    save(job['output'], from_depth(depth, foreground))
    return {'base_scene_id': job['base_scene_id'], 'path': str(job['output'])}


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', type=Path, required=True)
    p.add_argument('--jobs', type=Path, required=True)
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    sys.path.insert(0, str(args.dataset_root.resolve()))
    for job in json.loads(args.jobs.read_text()):
        print(json.dumps(export(args.dataset_root, job)), flush=True)
