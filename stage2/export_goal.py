"""Export portable LIBERO scenes and official states in the reference environment."""

import argparse
import codecs
import hashlib
import io
import json
import pickle
import re
import runpy
import shutil
import subprocess
import xml.etree.ElementTree as ET
from importlib.metadata import distribution, version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from numpy._core.multiarray import _reconstruct

from bridge import CHECKOUT, COMMIT, LIBERO, localize_scene
from prepare_demos import REVISION, TASKS, prepare
import robosuite
from libero.libero.envs.env_wrapper import ControlEnv


class InitialStateReader(pickle.Unpickler):
    """The pinned LIBERO assets store a NumPy array in a legacy torch ZIP."""

    def find_class(self, module, name):
        globals_ = {
            ("numpy.core.multiarray", "_reconstruct"): _reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("_codecs", "encode"): codecs.encode,
        }
        if (module, name) not in globals_:
            raise pickle.UnpicklingError(f"Unexpected state serialization: {module}.{name}")
        return globals_[module, name]


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_initial_states(source, size):
    with ZipFile(source) as archive:
        states = InitialStateReader(io.BytesIO(archive.read("archive/data.pkl"))).load()
    if (states.ndim != 2 or not len(states) or states.shape[1] != size) or states.dtype != np.float64 or not np.isfinite(states).all():
        raise ValueError(f"Invalid official states in {source}")
    return states


def portable_xml(xml, output, root):
    tree = ET.fromstring(xml)
    roots = {
        "robosuite": Path(robosuite.__file__).parent / "models/assets",
        "libero": LIBERO / "assets",
    }
    compiler = tree.find("compiler")
    if compiler is not None:
        for key in ("assetdir", "meshdir", "texturedir"):
            compiler.attrib.pop(key, None)
    for node in tree.iter():
        if "file" not in node.attrib:
            continue
        source = Path(node.get("file")).resolve(strict=True)
        package, base = next((key, base.resolve()) for key, base in roots.items()
                             if source.is_relative_to(base.resolve()))
        relative = Path("assets", package, source.relative_to(base))
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        node.set("file", "../" + relative.as_posix())
    ET.ElementTree(tree).write(output, encoding="utf-8")


def describe(env):
    robot = env.robots[0]
    model = env.sim.model
    objects = {}
    for name, obj in {**env.fixtures_dict, **env.objects_dict}.items():
        properties = obj.object_properties
        objects[name] = {
            "body": obj.root_body,
            "object_type": type(obj).__name__,
            "contact_geoms": obj.contact_geoms,
            "joints": obj.joints,
            "articulation": properties.get("articulation", {}),
            "visual_sites": properties["vis_site_names"],
        }
    sites = {
        name: dict(parent=site.parent_name, size=np.asarray(site.size).tolist(),
                   joints=site.joints, under=hasattr(site, "under"),
                   site_class=type(site).__name__)
        for name, site in env.object_sites_dict.items()
    }
    controller = {key: value for key, value in robot.controller_config.items()
                  if key not in {"sim", "joint_indexes", "actuator_range",
                                 "eef_rot_offset"}}
    return dict(
        goals=env.parsed_problem["goal_state"], objects=objects, sites=sites,
        joint_names=list(model.joint_names),
        qpos_addresses=model.jnt_qposadr.tolist(), qvel_addresses=model.jnt_dofadr.tolist(),
        body_names=list(model.body_names),
        arm_joints=list(robot.robot_joints), finger_joints=list(robot.gripper.joints),
        arm_actuators=list(robot.robot_model.actuators), finger_actuators=list(robot.gripper.actuators),
        eef_site=robot.gripper.important_sites["grip_site"], eef_body=robot.robot_model.eef_name,
        gripper_speed=robot.gripper.speed, controller=controller,
        show_sites=list(env.visualization_sites_list),
    )


def export(root, seed, trials, suite="libero_goal"):
    revision = subprocess.check_output(["git", "-C", str(CHECKOUT), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != COMMIT:
        raise ValueError(f"Expected LIBERO {COMMIT}, got {revision}")
    if trials < 1:
        raise ValueError("At least one reference reset must be exported")
    registry = runpy.run_path(str(LIBERO / "benchmark/libero_suite_task_map.py"))["libero_task_map"]
    if suite == "all":
        selected = registry
    elif suite == "standard":
        selected = {name: tasks for name, tasks in registry.items() if name != "libero_90"}
    else:
        selected = {suite: registry[suite]}
    tasks = {name: group for group, names in selected.items() for name in names}
    if len(tasks) != sum(map(len, selected.values())):
        raise ValueError("Repeated task names in the selected registry")
    for name, group in tasks.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        bddl = LIBERO / "bddl_files" / group / f"{name}.bddl"
        source = LIBERO / "init_files" / group / f"{name}.pruned_init"
        wrapper = ControlEnv(str(bddl), has_offscreen_renderer=False, use_camera_obs=False)
        env = wrapper.env
        try:
            env.seed(seed)
            env.reset()
            model = env.sim.model
            states = read_initial_states(source, 1 + model.nq + model.nv)
            metadata = describe(env)
            scenario = re.match(r"(.+_SCENE\d+)_", name)
            metadata.update(name=name, suite=group, problem=type(env).__name__,
                            scenario=scenario[1] if scenario else None,
                            language=re.sub(r"^.*?_SCENE\d+_", "", name).replace("_", " "),
                            seed=seed,
                            initial_state_sha256=digest(source), bddl_sha256=digest(bddl),
                            reset_trials=trials)
            portable_xml(env.model.get_xml(), folder / "scene.xml", root)
            shutil.copyfile(bddl, folder / "task.bddl")
            shutil.copyfile(source, folder / "official.pruned_init")
            rows = []
            for index in range(trials):
                if index:
                    env.reset()
                model = env.sim.model
                rows.append((env.sim.get_state().flatten(), model.body_pos.copy(),
                             model.body_quat.copy(), model.site_rgba.copy(),
                             env.robots[0].controller.initial_joint.copy()))
            reset, body_pos, body_quat, rgba, nullspace = map(np.stack, zip(*rows))
            np.savez_compressed(folder / "initial.npz", official=states, reset=reset,
                                body_pos=body_pos, body_quat=body_quat, rgba=rgba,
                                nullspace=nullspace)
            (folder / "task.json").write_text(json.dumps(metadata, indent=2) + "\n")
            if name in TASKS:
                for episode in (0, 1):
                    with np.load(prepare(name, episode)) as demo:
                        portable_xml(localize_scene(str(demo["xml"])),
                                     folder / f"demo_{episode}.xml", root)
                        np.savez_compressed(folder / f"demo_{episode}.npz",
                                            state=demo["state"], actions=demo["actions"])
            print(name, len(states), flush=True)
        finally:
            env.close()
    licenses = root / "licenses"
    licenses.mkdir(exist_ok=True)
    shutil.copyfile(CHECKOUT / "LICENSE", licenses / "LIBERO.txt")
    (licenses / "robosuite.txt").write_text(distribution("robosuite").read_text("LICENSE"))
    files = sorted(file for file in root.rglob("*")
                   if file.is_file() and file != root / "manifest.json")
    manifest = dict(libero_revision=COMMIT, dataset_revision=REVISION, tasks=list(tasks), suites=selected,
                    versions={package: version(package)
                              for package in ("robosuite", "orca-gym", "mujoco")},
                    sha256={str(file.relative_to(root)): digest(file) for file in files})
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--suite", default="libero_goal", choices=[
        "libero_goal", "libero_spatial", "libero_object", "libero_10", "libero_90", "standard", "all"
    ])
    args = parser.parse_args()
    export(args.output, args.seed, args.trials, args.suite)
