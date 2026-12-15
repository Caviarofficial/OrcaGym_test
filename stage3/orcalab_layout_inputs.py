"""Prepare native scene actor transforms from the official seed-zero state."""

import argparse
from pathlib import Path

from scipy.spatial.transform import Rotation
import mujoco
import numpy as np

from stage2.candidate import CAMERAS, CandidateEnv
from stage2.replay import TASKS
from stage3.inputs import read, write


def build(resources, seed, import_variant, suffix):
    stage = resources / "stage3"
    trials = read(stage / "trials.json")["trials"]
    models = read(stage / "assets/catalog/catalog.json")["models"]
    for task in TASKS:
        row = next(row for row in trials if row["task"] == task and row["initial_index"] == seed)
        env = CandidateEnv(resources / row["bundle"], camera_size=0)
        try:
            env.reset(0)
            env.set_init_state(env.initial["official"][seed])
            actors = []
            for item in models:
                body, asset = item["source_body"], item["id"]
                data = env.data.body(body)
                result = read(stage / f"platform/{import_variant}/{asset}.json")
                path, = result["engine_registered_paths"]
                joints = []
                root = env.model.body(body).id
                for index in range(env.model.njnt):
                    joint = env.model.joint(index)
                    kind = joint.type.item()
                    if kind not in (mujoco.mjtJoint.mjJNT_SLIDE, mujoco.mjtJoint.mjJNT_HINGE):
                        continue
                    owner = joint.bodyid.item()
                    parent = owner
                    while parent and parent != root:
                        parent = env.model.body_parentid[parent]
                    if parent != root:
                        continue
                    raw = env.data.joint(joint.name).qpos.item()
                    dof = joint.dofadr.item()
                    joints.append(dict(name=joint.name, entity=env.model.body(owner).name,
                                       initQpos=float(np.degrees(raw)) if kind == mujoco.mjtJoint.mjJNT_HINGE else raw,
                                       qpos_si=raw, damping=float(env.model.dof_damping[dof]),
                                       armature=float(env.model.dof_armature[dof]),
                                       frictionloss=float(env.model.dof_frictionloss[dof])))
                actors.append(dict(name=body, asset=path, position=data.xpos.tolist(), joints=joints,
                                   rotation=Rotation.from_quat(data.xquat, scalar_first=True)
                                   .as_euler("xyz", degrees=True).tolist()))
            cameras = {}
            for name in CAMERAS:
                data = env.data.camera(name)
                model = env.model.camera(name)
                parent = env.model.body(model.bodyid.item()).name
                cameras[name] = dict(position=data.xpos.tolist(), rotation=data.xmat.tolist(),
                                     parent=parent, local_position=model.pos.tolist(),
                                     local_rotation_wxyz=model.quat.tolist(), fovy=model.fovy.item())
            write(stage / f"platform/{task}-seed{seed}{suffix}-actors.json", dict(actors=actors, cameras=cameras, seed=seed))
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("--seed", type=int, choices=(0, 1), default=0)
    parser.add_argument("--import-variant", default="geometry-import")
    parser.add_argument("--suffix", default="")
    args = parser.parse_args()
    build(args.resources, args.seed, args.import_variant, args.suffix)
