"""Compare fixed LIBERO actions on the recovered OrcaLab model, using the CPU host."""

import argparse
from pathlib import Path

import mujoco
import numpy as np

from stage2.candidate import CandidateEnv, PandaOSC
from stage2.physics import OrcaPhysics
from stage3.goals import GoalPredicates
from stage3.inputs import read, write
from stage3.orcalab_cpu_actuators import advance_action
from stage3.rigid_inertia import welded_inertia


def binding(source, target):
    names = [target.joint(i).name for i in range(target.njnt)]
    pairs = []
    for i in range(source.njnt):
        name = source.joint(i).name
        kind = source.jnt_type[i]
        body = source.body(int(source.jnt_bodyid[i])).name
        if kind == 0:
            matches = [value for value in names if value == f"{body}_{body}_freejoint"]
        else:
            matches = [value for value in names if value.endswith("_joint_" + name)]
        native, = matches
        j = target.joint(native).id
        if target.jnt_type[j] != kind:
            raise ValueError(f"Joint type changed for {name}")
        pairs.append((name, native, 7 if kind == 0 else 1, 6 if kind == 0 else 1))
    return pairs


def transfer(source, target, pairs, qpos, qvel):
    for name, native, nq, nv in pairs:
        src_q, src_v = source.joint(name).qposadr.item(), source.joint(name).dofadr.item()
        dst_q, dst_v = target.model.joint(native).qposadr.item(), target.model.joint(native).dofadr.item()
        target.data.qpos[dst_q:dst_q + nq] = qpos[src_q:src_q + nq]
        target.data.qvel[dst_v:dst_v + nv] = qvel[src_v:src_v + nv]


class PredicateState:
    def __init__(self, physics, names, pairs):
        self.physics = physics
        self.joints = {source: native for source, native, _, _ in pairs}
        geoms = {name.rsplit("_", 5)[0]: name
                 for name in (physics.model.geom(i).name for i in range(physics.model.ngeom))}
        self.geoms = {}
        for item in names["objects"].values():
            for name in item["contact_geoms"]:
                key = f'{item["body"]}_collision_{name}'
                if key in geoms:
                    self.geoms[name] = geoms[key]

    def joint_position(self, name):
        return self.physics.joint_position(self.joints[name])

    def body_position(self, name):
        return self.physics.body_position(f"{name}_{name}")

    def has_contact(self, left, right):
        return self.physics.has_contact([self.geoms[n] for n in left], [self.geoms[n] for n in right])


def restore_rigid_wrist(source, native):
    """Restore inertias of source hand bodies merged into imported Panda link7."""
    anchor = source.model.body("robot0_link7").id
    bodies, mass, center, moments, orientation = welded_inertia(source.model, source.data, anchor)
    target = native.model.body("robot0_base_robot0_link7").id
    old_mass = float(native.model.body_mass[target])
    native.model.body_mass[target] = mass
    native.model.body_ipos[target] = center
    native.model.body_inertia[target] = moments
    native.model.body_iquat[target] = orientation
    mujoco.mj_setConst(native.model, native.data)
    return dict(source_bodies=[source.model.body(index).name for index in bodies],
                imported_mass=old_mass, restored_mass=mass)


def align_finger_origins(source, native):
    """Test the effect of the imported finger's body-origin displacement."""
    corrections = {}
    for name in ("gripper0_leftfinger", "gripper0_rightfinger"):
        old = source.model.body(name).id
        new = native.model.body(f"robot0_base_{name}").id
        parent = int(native.model.body_parentid[new])
        frame = native.data.xmat[parent].reshape(3, 3)
        delta = frame.T @ (source.data.xpos[old] - native.data.xpos[new])
        native.model.body_pos[new] += delta
        corrections[name] = delta.tolist()
    native.mj_forward()
    return corrections


def align_inertial_frames(source, native, site_name):
    """Express source inertial frames in the imported link coordinate systems."""
    rows = []
    for name in [*(f"robot0_link{i}" for i in range(1, 8)), "gripper0_leftfinger", "gripper0_rightfinger"]:
        src = source.model.body(name).id
        dst = native.model.body(f"robot0_base_{name}").id
        bodies, mass, center, moments, quaternion = welded_inertia(source.model, source.data, src)
        source_rotation = source.data.xmat[src].reshape(3, 3)
        native_rotation = native.data.xmat[dst].reshape(3, 3)
        center_world = source.data.xpos[src] + source_rotation @ center
        rotation = native_rotation.T @ source_rotation
        offset = native_rotation.T @ (center_world - native.data.xpos[dst])
        basis = np.empty(9)
        mujoco.mju_quat2Mat(basis, quaternion)
        orientation = np.empty(4)
        mujoco.mju_mat2Quat(orientation, np.ascontiguousarray(rotation @ basis.reshape(3, 3)).ravel())
        rows.append(dict(body=name, welded_bodies=[source.model.body(i).name for i in bodies],
                         old_mass=float(native.model.body_mass[dst]), mass=mass,
                         com_shift_m=float(np.linalg.norm(native.model.body_ipos[dst] - offset))))
        native.model.body_ipos[dst] = offset
        native.model.body_mass[dst] = mass
        native.model.body_inertia[dst] = moments
        native.model.body_iquat[dst] = orientation
    site = native.model.site(site_name).id
    owner = int(native.model.site_bodyid[site])
    frame = native.data.xmat[owner].reshape(3, 3)
    source_position, source_rotation = source.physics.site_pose(site_name)
    native.model.site_pos[site] = frame.T @ (source_position - native.data.xpos[owner])
    site_quat = np.empty(4)
    mujoco.mju_mat2Quat(site_quat, np.ascontiguousarray(frame.T @ source_rotation).ravel())
    native.model.site_quat[site] = site_quat
    snapshot = native.snapshot()
    mujoco.mj_setConst(native.model, native.data)
    native.restore(snapshot)
    return rows


def replay(resources, recovered, entry, output, restore_wrist_inertia=False, align_frames=False, align_fingers=False):
    task, episode = entry["task"], entry["episode"]
    source = CandidateEnv((resources / entry["scene"]).parent, demo=episode, camera_size=0)
    native = None
    try:
        native = OrcaPhysics(recovered / task / "offline-controls/cpu-with-panda-controls.xml")
        with np.load(resources / entry["payload"], allow_pickle=False) as data:
            initial, actions = data["state"], data["actions"]
        source.reset(0)
        source.set_init_state(initial)
        wrist = restore_rigid_wrist(source, native) if restore_wrist_inertia else None
        pairs = binding(source.model, native.model)
        transfer(source.model, native, pairs, source.data.qpos, source.data.qvel)
        native.data.time = source.data.time
        start_clock = native.time
        native.mj_forward()
        names = source.metadata
        finger_origins = align_finger_origins(source, native) if align_fingers else None
        alignment = align_inertial_frames(source, native, names["eef_site"]) if align_frames else None
        world = PredicateState(native, names, pairs)
        predicates = GoalPredicates(world, names)
        arms, fingers = names["arm_actuators"], names["finger_actuators"]
        limits = native.actuator_limits(arms).T
        finger_limits = native.actuator_limits(fingers)
        config = dict(names["controller"])
        config.update(sim=native, eef_name=names["eef_site"],
                      joint_indexes=native.controller_joint_indexes([world.joints[n] for n in names["arm_joints"]]),
                      actuator_range=limits)
        osc = PandaOSC(**config)
        source_joints = source.physics.controller_joint_indexes(names["arm_joints"])["qvel"]
        native_joints = native.controller_joint_indexes([world.joints[n] for n in names["arm_joints"]])["qvel"]
        source_mass = source.physics.mj_fullM()[np.ix_(source_joints, source_joints)]
        native_mass = native.mj_fullM()[np.ix_(native_joints, native_joints)]
        source_bias = source.data.qfrc_bias[source_joints]
        native_bias = native.data.qfrc_bias[native_joints]
        pads = {}
        for index in (1, 2):
            pad = f"gripper0_finger{index}_pad_collision"
            native_name, = [native.model.geom(i).name for i in range(native.model.ngeom)
                            if native.model.geom(i).name.startswith(f"robot0_base_collision_{pad}_")]
            left = source.data.geom(pad).xpos
            right = native.data.geom(native_name).xpos
            pads[pad] = float(np.linalg.norm(left - right))
        initial_dynamics = dict(arm_mass_matrix_max_delta=float(np.abs(source_mass - native_mass).max()),
                                arm_bias_force_max_delta=float(np.abs(source_bias - native_bias).max()))
        gripper = np.zeros(2)
        rows = []
        with np.load(resources / entry["reference_trace"], allow_pickle=False) as reference:
            for step in range(len(reference["states"])):
                actual = [bool(predicates.evaluate(goal)) for goal in names["goals"]]
                pose = native.site_pose(names["eef_site"])[0].copy()
                joints = np.concatenate([native.data.joint(name).qpos.copy() for _, name, _, _ in pairs])
                row = dict(step=step, clock_seconds=native.time,
                           position_max_delta=float(np.abs(pose - reference["robot0_eef_pos"][step]).max()),
                           joint_position_max_delta=float(np.abs(joints - reference["states"][step, 1:1 + source.model.nq]).max()),
                           actuator_max_delta=float(np.abs(native.data.ctrl - reference["ctrl"][step]).max()),
                           expected_success=bool(reference["predicates"][step]), success=all(actual),
                           predicates=actual, contact_count=native.data.ncon)
                rows.append(row)
                if all(actual) or step + 1 == len(reference["states"]):
                    break
                gripper, _ = advance_action(native, osc, actions[step], arms, fingers, limits, finger_limits,
                                            names["gripper_speed"], gripper)
                assert np.isfinite(native.snapshot()).all()
        np.testing.assert_allclose(native.time - start_clock, .05 * rows[-1]["step"], rtol=0, atol=1e-8)
        first = {field: next((row["step"] for row in rows if row[field] > 1e-6), None)
                 for field in ("position_max_delta", "joint_position_max_delta", "actuator_max_delta")}
        first["predicate"] = next((row["step"] for row in rows if row["success"] != row["expected_success"]), None)
        summary = dict(task=task, episode=episode, backend="offline-mujoco", steps=rows[-1]["step"],
                       reference_steps=entry["reference_steps"], success=rows[-1]["success"],
                       reference_success=entry["reference_success"], first_difference=first, initial_dynamics=initial_dynamics, wrist_inertia=wrist,
                       aligned_inertial_frames=alignment, finger_origin_corrections_m=finger_origins,
                       initial_pad_position_error_m=pads)
        write(output / f"{task}-{episode}.json", dict(summary=summary, joint_map=pairs, samples=rows))
        return summary
    finally:
        source.close()
        if native is not None:
            native.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("resources", "recovered", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--restore-wrist-inertia", action="store_true")
    parser.add_argument("--align-inertial-frames", action="store_true")
    parser.add_argument("--align-finger-origins", action="store_true")
    args = parser.parse_args()
    if args.align_finger_origins and not args.align_inertial_frames:
        parser.error("--align-finger-origins requires --align-inertial-frames")
    if args.align_inertial_frames and args.restore_wrist_inertia:
        parser.error("Choose one inertial correction for the comparison")
    demos = read(args.resources / "stage3/demonstrations.json")["trials"]
    report = [replay(args.resources, args.recovered, row, args.output, args.restore_wrist_inertia, args.align_inertial_frames, args.align_finger_origins) for row in demos]
    write(args.output / "summary.json", report)
    for row in report:
        print(row)
