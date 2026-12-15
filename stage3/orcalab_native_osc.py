"""Drive the imported Panda through the public OrcaLab dynamics service."""

from types import SimpleNamespace

import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb

from stage2.candidate import CandidateEnv, PandaOSC
from stage3.goals import GoalPredicates
from stage3.orcalab_contact_probe import NamedContactState


class OrcaLabOSC:
    def __init__(self, server, reference):
        self.server = server
        self.name = reference.metadata["eef_site"]
        self.model = self.call("QueryModelInfo")
        self.opt = self.call("QueryOptConfig")
        self.link, = [body for body in self.call("QueryAllBodies").body_info
                      if body.name == "robot0_base_robot0_link7"]
        self.joints = {joint.name: joint for joint in self.call("QueryAllJoints").joint_info}
        self.actuators = list(self.call("QueryAllActuators").ActuatorDataList)
        metadata = reference.metadata
        self.arm = ["robot0_base_joint_" + name for name in metadata["arm_joints"]]
        self.arm_ids, self.finger_ids = [
            [self.actuator_id("robot0_base_" + name) for name in metadata[key]]
            for key in ("arm_actuators", "finger_actuators")]
        self.limits = np.array([entry.actuator_ctrlrange for entry in self.actuators])
        if self.opt.timestep != .002 or self.model.nu != len(self.actuators):
            raise ValueError("OrcaLab reported an unexpected timestep or actuator count")
        self.saved_state = self.call("QueryAllQposQvelQacc")
        self.restore(reference)
        p, r = self.link_pose()
        ref_pos, ref_rot = reference.physics.site_pose(self.name)
        self.local = r.T @ (ref_pos - p)
        self.rotation = r.T @ ref_rot

    def call(self, method, **fields):
        return getattr(self.server, method)(getattr(pb, method + "Request")(**fields), timeout=5)

    def actuator_id(self, name):
        idx, = [i for i, actuator in enumerate(self.actuators) if actuator.ActuatorName == name]
        return idx

    def restore(self, reference):
        q, v = list(self.saved_state.qpos), list(self.saved_state.qvel)
        for index in range(reference.model.njnt):
            original = reference.model.joint(index)
            body = reference.model.body(int(reference.model.jnt_bodyid[index])).name
            if int(reference.model.jnt_type[index]) == 0:
                joint = self.joints[f"{body}_{body}_freejoint"]
            else:
                joint, = [entry for name, entry in self.joints.items() if name.endswith("_joint_" + original.name)]
            pos = joint.qpos_idx_start
            vel = joint.qvel_idx_start
            position = reference.data.joint(index).qpos.tolist()
            velocity = reference.data.joint(index).qvel.tolist()
            q[pos:pos + len(position)] = position
            v[vel:vel + len(velocity)] = velocity
        self.call("SetQpos", qpos=q)
        self.call("SetQvel", qvel=v)
        self.call("SetCtrl", ctrl=[0.0] * self.model.nu)
        self.mj_forward()
        np.testing.assert_allclose(self.data.qpos, q, atol=1e-8, rtol=0)
        np.testing.assert_allclose(self.data.qvel, v, atol=1e-8, rtol=0)

    def mj_forward(self):
        self.call("MJ_Forward")
        data = self.call("QueryAllQposQvelQacc")
        bias = self.call("QueryQfrcBias")
        self.data = SimpleNamespace(qpos=np.asarray(data.qpos), qvel=np.asarray(data.qvel),
                                    qfrc_bias=np.asarray(bias.qfrc_bias))

    def link_pose(self):
        link, = self.call("QueryBodyPosMatQuat", body_name_list=[self.link.name]).body_pos_mat_quat_list
        return np.array(link.pos), np.array(link.mat).reshape(3, 3)

    def query_site_pos_and_mat(self, names):
        if list(names) != [self.name]:
            raise ValueError(f"Unknown Panda site: {names}")
        p, r = self.link_pose()
        return {self.name: dict(xpos=p + r @ self.local, xmat=r @ self.rotation)}

    def mj_jac_site(self, names):
        point = self.query_site_pos_and_mat(names)[self.name]["xpos"]
        jac, = self.call("MJ_Jac", body_point_list=[{"body": self.link.id, "point": point}],
                         compute_jacp=True, compute_jacr=True).jac_results
        return {self.name: dict(jacp=np.asarray(jac.jacp), jacr=np.asarray(jac.jacr))}

    def mj_fullM(self):
        return np.array(self.call("CalcFullMassMatrix").full_mass_matrix).reshape(self.model.nv, self.model.nv)

    def query_joint_qpos(self, names):
        return {name: self.data.qpos[[self.joints[name].qpos_idx_start]] for name in names}

    def query_joint_qvel(self, names):
        return {name: self.data.qvel[[self.joints[name].qvel_idx_start]] for name in names}

    def control(self, metadata):
        limits = self.limits[self.arm_ids].T
        indexes = dict(joints=self.arm, qpos=[self.joints[n].qpos_idx_start for n in self.arm],
                       qvel=[self.joints[n].qvel_idx_start for n in self.arm])
        config = dict(metadata["controller"])
        config.update(sim=self, eef_name=self.name, joint_indexes=indexes, actuator_range=limits)
        return PandaOSC(**config), limits


def step_action(world, osc, limits, metadata, action, gripper, record=None):
    finger_limits = world.limits[world.finger_ids]
    for step in range(25):
        if step == 0:
            osc.set_goal(action[:6])
        ctrl = np.zeros(world.model.nu)
        torque = np.clip(osc.run_controller(), *limits)
        ctrl[world.arm_ids] = torque
        gripper = np.clip(gripper + np.array([-1, 1]) * metadata["gripper_speed"] * np.sign(action[6]), -1, 1)
        ctrl[world.finger_ids] = finger_limits.mean(axis=1) + np.ptp(finger_limits, axis=1) * .5 * gripper
        world.call("SetCtrl", ctrl=ctrl)
        world.call("MJ_Step", nstep=1)
        world.mj_forward()
        forces = np.asarray(world.call("QueryActuatorForce").actuator_force)
        np.testing.assert_allclose(forces[world.arm_ids], torque, atol=.002, rtol=0)
        if not np.isfinite(world.data.qpos).all():
            raise ValueError("Nonfinite native qpos after stepping")
        if record is not None:
            record.append(dict(index=step + 1, commanded=ctrl.tolist(),
                               actuator_force=forces.tolist(), qpos=world.data.qpos.tolist()))
    return gripper, ctrl


def replay_demo(server, bundle, demo, reference_path):
    reference = CandidateEnv(bundle, demo=demo, camera_size=0)
    try:
        with np.load(bundle / f"demo_{demo}.npz", allow_pickle=False) as payload:
            initial, actions = payload["state"], payload["actions"]
        reference.reset(0)
        reference.set_init_state(initial)
        world = OrcaLabOSC(server, reference)
        query = NamedContactState(server, reference.metadata)
        evaluator = GoalPredicates(query, reference.metadata)
        joints = world.joints
        named = {name: joint for name in reference.metadata["joint_names"]
                 for qualified, joint in joints.items() if qualified.endswith("_joint_" + name)}
        osc, limits = world.control(reference.metadata)
        gripper = np.zeros(2)
        controls = np.zeros(world.model.nu)
        samples = []
        with np.load(reference_path, allow_pickle=False) as baseline:
            reference_final = bool(baseline["predicates"][-1])
            for step in range(len(baseline["states"])):
                query.refresh()
                for name, joint in named.items():
                    query.scalar_joints[name] = world.data.qpos[joint.qpos_idx_start]
                verdict = [bool(evaluator.evaluate(item)) for item in reference.metadata["goals"]]
                p = world.query_site_pos_and_mat([world.name])[world.name]["xpos"]
                actual_ctrl = controls[world.arm_ids + world.finger_ids]
                expected_success = bool(baseline["predicates"][step])
                source_state = baseline["states"][step]
                source_delta = max(abs(world.data.qpos[joint.qpos_idx_start] -
                                       source_state[1 + reference.model.joint(name).qposadr.item()])
                                   for name, joint in named.items())
                contact_checks = {}
                on_goals = [(left, right) for verb, left, *args in reference.metadata["goals"]
                            if verb == "on" for right in args if right in reference.metadata["objects"]]
                if on_goals:
                    reference.restore(source_state)
                    for left, right in on_goals:
                        contact_checks[f"{left}:{right}"] = dict(
                            native=bool(evaluator.contact(left, right)),
                            reference=bool(reference.predicates.contact(left, right)))
                samples.append(dict(step=step, success=all(verdict), expected_success=expected_success,
                                    predicates=verdict, contact_count=len(query.contacts), contact_checks=contact_checks,
                                    named_scalar_joint_max_delta=float(source_delta),
                                    eef_position_delta_m=float(np.linalg.norm(p - baseline["robot0_eef_pos"][step])),
                                    actuator_max_delta=float(np.abs(actual_ctrl - baseline["ctrl"][step]).max())))
                if all(verdict) or step + 1 == len(baseline["states"]):
                    break
                gripper, controls = step_action(world, osc, limits, reference.metadata, actions[step], gripper)
        first = {field: next((row["step"] for row in samples if row[field] > 1e-6), None)
                 for field in ("actuator_max_delta", "named_scalar_joint_max_delta", "eef_position_delta_m")}
        first["predicate"] = next((row["step"] for row in samples if row["success"] != row["expected_success"]), None)
        first["contact"] = next((row["step"] for row in samples if any(
            values["native"] != values["reference"] for values in row["contact_checks"].values())), None)
        return dict(episode=demo, steps=step, success=samples[-1]["success"],
                    reference_success=reference_final, first_predicate_difference=first["predicate"],
                    first_difference=first, samples=samples)
    finally:
        reference.close()


def exercise(server, bundle, report):
    reference = CandidateEnv(bundle, camera_size=0)
    try:
        reference.reset(0)
        reference.set_init_state(reference.initial["official"][0])
        world = OrcaLabOSC(server, reference)
        report["actuators"] = [a.ActuatorName for a in world.actuators]
        report["samples"] = []
        for action in np.vstack((np.zeros(7), np.eye(7) * .2, -np.eye(7) * .2)):
            world.restore(reference)
            osc, limits = world.control(reference.metadata)
            joint_indexes = [world.joints[n].qpos_idx_start for n in world.arm]
            initial = world.data.qpos[joint_indexes].copy()
            sample = dict(action=action.tolist(), steps=[])
            report["samples"].append(sample)
            step_action(world, osc, limits, reference.metadata, action, np.zeros(2), sample["steps"])
            sample["panda_arm_motion_max_delta_rad"] = float(np.abs(world.data.qpos[joint_indexes] - initial).max())
            sample["panda_arm_motion_observed"] = sample["panda_arm_motion_max_delta_rad"] > 1e-7
    finally:
        reference.close()
