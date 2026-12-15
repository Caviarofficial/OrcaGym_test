"""Test source Panda controls in an offline copy of the OrcaLab-generated model."""

from copy import deepcopy
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb
from scipy.spatial.transform import Rotation

from stage2.candidate import CandidateEnv, PandaOSC
from stage2.physics import OrcaPhysics
from stage3.inputs import write


def export_model(server, output, reference):
    reply = server.LoadLocalEnv(pb.LoadLocalEnvRequest(req_type=pb.LoadLocalEnvRequest.XML_FILE_CONTENT), timeout=8)
    root = ET.fromstring(reply.xml_content)
    output.mkdir(parents=True, exist_ok=True)
    (output / "native.xml").write_bytes(reply.xml_content)
    for asset in root.findall("./asset/*"):
        filename = asset.get("file")
        if filename:
            path = Path(filename)
            if path.name != filename:
                raise ValueError(f"Expected a flat asset filename: {filename}")
            response = server.LoadContentFile(pb.LoadContentFileRequest(file_name=filename), timeout=8)
            if response.status or not response.content:
                raise ValueError(f"OrcaLab did not export {filename}: {response.error_message}")
            (output / path).write_bytes(response.content)
    source = ET.parse(reference.xml)
    names = {joint.get("name") for joint in root.iter("joint")}
    actuators = ET.SubElement(root, "actuator")
    joint_map = {}
    for actuator in source.findall("./actuator/*"):
        source_joint = actuator.attrib["joint"]
        native_joint = "robot0_base_joint_" + source_joint
        if native_joint not in names:
            raise ValueError(f"Missing Panda binding: {native_joint}")
        converted = deepcopy(actuator)
        converted.set("joint", native_joint)
        actuators.append(converted)
        joint_map[source_joint] = native_joint
    link = reference.data.body("robot0_link7")
    site = reference.data.site(reference.metadata["eef_site"])
    frame = link.xmat.reshape(3, 3)
    pos = frame.T @ (site.xpos - link.xpos)
    quat = Rotation.from_matrix(frame.T @ site.xmat.reshape(3, 3)).as_quat(scalar_first=True)
    wrist, = [body for body in root.iter("body") if body.get("name") == "robot0_base_robot0_link7"]
    ET.SubElement(wrist, "site", name=site.name, size=".01",
                  pos=" ".join(map(str, pos)), quat=" ".join(map(str, quat)))
    root.find("./option").set("timestep", ".002")
    destination = output / "cpu-with-panda-controls.xml"
    ET.ElementTree(root).write(destination, encoding="utf-8")
    return destination, joint_map


def check_site_jacobian(physics, site, joints):
    physics.mj_forward()
    start = physics.snapshot()
    indexes = physics.controller_joint_indexes(joints)
    jacobian = physics.mj_jac_site([site])[site]
    finite_linear = []
    finite_angular = []
    for address in indexes["qpos"]:
        states = [start.copy(), start.copy()]
        states[0][1 + address] -= 1e-6
        states[1][1 + address] += 1e-6
        poses = []
        for state in states:
            physics.restore(state)
            poses.append([value.copy() for value in physics.site_pose(site)])
        (left_pos, left_rot), (right_pos, right_rot) = poses
        finite_linear.append((right_pos - left_pos) / 2e-6)
        finite_angular.append(Rotation.from_matrix(right_rot @ left_rot.T).as_rotvec() / 2e-6)
    physics.restore(start)
    expected = np.vstack((jacobian["jacp"], jacobian["jacr"]))[:, indexes["qvel"]]
    observed = np.vstack((np.asarray(finite_linear).T, np.asarray(finite_angular).T))
    np.testing.assert_allclose(observed, expected, rtol=1e-5, atol=1e-7)
    return float(np.abs(observed - expected).max())


def advance_action(physics, osc, action, arms, fingers, limits, finger_limits, gripper_speed, gripper):
    torque_log = []
    for step in range(25):
        physics.mj_forward()
        if step == 0:
            osc.set_goal(action[:6])
        torque = np.clip(osc.run_controller(), *limits)
        physics.set_actuators(arms, torque)
        gripper = np.clip(gripper + np.array([-1, 1]) * gripper_speed * np.sign(action[6]), -1, 1)
        physics.set_actuators(fingers, finger_limits.mean(axis=1) + np.ptp(finger_limits, axis=1) * .5 * gripper)
        physics.advance()
        torque_log.append(torque.tolist())
    return gripper, torque_log


def probe(server, output, bundle):
    reference = CandidateEnv(bundle, camera_size=0)
    try:
        reference.reset(0)
        reference.set_init_state(reference.initial["official"][0])
        xml, mapping = export_model(server, output, reference)
        physics = OrcaPhysics(xml)
        try:
            original = server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4)
            state = np.r_[0, original.qpos, original.qvel]
            names = reference.metadata
            joints = [mapping[name] for name in names["arm_joints"]]
            arms, fingers = names["arm_actuators"], names["finger_actuators"]
            limits = physics.actuator_limits(arms).T
            finger_limits = physics.actuator_limits(fingers)
            physics.restore(state)
            jacobian_error = check_site_jacobian(physics, names["eef_site"], joints)
            results = []
            for action in np.vstack((np.zeros(7), np.eye(7) * .2, -np.eye(7) * .2)):
                physics.restore(state)
                config = dict(names["controller"])
                config.update(sim=physics, eef_name=names["eef_site"],
                              joint_indexes=physics.controller_joint_indexes(joints), actuator_range=limits)
                osc = PandaOSC(**config)
                _, torque_log = advance_action(physics, osc, action, arms, fingers, limits, finger_limits,
                                               names["gripper_speed"], np.zeros(2))
                np.testing.assert_allclose(physics.time, .05, atol=1e-8, rtol=0)
                assert np.isfinite(physics.snapshot()).all()
                results.append(dict(action=action.tolist(), time=physics.time,
                                    torque=torque_log, final_state=physics.snapshot().tolist()))
            write(output / "control.json", dict(backend="offline-mujoco", actuator_count=physics.model.nu,
                                                 mapping=mapping, samples=results,
                                                 maximum_jacobian_finite_difference_error=jacobian_error))
        finally:
            physics.close()
    finally:
        reference.close()
