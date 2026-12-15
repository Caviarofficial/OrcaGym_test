"""Test a named Panda end-effector point using public body and Jacobian RPCs."""

import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb
from scipy.spatial.transform import Rotation

from stage2.candidate import CandidateEnv


def probe(server, bundle):
    def call(method, **fields):
        request = getattr(pb, method + "Request")(**fields)
        return getattr(server, method)(request, timeout=5)

    def place(values):
        call("SetQpos", qpos=values)
        call("MJ_Forward")

    def native_body():
        body, = call("QueryBodyPosMatQuat", body_name_list=[link.name]).body_pos_mat_quat_list
        return np.asarray(body.pos), np.asarray(body.mat).reshape(3, 3)

    def native_point():
        origin, frame = native_body()
        return origin + frame @ local, frame @ local_rotation

    source = CandidateEnv(bundle, camera_size=0)
    snapshot = call("QueryAllQposQvelQacc")
    try:
        call("SetSimulationState", state=pb.PAUSED)
        source.reset(0)
        source.set_init_state(source.initial["official"][0])
        model = call("QueryModelInfo")
        link, = [item for item in call("QueryAllBodies").body_info
                 if item.name == "robot0_base_robot0_link7"]
        native_joints = {item.name: item for item in call("QueryAllJoints").joint_info}
        arm = source.metadata["arm_joints"]
        native = [native_joints["robot0_base_joint_" + name] for name in arm]
        source_addresses = [source.model.joint(name).qposadr.item() for name in arm]
        client_positions = np.asarray(snapshot.qpos).copy()
        client_positions[[item.qpos_idx_start for item in native]] = source.data.qpos[source_addresses]
        place(client_positions)
        source_point, source_rotation = source.physics.site_pose(source.metadata["eef_site"])
        origin, frame = native_body()
        local = frame.T @ (source_point - origin)
        local_rotation = frame.T @ source_rotation
        point, orientation = native_point()
        sample, = call("MJ_Jac", body_point_list=[{"point": point, "body": link.id}],
                       compute_jacp=True, compute_jacr=True).jac_results
        columns = [item.qvel_idx_start for item in native]
        jacobian = np.vstack((np.reshape(sample.jacp, (3, model.nv)),
                              np.reshape(sample.jacr, (3, model.nv))))[:, columns]
        finite = []
        sweeps = []
        source_original = source.get_sim_state()
        for name, joint, source_address in zip(arm, native, source_addresses, strict=True):
            pair = []
            for sign in (-1, 1):
                shifted = client_positions.copy()
                shifted[joint.qpos_idx_start] += sign * 1e-4
                place(shifted)
                pair.append(native_point())
            (left, lr), (right, rr) = pair
            finite.append(np.r_[(right - left) / 2e-4,
                                Rotation.from_matrix(rr @ lr.T).as_rotvec() / 2e-4])
            for sign in (-1, 1):
                shifted = client_positions.copy()
                shifted[joint.qpos_idx_start] += sign * .08
                place(shifted)
                updated = source_original.copy()
                updated[1 + source_address] += sign * .08
                source.restore(updated)
                expected, rotation = source.physics.site_pose(source.metadata["eef_site"])
                observed, observed_rotation = native_point()
                sweeps.append(dict(joint=name, delta_rad=sign * .08,
                                   position_error_m=float(np.linalg.norm(expected - observed)),
                                   orientation_error_rad=float(Rotation.from_matrix(
                                       observed_rotation @ rotation.T).magnitude())))
        discrepancy = float(np.abs(jacobian - np.asarray(finite).T).max())
        base = dict(body=link.name, body_id=link.id, source_site=source.metadata["eef_site"],
                    native_dof_columns=columns, reference_position_m=point.tolist(),
                    reference_orientation=orientation.tolist(), local_position_m=local.tolist(),
                    point_jacobian=jacobian.tolist(), finite_difference_max_abs_delta=discrepancy,
                    passed_finite_difference=discrepancy < .01, pose_sweeps=sweeps)
        return base
    finally:
        place(snapshot.qpos)
        call("SetQvel", qvel=snapshot.qvel)
        call("MJ_Forward")
        source.close()
