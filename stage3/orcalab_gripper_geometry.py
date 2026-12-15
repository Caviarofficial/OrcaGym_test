"""Compare the native Panda collision pads throughout the two finger ranges."""

import argparse
from pathlib import Path

import grpc
import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc
from scipy.spatial.transform import Rotation

from stage2.candidate import CandidateEnv
from stage3.inputs import read, write
from stage3.orcalab_camera_probe import call_editor
from stage3.orcalab_contact_probe import DRAWER, TASK
from stage3.orcalab_native_osc import OrcaLabOSC


def inspect(server, reference):
    server.SetSimulationState(pb.SetSimulationStateRequest(state=pb.PAUSED), timeout=4)
    server.SetOptTimestep(pb.SetOptTimestepRequest(timestep=.002), timeout=4)
    world = OrcaLabOSC(server, reference)
    saved = world.data.qpos.copy()
    finger_names = reference.metadata["finger_joints"]
    fingers = [world.joints["robot0_base_joint_" + name] for name in finger_names]
    addresses = [joint.qpos_idx_start for joint in fingers]
    bodies = [f"robot0_base_gripper0_{side}finger" for side in ("left", "right")]
    pads = [f"gripper0_finger{i}_pad_collision" for i in (1, 2)]
    geoms = world.call("QueryAllGeoms").geom_data_list
    native_pads = []
    for pad in pads:
        name, = [g.geom_name for g in geoms if g.geom_name.startswith(f"robot0_base_collision_{pad}_")]
        native_pads.append(name)

    rows = []
    for opening in np.linspace(0, .04, 5):
        qpos = saved.copy()
        qpos[addresses] = [opening, -opening]
        world.call("SetQpos", qpos=qpos)
        world.mj_forward()
        reference.physics.set_joint_positions(finger_names, [opening, -opening])
        reference.physics.mj_forward()
        actual = world.call("QueryGeomPosMat", geom_name_list=native_pads)
        links = world.call("QueryBodyPosMatQuat", body_name_list=bodies)
        frames = {body.body_name: np.asarray(body.mat).reshape(3, 3)
                  for body in links.body_pos_mat_quat_list}
        native = {geom.geom_name: geom for geom in actual.geom_pos_mat_list}
        for pad, name, body in zip(pads, native_pads, bodies, strict=True):
            target = reference.data.geom(pad)
            offset = target.xpos - native[name].pos
            rotation = Rotation.from_matrix(
                np.asarray(native[name].mat).reshape(3, 3).T @ target.xmat.reshape(3, 3))
            rows.append(dict(opening_m=float(opening), pad=pad, correction_in_native_body_m=
                             (frames[body].T @ offset).tolist(), error_m=float(np.linalg.norm(offset)),
                             orientation_error_rad=float(rotation.magnitude())))
    world.call("SetQpos", qpos=saved)
    world.mj_forward()
    return rows


def run(resources, workspace, cli, variants, output):
    trials = read(resources / "stage3/trials.json")["trials"]
    for layout in variants:
        task = layout.parent.name
        if task not in (DRAWER, TASK):
            raise ValueError(f"Cannot determine reference task for {layout}")
        bundle, = [resources / row["bundle"] for row in trials if row["task"] == task and row["initial_index"] == 0]
        reference = CandidateEnv(bundle, camera_size=0)
        started = False
        try:
            reference.reset(0)
            reference.set_init_state(reference.initial["official"][0])
            call_editor(cli, workspace, "load_layout", layout_path=str(layout))
            call_editor(cli, workspace, "start_simulation", program_name="external")
            started = True
            with grpc.insecure_channel("127.0.0.1:50051") as channel:
                grpc.channel_ready_future(channel).result(timeout=15)
                rows = inspect(rpc.GrpcServiceStub(channel), reference)
            write(output / task / "finger-geometry.json", rows)
            for pad in sorted({row["pad"] for row in rows}):
                observations = [row for row in rows if row["pad"] == pad]
                offsets = np.asarray([row["correction_in_native_body_m"] for row in observations])
                print(task, pad, max(row["error_m"] for row in observations),
                      "correction spread", np.ptp(offsets, axis=0).tolist())
        finally:
            reference.close()
            if started:
                call_editor(cli, workspace, "stop_simulation")
            call_editor(cli, workspace, "load_layout", layout_path=str(workspace / "blank-original.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("resources", "workspace", "cli", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("variants", type=Path, nargs="+")
    run(**vars(parser.parse_args()))
