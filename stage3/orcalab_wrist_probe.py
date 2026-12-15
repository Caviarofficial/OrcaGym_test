"""Mount the wrist view on the Panda link and measure the native response to motion."""

import argparse
import json
import math
from pathlib import Path
import time
import os
import subprocess

from google.protobuf.json_format import MessageToDict
import grpc
import numpy as np
from scipy.spatial.transform import Rotation
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc

from stage2.candidate import CandidateEnv
from stage3.inputs import read, write
from stage3.orcalab_camera_probe import NATIVE_CAMERA_BASIS, call_editor
from stage3.orcalab_stream_probe import capture_held_steps


def transform(position, rotation):
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def correction(calibration):
    record = read(calibration)
    ref = record["reference"][0]
    observed = record["original"]["poses"]["mujococamera512"]
    rotation = Rotation.from_quat(observed["xyzw"])
    if record.get("camera_basis") == "native_positive_y":
        rotation *= NATIVE_CAMERA_BASIS.inv()
    return np.linalg.solve(transform(observed["position"], rotation.as_matrix()),
                           transform(ref["position"], np.asarray(ref["rotation"]).reshape(3, 3)))


DRAWER = "open_the_middle_drawer_of_the_cabinet"
BOWL = "put_the_bowl_on_the_plate"


def read_camera_layout(source):
    layout = read(source)
    existing = {actor["name"] for actor in layout["actors"]}
    for name, prefab in (("agentview", "mujococamera256"),
                         ("robot0_eye_in_hand", "mujococamera512")):
        if name not in existing:
            layout["actors"].append(dict(name=name, path=f"/{name}", type="AssetActor",
                                         asset_path=f"prefabs/{prefab}", transform={"scale": 1.0}))
    return layout


def make_layout(resources, source, output, target_joint, delta, calibration, task=DRAWER):
    trials = read(resources / "stage3/trials.json")["trials"]
    row = next(x for x in trials if x["task"] == task and x["initial_index"] == 0)
    layout = read_camera_layout(source)
    actors = {item["name"]: item for item in layout["actors"]}
    arm, wrist = actors["robot0_base"], actors["robot0_eye_in_hand"]
    link_override = next(item for item in arm["entity_overrides"]
                         if item["entity_path"][-1]["name"] == "robot0_link7")
    env = CandidateEnv(resources / row["bundle"], camera_size=0)
    try:
        env.reset(0)
        original = env.initial["official"][0].copy()
        env.set_init_state(original)
        link = env.data.body("robot0_link7")
        camera = env.data.camera("robot0_eye_in_hand")
        anchor = link.xmat.reshape(3, 3)
        local_rotation = anchor.T @ camera.xmat.reshape(3, 3)
        local_position = anchor.T @ (camera.xpos - link.xpos)
        wrist["path"] = "/robot0_base/robot0_eye_in_hand"
        wrist["mount_entity_path"] = link_override["entity_path"]
        local = transform(local_position, local_rotation)
        if calibration:
            local = local @ correction(calibration)
        wrist["transform"]["position"] = local[:3, 3].tolist()
        wrist["transform"]["rotation"] = (Rotation.from_matrix(local[:3, :3]) * NATIVE_CAMERA_BASIS
                                           ).as_quat(scalar_first=True).tolist()
        arm.setdefault("children", []).append(wrist)
        layout["actors"].remove(wrist)
        expected = [dict(position=camera.xpos.tolist(), rotation=camera.xmat.tolist())]
        joint = env.model.joint(target_joint)
        original[1 + joint.qposadr.item()] += delta
        env.set_init_state(original)
        expected.append(dict(position=camera.xpos.tolist(), rotation=camera.xmat.tolist()))
        write(output, layout)
        return expected
    finally:
        env.close()


def configure_rgb(server, names, targets):
    config = {}
    for view, base in (("agentview", "mujococamera256"), ("robot0_eye_in_hand", "mujococamera512")):
        name, = [candidate for candidate in names if candidate.startswith(base)]
        camera = server.GetCameraProperties(pb.GetCameraPropertiesRequest(camera_name=name), timeout=4)
        if camera.streaming_enabled:
            server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=False), timeout=4)
        desired = pb.CameraProperty(width=256, height=256, capture_rgb=True, capture_depth=False,
                                    vertical_fov=float(targets[view]["fovy"]))
        reply = server.SetCameraProperties(pb.SetCameraPropertiesRequest(camera_name=name, property=desired),
                                           timeout=4)
        if reply.status:
            raise ValueError(f"{name}: {reply.error_message}")
        started = server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=True), timeout=4)
        if started.status:
            raise ValueError(f"{name}: {started.error_message}")
        config[view] = MessageToDict(server.GetCameraProperties(
            pb.GetCameraPropertiesRequest(camera_name=name), timeout=4))
    return config


def capture(server, output, qpos, index):
    server.UpdateLocalEnv(pb.UpdateLocalEnvRequest(qpos=qpos, time=index * .002,
                                                  simulate_index=index, request_idr=True), timeout=4)
    time.sleep(.5)
    response = server.GetCameraFramePNG(pb.GetCameraFramePNGRequest(image_path=str(output)), timeout=12)
    pose = {record.name: dict(position=list(record.pos), xyzw=list(record.quat))
            for record in response.name_transform}
    counts = MessageToDict(server.QueryModelInfo(pb.QueryModelInfoRequest(), timeout=3))
    return dict(poses=pose, model_counts=counts)


def run(resources, source, workspace, cli, output, joint_name, delta, calibration, check_streams, retransmit,
        witness=False, witness_reset_from=None, serial_frames=False, serial_settle=0.0, task=DRAWER, serial_after_step=False):
    def call(name, **kwargs):
        return call_editor(cli, workspace, name, **kwargs)

    output.mkdir(parents=True, exist_ok=True)
    layout = output / "mounted-wrist-layout.json"
    reference = make_layout(resources, source, layout, joint_name, delta, calibration, task)
    report = {"task": task, "reference": reference, "camera_basis": "native_positive_y"}
    if calibration:
        report["calibration"] = str(calibration)
    started = False
    mounted = False
    app = cli.parent
    packages = app.parent / "lib/python3.12/site-packages"
    libpaths = [packages / "PySide6", packages / "PySide6/Qt/lib", packages / "shiboken6"]
    app_env = os.environ.copy()
    app_env["LD_LIBRARY_PATH"] = ":".join([*(str(path) for path in libpaths),
                                         app_env.get("LD_LIBRARY_PATH", "")]).rstrip(":")
    tree_file = output / "panda-engine-hierarchy.json"
    attach = [str(app / "python"), "-m", "stage3.orcalab_mount",
              str(workspace), str(layout), str(tree_file)]
    try:
        pilot = read_camera_layout(source)
        cameras = [item for item in pilot["actors"] if item["name"] in ("agentview", "robot0_eye_in_hand")]
        pilot["actors"] = [item for item in pilot["actors"] if item not in cameras]
        if witness:
            from stage3.orcalab_snapshot_witness import add_witnesses

            add_witnesses(pilot)
        base = output / "runtime-base-layout.json"
        write(base, pilot)
        call("load_layout", layout_path=str(base))
        target_file = workspace / f"{task}-seed0-actors.json"
        targets = read(target_file)["cameras"]
        for camera in cameras:
            name = camera["name"]
            call("add_actor", actor_name=name, actor_path=camera["asset_path"])
            target = targets[name]
            source_rotation = Rotation.from_matrix(np.asarray(target["rotation"]).reshape(3, 3))
            call("set_actor_transform", actor_path=f"/{name}", position=target["position"],
                 rotation=(source_rotation * NATIVE_CAMERA_BASIS).as_euler("xyz", degrees=True).tolist(),
                 scale=1.0)
        write(tree_file, call("get_entity_hierarchy", asset_path="/robot0_base"))
        subprocess.run(attach, env=app_env, check=True, timeout=25)
        mounted = True
        call("start_simulation", program_name="external")
        started = True
        with grpc.insecure_channel("127.0.0.1:50051") as channel:
            server = rpc.GrpcServiceStub(channel)
            camera_names = []
            for _ in range(16):
                camera_names = list(server.GetCameraNames(pb.GetCameraNamesRequest(), timeout=2).camera_names)
                if len(camera_names) == 2:
                    break
                time.sleep(.5)
            report["camera_names"] = camera_names
            if len(camera_names) != 2:
                raise ValueError(f"Expected two registered cameras: {camera_names}")
            report["configuration"] = configure_rgb(server, camera_names, targets)
            state = server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4)
            joints = server.QueryAllJoints(pb.QueryAllJointsRequest(), timeout=4)
            indices = {joint.name: joint.qpos_idx_start for joint in joints.joint_info}
            target, = [name for name in indices if name.endswith("joint_" + joint_name)]
            qpos = list(state.qpos)
            report["runtime_original_qpos"] = qpos.copy()
            report["runtime_scalar_joints"] = {joint.name: qpos[joint.qpos_idx_start]
                                               for joint in joints.joint_info if joint.type in (2, 3)}
            original = capture(server, output / "before", qpos, 2101)
            qpos[indices[target]] += delta
            moved = capture(server, output / "after", qpos, 2102)
            report.update(original=original, moved=moved, perturbed_joint=target, perturbation=delta)
            for role, camera in (("wrist", "mujococamera512"), ("fixed", "mujococamera256")):
                left = original["poses"][camera]
                right = moved["poses"][camera]
                report[role + "_translation_m"] = math.dist(left["position"], right["position"])
                report[role + "_rotation_deg"] = float(np.degrees((
                    Rotation.from_quat(left["xyzw"]).inv() * Rotation.from_quat(right["xyzw"])
                ).magnitude()))
            errors = []
            for expected, observed in zip(reference, (original, moved), strict=True):
                pose = observed["poses"]["mujococamera512"]
                relative = Rotation.from_matrix(np.asarray(expected["rotation"]).reshape(3, 3)).inv()
                error = relative * Rotation.from_quat(pose["xyzw"]) * NATIVE_CAMERA_BASIS.inv()
                errors.append(dict(position_m=math.dist(pose["position"], expected["position"]),
                                   rotation_deg=float(np.degrees(error.magnitude()))))
            report["reference_errors"] = errors
            if serial_frames:
                from stage3.orcalab_serial_frames import probe

                report["serial_frames"] = probe(server, output / "serial-frames", indices[target], serial_settle,
                                                serial_after_step)
            if check_streams:
                roles = {role: next(name for name in camera_names if name.startswith(prefab)) for role, prefab in
                         (("agentview", "mujococamera256"), ("robot0_eye_in_hand", "mujococamera512"))}
                report["held_state_streams"] = capture_held_steps(
                    server, roles, targets, indices[target], output / "held-state", retransmit)
            if witness:
                from stage3.orcalab_snapshot_witness import probe_witness

                if check_streams:
                    configure_rgb(server, camera_names, targets)
                report["snapshot_witness"] = probe_witness(
                    server, camera_names, targets, joints.joint_info, capture,
                    indices[target], output / "snapshot-witness", witness_reset_from)
                if not report["snapshot_witness"]["passed"]:
                    raise ValueError("The OrcaLab visual snapshot witness did not pass")
    finally:
        write(output / "wrist-motion.json", report)
        try:
            if started:
                call("stop_simulation")
        finally:
            if mounted:
                subprocess.run([*attach, "--undo"], env=app_env, timeout=25, check=False)
            call("load_layout", layout_path=str(workspace / "blank-original.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("resources", "source", "workspace", "cli", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--task", choices=(DRAWER, BOWL), default=DRAWER)
    parser.add_argument("--joint", default="robot0_joint6")
    parser.add_argument("--delta", type=float, default=.25)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--check-streams", action="store_true")
    parser.add_argument("--retransmit", action="store_true")
    parser.add_argument("--witness", action="store_true", help="Probe visual tagging in a disposable pilot layout")
    parser.add_argument("--witness-reset-from", type=Path,
                        help="Repeat the step numbers after restart and inject prior-run PNGs")
    parser.add_argument("--serial-frames", action="store_true")
    parser.add_argument("--serial-settle", type=float, default=0.0)
    parser.add_argument("--serial-after-step", action="store_true")
    args = parser.parse_args()
    if args.serial_after_step and not args.serial_frames:
        parser.error("--serial-after-step requires --serial-frames")
    if args.serial_settle < 0:
        parser.error("--serial-settle must be nonnegative")
    if args.witness_reset_from and not args.witness:
        parser.error("--witness-reset-from requires --witness")
    run(*(getattr(args, name).resolve() for name in ("resources", "source", "workspace", "cli", "output")),
        args.joint, args.delta, args.calibration, args.check_streams, args.retransmit,
        args.witness, args.witness_reset_from, args.serial_frames, args.serial_settle, args.task, args.serial_after_step)
