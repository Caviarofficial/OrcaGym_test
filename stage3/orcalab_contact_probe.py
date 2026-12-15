"""Check LIBERO's bowl-on-plate predicate against a native OrcaLab scene."""

import argparse
from pathlib import Path
import time

import grpc
import numpy as np
from scipy.spatial.transform import Rotation
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc

from stage2.candidate import CandidateEnv
from stage3.goals import GoalPredicates
from stage3.inputs import read, write
from stage3.orcalab_camera_probe import NATIVE_CAMERA_BASIS, call_editor
from stage3.orcalab_wrist_probe import capture

TASK = "put_the_bowl_on_the_plate"
DRAWER = "open_the_middle_drawer_of_the_cabinet"


class NamedContactState:
    def __init__(self, stub, metadata):
        self.stub = stub
        self.bodies = {}
        self.original_geoms = {}
        self.scalar_joints = {}
        geoms = stub.QueryAllGeoms(pb.QueryAllGeomsRequest(), timeout=6)
        for obj in metadata["objects"].values():
            name = obj["body"]
            matches = {geom.body_name for geom in geoms.geom_data_list
                       if geom.body_name == f"{name}_{name}"}
            if matches:
                self.bodies[name], = matches
            for index, geom in enumerate(geoms.geom_data_list):
                if geom.body_name not in matches:
                    continue
                for original in obj["contact_geoms"]:
                    if geom.geom_name.startswith(f"{name}_collision_{original}_"):
                        self.original_geoms[original] = (index, geom.geom_name)

    def refresh(self):
        native = list(self.bodies.values())
        response = self.stub.QueryBodyPosMatQuat(pb.QueryBodyPosMatQuatRequest(body_name_list=native), timeout=4)
        self.pose = {body.body_name: np.asarray(body.pos) for body in response.body_pos_mat_quat_list}
        contacts = self.stub.QueryContactSimple(pb.QueryContactSimpleRequest(), timeout=4)
        self.contacts = [tuple(sorted((entry.geom1, entry.geom2))) for entry in contacts.contacts]

    def joint_position(self, name):
        return self.scalar_joints[name]

    def body_position(self, name):
        return self.pose[self.bodies[name]]

    def has_contact(self, left, right):
        a = {self.original_geoms[name][0] for name in left}
        b = {self.original_geoms[name][0] for name in right}
        return any((i in a and j in b) or (j in a and i in b) for i, j in self.contacts)


def move(stub, qpos):
    stub.SetQpos(pb.SetQposRequest(qpos=qpos), timeout=5)
    stub.MJ_Forward(pb.MJ_ForwardRequest(), timeout=5)


def enable_view(server, camera, fovy, *, depth=False):
    name, = [name for name in server.GetCameraNames(pb.GetCameraNamesRequest(), timeout=4).camera_names
             if name.startswith(camera)]
    server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=False), timeout=4)
    response = server.SetCameraProperties(pb.SetCameraPropertiesRequest(
        camera_name=name, property=pb.CameraProperty(width=256, height=256, capture_rgb=True,
                                                     capture_object_color=True, capture_depth=depth, vertical_fov=fovy)), timeout=4)
    if response.status:
        raise ValueError(response.error_message)
    response = server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=True), timeout=4)
    if response.status:
        raise ValueError(response.error_message)
    return name


def project(point, camera, fovy):
    frame = Rotation.from_quat(camera["xyzw"]) * NATIVE_CAMERA_BASIS.inv()
    local = frame.inv().apply(point - camera["position"])
    if local[2] >= 0:
        raise ValueError("Projected instance is behind the camera")
    scale = 128 / np.tan(np.radians(fovy) / 2)
    return (128 + scale * local[:2] * [1, -1] / -local[2]).tolist()


def compare(stub, env, report, output, camera, fovy, reference_capture=False):
    goal, = env.metadata["goals"]
    kind, bowl, plate = goal
    if kind != "on":
        raise ValueError(goal)
    objects = env.metadata["objects"]
    bowl_body, plate_body = objects[bowl]["body"], objects[plate]["body"]
    native = NamedContactState(stub, env.metadata)
    native.refresh()
    native_predicates = GoalPredicates(native, env.metadata)
    snapshot = stub.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=5)
    joints = stub.QueryAllJoints(pb.QueryAllJointsRequest(), timeout=5).joint_info
    native_joint, = [item for item in joints if item.name == f"{bowl_body}_{bowl_body}_freejoint"]
    original_joint = env.model.joint(objects[bowl]["joints"][0])
    origin = native.body_position(bowl_body)
    support = native.body_position(plate_body)
    baseline = env.get_sim_state()
    np.testing.assert_allclose(origin, env.predicates.position(bowl), atol=1e-6, rtol=0)
    np.testing.assert_allclose(support, env.predicates.position(plate), atol=1e-6, rtol=0)
    anchor_name = native.original_geoms[objects[bowl]["contact_geoms"][0]][1]

    def collider():
        positions = stub.QueryGeomPosMat(pb.QueryGeomPosMatRequest(geom_name_list=[anchor_name]), timeout=5)
        position, = positions.geom_pos_mat_list
        return np.asarray(position.pos)

    def capture_reference(label):
        import mujoco

        destination = output / label
        destination.mkdir(parents=True, exist_ok=True)
        with mujoco.Renderer(env.model, height=256, width=256) as renderer:
            options = mujoco.MjvOption()
            options.geomgroup[0] = 0
            renderer.enable_depth_rendering()
            renderer.update_scene(env.data, camera="agentview", scene_option=options)
            depth = renderer.render().copy()
            renderer.disable_depth_rendering()
            renderer.enable_segmentation_rendering()
            renderer.update_scene(env.data, camera="agentview", scene_option=options)
            segmentation = renderer.render().copy()
        bowl_id = env.model.body(bowl_body).id
        plate_id = env.model.body(plate_body).id
        geom_mask = segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        geometry = np.maximum(segmentation[..., 0], 0)
        labeled = np.where(geom_mask, env.model.geom_bodyid[geometry], -1)
        np.savez_compressed(destination / "reference-depth-and-masks.npz", depth=depth,
                            bowl=labeled == bowl_id, plate=labeled == plate_id)

    collider_before = collider()
    rows = []
    captures = {}
    # Sweep vertical contact onset with the same bowl poses, then check a lateral rejection.
    displacements = [("original", np.zeros(3))]
    displacements += [(f"center_{z:+.3f}", support + [0, 0, z] - origin)
                      for z in np.linspace(-.004, .095, 34)]
    displacements.append(("outside_support", support + [.08, 0, .01] - origin))
    try:
        for index, (label, delta) in enumerate(displacements):
            qpos = list(snapshot.qpos)
            address = native_joint.qpos_idx_start
            qpos[address:address + 3] = np.asarray(qpos[address:address + 3]) + delta
            move(stub, qpos)
            native.refresh()
            np.testing.assert_allclose(native.body_position(bowl_body) - origin, delta, atol=1e-6, rtol=0)
            np.testing.assert_allclose(collider() - collider_before, delta, atol=1e-6, rtol=0)
            state = baseline.copy()
            address = 1 + original_joint.qposadr.item()
            state[address:address + 3] += delta
            env.restore(state)
            rows.append(dict(sample=label, displacement=delta.tolist(),
                             reference_contact=env.predicates.contact(bowl, plate),
                             native_contact=native_predicates.contact(bowl, plate),
                             reference_goal=bool(env.predicates.evaluate(goal)),
                             native_goal=bool(native_predicates.evaluate(goal))))
            if label in ("original", "center_+0.002"):
                if reference_capture:
                    capture_reference(label)
                saved = capture(stub, output / label, qpos, 3100 + index)
                write(output / label / "requested-and-captured.json", saved)
                pose = saved["poses"][camera]
                captures[label] = dict(camera=pose, bowl_center_pixel=project(origin + delta, pose, fovy),
                                       plate_center_pixel=project(support, pose, fovy))

    finally:
        move(stub, snapshot.qpos)
    report["matched_collision_names"] = {name: native.original_geoms[name][1]
                                         for obj in (bowl, plate) for name in objects[obj]["contact_geoms"]}
    report["samples"] = rows
    report["capture_projections"] = captures
    report["goal_mismatches"] = [row["sample"] for row in rows if row["reference_goal"] != row["native_goal"]]


def compare_drawer(stub, env, report):
    goal, = env.metadata["goals"]
    _, site = goal
    name, = env.metadata["sites"][site]["joints"]
    rows = []
    native = NamedContactState(stub, env.metadata)
    joints = stub.QueryAllJoints(pb.QueryAllJointsRequest(), timeout=4).joint_info
    match, = [j for j in joints if j.name.endswith("joint_" + name)]
    other_joints = [j for j in joints if "cabinet_1_" in j.name and j.name.endswith(("top_level", "bottom_level"))]
    snapshot = np.asarray(stub.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4).qpos)
    qpos_address = 1 + env.model.joint(name).qposadr.item()
    body = env.model.body(env.model.joint(name).bodyid.item()).name
    body_target = f"wooden_cabinet_1_main_{body}"

    def native_body_position():
        poses = stub.QueryBodyPosMatQuat(pb.QueryBodyPosMatQuatRequest(body_name_list=[body_target]), timeout=4)
        value, = poses.body_pos_mat_quat_list
        return np.asarray(value.pos)

    baseline = env.get_sim_state()
    origin = native_body_position()
    ref_origin = env.data.body(body).xpos.copy()
    evaluator = GoalPredicates(native, env.metadata)
    lower, upper = sorted(env.metadata["objects"][env.metadata["sites"][site]["parent"]]
                          ["articulation"]["default_open_ranges"])
    positions = [0.0, lower, (lower + upper) / 2, upper - 1e-6, upper, upper + 1e-6]
    try:
        for value in positions:
            qpos = snapshot.copy()
            qpos[match.qpos_idx_start] = value
            move(stub, qpos)
            actual = np.asarray(stub.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4).qpos)
            np.testing.assert_allclose(actual[match.qpos_idx_start], value, atol=1e-9, rtol=0)
            for other in other_joints:
                np.testing.assert_array_equal(actual[other.qpos_idx_start], snapshot[other.qpos_idx_start])
            native.scalar_joints[name] = actual[match.qpos_idx_start]
            state = baseline.copy()
            state[qpos_address] = value
            env.restore(state)
            delta = native_body_position() - origin
            expected = env.data.body(body).xpos - ref_origin
            rows.append(dict(position=value, native=bool(evaluator.evaluate(goal)),
                             reference=bool(env.predicates.evaluate(goal)),
                             position_delta_m=delta.tolist(), position_error_m=float(np.linalg.norm(delta - expected))))
    finally:
        move(stub, snapshot)
    report["samples"] = rows
    report["unchanged_neighbor_joints"] = [joint.name for joint in other_joints]
    report["goal_mismatches"] = [row["position"] for row in rows if row["native"] != row["reference"]]


def run(resources, workspace, cli, output, task, suffix, contact_overrides, depth, layout=None):
    def call(name, **kwargs):
        return call_editor(cli, workspace, name, **kwargs)

    output.mkdir(parents=True, exist_ok=True)
    trial = next(row for row in read(resources / "stage3/trials.json")["trials"]
                 if row["task"] == task and row["initial_index"] == 0)
    env = CandidateEnv(resources / trial["bundle"], camera_size=0)
    report = {}
    started = False
    try:
        env.reset(0)
        env.set_init_state(env.initial["official"][0])
        layout_stem = task + "-seed0" + suffix + "-native-layout"
        if contact_overrides:
            layout_stem += "-contact"
        call("load_layout", layout_path=str(layout or workspace / (layout_stem + ".json")))
        if task == TASK:
            source = read(workspace / (task + "-seed0" + suffix + "-actors.json"))
            target = source["cameras"]["agentview"]
            camera = "mujococamera256"
            call("add_actor", actor_name="agentview", actor_path="prefabs/" + camera)
            rotation = Rotation.from_matrix(np.array(target["rotation"]).reshape(3, 3)) * NATIVE_CAMERA_BASIS
            call("set_actor_transform", actor_path="/agentview", position=target["position"],
                 rotation=rotation.as_euler("xyz", degrees=True).tolist(), scale=1.0)
        call("start_simulation", program_name="external")
        started = True
        with grpc.insecure_channel("127.0.0.1:50051") as channel:
            grpc.channel_ready_future(channel).result(timeout=15)
            server = rpc.GrpcServiceStub(channel)
            for _ in range(12):
                model = server.LoadLocalEnv(pb.LoadLocalEnvRequest(req_type=pb.LoadLocalEnvRequest.XML_FILE_CONTENT),
                                            timeout=6)
                if model.xml_content and b"akita_black_bowl" in model.xml_content:
                    break
                time.sleep(.5)
            (output / "native.xml").write_bytes(model.xml_content)
            if task == TASK:
                camera = enable_view(server, camera, target["fovy"], depth=depth)
                compare(server, env, report, output, camera, target["fovy"], reference_capture=depth)
            else:
                compare_drawer(server, env, report)
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write(output / "contact-paired.json", report)
        env.close()
        try:
            if started:
                call("stop_simulation")
        finally:
            call("load_layout", layout_path=str(workspace / "blank-original.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("resources", "workspace", "cli", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--task", choices=(TASK, DRAWER), default=TASK)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--contact-overrides", action="store_true")
    parser.add_argument("--depth", action="store_true")
    parser.add_argument("--layout", type=Path, help="Use an explicit layout while retaining the reference task")
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ("resources", "workspace", "cli", "output")),
        args.task, args.suffix, args.contact_overrides, args.depth, args.layout)
