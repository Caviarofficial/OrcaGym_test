"""Measure public OrcaLab control RPCs on both imported LIBERO trials."""

import argparse
from pathlib import Path

from google.protobuf.json_format import MessageToDict
import grpc
import numpy as np
from scipy.spatial.transform import Rotation
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc

from stage2.candidate import CandidateEnv
from stage3.inputs import read, write
from stage3.orcalab_camera_probe import call_editor
from stage3.orcalab_contact_probe import DRAWER, TASK


def inspect_runtime(server, report, bundles, indices=(0, 1, 0)):
    def query(name, **fields):
        try:
            reply = getattr(server, name)(getattr(pb, name + "Request")(**fields), timeout=4)
        except grpc.RpcError as exc:
            report["rpc"][name] = {"status": exc.code().name, "details": exc.details()}
            return {}
        data = MessageToDict(reply, preserving_proto_field_name=True)
        report["rpc"][name] = {"status": "OK", "reply": data}
        return data

    query("SetSimulationState", state=pb.PAUSED)
    model = query("QueryModelInfo")
    report["runtime_default_options"] = query("QueryOptConfig")
    query("SetOptTimestep", timestep=.002)
    report["runtime_requested_options"] = query("QueryOptConfig")
    joints = query("QueryAllJoints").get("joint_info", [])
    query("QueryAllActuators")
    sites = query("QueryAllSites").get("site_info", [])
    robot_sites = [row["name"] for row in sites if "robot0" in row.get("name", "")]
    query("QuerySitePosAndMat", site_names=robot_sites or ["gripper0_grip_site"])
    query("QuerySiteJac", site_names=robot_sites or ["gripper0_grip_site"])
    report["panda_site_names"] = robot_sites
    query("CalcFullMassMatrix")
    query("QueryQfrcBias")
    state = query("QueryAllQposQvelQacc")
    if "qpos" in state:
        query("SetQpos", qpos=state["qpos"])
        query("SetQvel", qvel=state.get("qvel", []))
        query("MJ_Forward")
    query("QueryContactSimple")
    query("QueryContact")
    query("SetCtrl", ctrl=[0.0] * model.get("nu", 0))
    control = query("SetControlInput", Controls=[{"ActuatorName": "robot0_torq_j1", "ControlInput": 0.0}])
    report["named_control_accepted"] = any(item.get("Success", False)
                                           for item in control.get("Results", []))
    if joints and state.get("qpos"):
        report["native_restores"] = inspect_native_restores(query, bundles, joints, state, indices)
    for count in (1, 25):
        before = query("QueryAllQposQvelQacc")
        moved = query("MJ_Step", nstep=count)
        advanced = query("QueryAllQposQvelQacc")
        report["step_requests"].append(
            {"requested_steps": count, "service_reply": moved, "state_before": before, "state_after": advanced,
             "completed_steps": None, "clock_seconds": None,
             "status": report["rpc"]["MJ_Step"]["status"]})


def inspect_native_restores(query, bundles, joints, baseline, indices):
    """Check the restored named coordinates and separately verify fixture poses."""
    restores = []
    for index in indices:
        env = CandidateEnv(bundles[index], camera_size=0)
        try:
            env.reset(0)
            env.set_init_state(env.initial["official"][index])
            positions, velocities = list(baseline["qpos"]), list(baseline["qvel"])
            mapped = []
            missing = []
            for i in range(env.model.njnt):
                original = env.model.joint(i)
                kind = int(env.model.jnt_type[i])
                body = env.model.body(int(env.model.jnt_bodyid[i])).name
                if kind == 0:
                    matches = [joint for joint in joints if joint["name"] == f"{body}_{body}_freejoint"]
                else:
                    matches = [joint for joint in joints if joint["name"].endswith("_joint_" + original.name)]
                if len(matches) != 1 or int(matches[0].get("type", 0)) != kind:
                    missing.append(original.name)
                    continue
                joint = matches[0]
                q = joint.get("qpos_idx_start", 0)
                v = joint.get("qvel_idx_start", 0)
                nq, nv = (7, 6) if kind == 0 else (1, 1)
                positions[q:q + nq] = env.data.joint(i).qpos.tolist()
                velocities[v:v + nv] = env.data.joint(i).qvel.tolist()
                mapped.append(original.name)
            query("SetQpos", qpos=positions)
            query("SetQvel", qvel=velocities)
            query("MJ_Forward")
            actual = query("QueryAllQposQvelQacc")
            qerr = float(np.abs(np.asarray(positions) - actual["qpos"]).max())
            verr = float(np.abs(np.asarray(velocities) - actual["qvel"]).max())
            objects = list(env.metadata["objects"].values())
            names = {f'{obj["body"]}_{obj["body"]}': obj["body"] for obj in objects}
            poses = query("QueryBodyPosMatQuat", body_name_list=list(names)).get("body_pos_mat_quat_list", [])
            body_errors = {names[pose["body_name"]]: float(np.linalg.norm(
                               env.data.body(names[pose["body_name"]]).xpos - pose["pos"]))
                           for pose in poses}
            restores.append(dict(initial_index=index, mapped_joint_count=len(mapped), missing_joints=missing,
                                 qpos_max_abs_delta=qerr, qvel_max_abs_delta=verr, body_errors_m=body_errors,
                                 body_rotation_errors_rad={
                                     names[pose["body_name"]]: float((Rotation.from_matrix(
                                         env.data.body(names[pose["body_name"]]).xmat.reshape(3, 3)).inv()
                                         * Rotation.from_matrix(np.asarray(pose["mat"]).reshape(3, 3))).magnitude())
                                     for pose in poses if len(pose.get("mat", [])) == 9},
                                 missing_bodies=sorted(set(names.values()) - body_errors.keys())))
        finally:
            env.close()
    query("SetQpos", qpos=baseline["qpos"])
    query("SetQvel", qvel=baseline["qvel"])
    query("MJ_Forward")
    return restores


def inspect_cpu(bundles):
    records = []
    for index in (0, 1, 0):
        env = CandidateEnv(bundles[index], camera_size=0)
        try:
            env.reset(0)
            initial = env.initial["official"][index]
            env.set_init_state(initial)
            np.testing.assert_allclose(env.get_sim_state(), initial, rtol=0, atol=1e-8)
            first = env.get_sim_state().copy()
            np.testing.assert_array_equal(env.get_sim_state(), first)
            env.physics.step(np.zeros(env.model.nu))
            one = env.physics.time - first[0]
            np.testing.assert_allclose(one, .002, rtol=0, atol=1e-8)
            assert env.physics.steps == 1
            env.reset(0)
            env.set_init_state(initial)
            env.step(np.zeros(7))
            control = env.physics.time - first[0]
            np.testing.assert_allclose(control, .05, rtol=0, atol=1e-8)
            assert env.physics.steps == 25
            records.append(dict(initial_index=index, initial_clock=float(first[0]), initial_state=first.tolist(),
                                paused_reads_match=True, one_step_seconds=one, control_seconds=control,
                                control=env.physics.evidence()))
        finally:
            env.close()
    assert records[0]["initial_state"] == records[2]["initial_state"]
    return records


def fixture_layout(template, bundle, index, path):
    scene = read(template)
    reference = CandidateEnv(bundle, camera_size=0)
    targets = {}
    try:
        reference.reset(0)
        reference.set_init_state(reference.initial["official"][index])
        free = {reference.model.body(int(reference.model.jnt_bodyid[i])).name
                for i in range(reference.model.njnt) if reference.model.jnt_type[i] == 0}
        for actor in scene["actors"]:
            name = actor["name"]
            if name in free:
                continue
            body = reference.data.body(name)
            pose = dict(position=body.xpos.tolist(), rotation=Rotation.from_matrix(
                body.xmat.reshape(3, 3)).as_quat(scalar_first=True).tolist())
            actor["transform"].update(pose)
            targets[actor["path"]] = pose
        write(path, scene)
    finally:
        reference.close()
    return targets


def inspect_fixture_layouts(resources, workspace, cli, output, panda_asset):
    trials = read(resources / "stage3/trials.json")["trials"]
    for task in (DRAWER, TASK):
        bundles = {row["initial_index"]: resources / row["bundle"]
                   for row in trials if row["task"] == task}
        template = workspace / f"{task}-seed0-guide-native-layout-contact.json"
        if panda_asset:
            scene = read(template)
            panda, = [actor for actor in scene["actors"] if actor.get("name") == "robot0_base"]
            panda["asset_path"] = panda_asset
            template = output / task / "template.json"
            write(template, scene)
        combined = []
        collider_references = {}
        for generation, seed in enumerate((0, 1, 0)):
            path = output / task / f"generation-{generation}"
            layout = path / "layout.json"
            expected = fixture_layout(template, bundles[seed], seed, layout)
            started = False
            try:
                call_editor(cli, workspace, "load_layout", layout_path=str(layout))
                actors = call_editor(cli, workspace, "get_all_actors")
                fixture_errors = {}
                for key, pose in expected.items():
                    live = actors[key]
                    position = np.linalg.norm(np.asarray(pose["position"]) - live["world_transform.position"])
                    rotation = (Rotation.from_quat(pose["rotation"], scalar_first=True).inv()
                                * Rotation.from_euler("xyz", live["world_transform.rotation"], degrees=True))
                    fixture_errors[key] = dict(position_m=float(position), rotation_rad=float(rotation.magnitude()))
                    np.testing.assert_allclose([position, rotation.magnitude()], 0, atol=1e-5, rtol=0)
                call_editor(cli, workspace, "start_simulation", program_name="external")
                started = True
                report = dict(generation=generation, seed=seed, fixture_errors=fixture_errors,
                              rpc={}, step_requests=[])
                with grpc.insecure_channel("127.0.0.1:50051") as channel:
                    grpc.channel_ready_future(channel).result(timeout=15)
                    server = rpc.GrpcServiceStub(channel)
                    inspect_runtime(server, report, bundles, indices=(seed,))
                    anchors = {
                        "/wooden_cabinet_1_main": "wooden_cabinet_1_main_collision_wooden_cabinet_1_g1",
                        "/flat_stove_1_main": "flat_stove_1_main_collision_flat_stove_1_base",
                        "/wine_rack_1_main": "wine_rack_1_main_collision_wine_rack_1_g1",
                        "/table": "table_collision_table_collision",
                    }
                    all_geoms = server.QueryAllGeoms(pb.QueryAllGeomsRequest(), timeout=4)
                    geom_names = {geo.geom_name.rsplit("_", 5)[0]: geo.geom_name
                                  for geo in all_geoms.geom_data_list}
                    selected = {geom_names[name]: actor for actor, name in anchors.items()}
                    positions = server.QueryGeomPosMat(
                        pb.QueryGeomPosMatRequest(geom_name_list=list(selected)), timeout=4)
                    report["fixture_geometry"] = {}
                    for geo in positions.geom_pos_mat_list:
                        actor = selected[geo.geom_name]
                        expected_pose = expected[actor]
                        frame = Rotation.from_quat(expected_pose["rotation"], scalar_first=True)
                        local = frame.inv().apply(np.asarray(geo.pos) - expected_pose["position"])
                        baseline = collider_references.setdefault(actor, local)
                        error = float(np.linalg.norm(local - baseline))
                        np.testing.assert_allclose(error, 0, atol=5e-5, rtol=0)
                        report["fixture_geometry"][actor] = dict(name=geo.geom_name,
                                                                 position_world_m=list(geo.pos),
                                                                 position_local_m=local.tolist(), error_m=error)
                    if set(report["fixture_geometry"]) != set(anchors):
                        raise ValueError("Missing runtime fixture collider anchors")
                write(path / "control-rpc.json", report)
                restore, = report["native_restores"]
                combined.append(dict(generation=generation, fixture_errors=fixture_errors,
                                     fixture_geometry_count=len(report["fixture_geometry"]), **restore))
            finally:
                if started:
                    call_editor(cli, workspace, "stop_simulation")
                call_editor(cli, workspace, "load_layout", layout_path=str(workspace / "blank-original.json"))
        write(output / task / "control-rpc.json", dict(native_restores=combined))


def run(resources, workspace, cli, output, offline_controls=False, panda_asset=None, virtual_site=False, native_osc=False, native_demos=False, only_task=None):
    trials = read(resources / "stage3/trials.json")["trials"]
    for task in ((only_task,) if only_task else (DRAWER, TASK)):
        bundles = {row["initial_index"]: resources / row["bundle"]
                   for row in trials if row["task"] == task}
        file = output / task / "control-rpc.json"
        report = {"cpu": inspect_cpu(bundles), "rpc": {}, "step_requests": []}
        started = False
        try:
            layout = workspace / f"{task}-seed0-guide-native-layout-contact.json"
            if panda_asset:
                scene = read(layout)
                panda, = [actor for actor in scene["actors"] if actor.get("name") == "robot0_base"]
                panda["asset_path"] = panda_asset
                layout = file.parent / "alternate-panda-layout.json"
                write(layout, scene)
            call_editor(cli, workspace, "load_layout", layout_path=str(layout))
            call_editor(cli, workspace, "start_simulation", program_name="external")
            started = True
            with grpc.insecure_channel("127.0.0.1:50051") as channel:
                grpc.channel_ready_future(channel).result(timeout=15)
                server = rpc.GrpcServiceStub(channel)
                inspect_runtime(server, report, bundles)
                if virtual_site:
                    from stage3.orcalab_virtual_site import probe as site_probe

                    report["virtual_site"] = site_probe(server, bundles[0])
                if native_osc:
                    from stage3.orcalab_native_osc import exercise

                    report["native_osc"] = {}
                    exercise(server, bundles[0], report["native_osc"])
                if native_demos:
                    from stage3.orcalab_native_osc import replay_demo

                    report["native_demos"] = []
                    for row in read(resources / "stage3/demonstrations.json")["trials"]:
                        if row["task"] == task:
                            result = replay_demo(server, (resources / row["scene"]).parent,
                                                 row["episode"], resources / row["reference_trace"])
                            report["native_demos"].append(result)
                if offline_controls:
                    from stage3.orcalab_cpu_actuators import probe

                    probe(server, file.parent / "offline-controls", bundles[0])
        finally:
            write(file, report)
            if started:
                call_editor(cli, workspace, "stop_simulation")
            call_editor(cli, workspace, "load_layout", layout_path=str(workspace / "blank-original.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("resources", "workspace", "cli", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--offline-controls", action="store_true")
    parser.add_argument("--panda-asset", help="Substitute an imported Panda asset in a copy of each layout")
    parser.add_argument("--separate-fixture-layouts", action="store_true")
    parser.add_argument("--virtual-site", action="store_true")
    parser.add_argument("--native-osc", action="store_true")
    parser.add_argument("--native-demos", action="store_true")
    parser.add_argument("--task", choices=(DRAWER, TASK))
    args = parser.parse_args()
    if args.separate_fixture_layouts:
        inspect_fixture_layouts(args.resources, args.workspace, args.cli, args.output, args.panda_asset)
    else:
        run(args.resources, args.workspace, args.cli, args.output, args.offline_controls, args.panda_asset, args.virtual_site, args.native_osc, args.native_demos, args.task)
