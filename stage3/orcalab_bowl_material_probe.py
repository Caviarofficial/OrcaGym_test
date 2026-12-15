"""Compare the rendered collision-overlay material on the original black bowl."""

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

import grpc
import numpy as np
from scipy.spatial.transform import Rotation
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc

from stage3.inputs import read, write
from stage3.orcalab_camera_probe import call_editor
from stage3.orcalab_contact_probe import enable_view
from stage3.orcalab_wrist_probe import capture


def run(stage, cli):
    workspace = stage / "platform"
    original = workspace / "blank-original.json"
    output = workspace / "bowl-material-verification"
    output.mkdir(exist_ok=True)

    def call(name, **kwargs):
        return call_editor(cli, workspace, name, **kwargs)

    report = {}
    for version in ("textured-import", "opacity-import"):
        package = read(workspace / version / "black_bowl.json")
        path, = package["engine_registered_paths"]
        call("load_layout", layout_path=str(original))
        started = False
        try:
            call("add_actor", actor_name="bowl_probe", actor_path=path)
            call("set_actor_transform", actor_path="/bowl_probe", position=[0, 0, .8],
                 rotation=[0, 0, 0], scale=1.0)
            position = np.array([.24, -.30, .99])
            forward = np.array([0, 0, .84]) - position
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0, 0, 1])
            right /= np.linalg.norm(right)
            up = np.cross(right, forward)
            rotation = Rotation.from_matrix(np.column_stack((right, forward, up)))
            call("add_actor", actor_name="bowl_camera", actor_path="prefabs/mujococamera256")
            call("set_actor_transform", actor_path="/bowl_camera", position=position.tolist(),
                 rotation=rotation.as_euler("xyz", degrees=True).tolist(), scale=1.0)
            call("start_simulation", program_name="external")
            started = True
            with grpc.insecure_channel("127.0.0.1:50051") as channel:
                grpc.channel_ready_future(channel).result(timeout=15)
                server = rpc.GrpcServiceStub(channel)
                xml = server.LoadLocalEnv(pb.LoadLocalEnvRequest(
                    req_type=pb.LoadLocalEnvRequest.XML_FILE_CONTENT), timeout=8)
                root = ET.fromstring(xml.xml_content)
                geoms = [item for item in root.findall(".//geom")
                         if "collision_akita_black_bowl" in item.get("name", "")]
                if len(geoms) != 40:
                    raise ValueError(f"{version}: expected 40 native colliders, got {len(geoms)}")
                enable_view(server, "mujococamera256", 31)
                state = server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=5)
                destination = output / version
                destination.mkdir(exist_ok=True)
                evidence = capture(server, destination, state.qpos, 5101)
                (destination / "native.xml").write_bytes(xml.xml_content)
                report[version] = dict(asset=path, collisions=len(geoms), capture=evidence)
        finally:
            if started:
                call("stop_simulation")
            call("load_layout", layout_path=str(original))
    write(output / "material-probe.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("cli", type=Path)
    args = parser.parse_args()
    run(args.stage.resolve(), args.cli.resolve())
