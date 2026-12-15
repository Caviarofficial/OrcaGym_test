"""Probe native OrcaLab camera registration and still frames on a saved pilot scene."""

import argparse
import json
from pathlib import Path
import subprocess
import time

from google.protobuf.json_format import MessageToDict
import grpc
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc
from scipy.spatial.transform import Rotation

from stage3.orcalab_stream_probe import capture_live

# Native forward/up are +Y/+Z, whereas the LIBERO camera uses -Z/+Y.
NATIVE_CAMERA_BASIS = Rotation.from_euler("x", -90, degrees=True)


def call_editor(cli, workspace, name, **kwargs):
    command = [str(cli), "-w", str(workspace), name, "--json", json.dumps(kwargs)]
    result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=30)
    envelope = json.loads(result.stdout)
    if envelope.get("isError"):
        raise RuntimeError(envelope)
    response = json.loads(envelope["content"][0]["text"])
    if isinstance(response, dict) and (response.get("error") or response.get("success") is False):
        raise RuntimeError(response)
    return response


def probe(layout, inputs, workspace, cli, output):
    def call(name, **kwargs):
        return call_editor(cli, workspace, name, **kwargs)

    output.mkdir(parents=True, exist_ok=True)
    targets = json.loads(inputs.read_text())["cameras"]
    try:
        call("load_layout", layout_path=str(layout))
        camera_prefabs = {"agentview": "mujococamera256", "robot0_eye_in_hand": "mujococamera512"}
        for name, target in targets.items():
            call("add_actor", actor_name=name, actor_path=f"prefabs/{camera_prefabs[name]}")
            rotation = Rotation.from_matrix([target["rotation"][i:i + 3] for i in (0, 3, 6)]) * NATIVE_CAMERA_BASIS
            call("set_actor_transform", actor_path=f"/{name}", position=target["position"],
                 rotation=rotation.as_euler("xyz", degrees=True).tolist(), scale=1.0)
        call("save_layout", layout_path=str(output / "camera-world-poses-layout.json"))
        call("start_simulation", program_name="external")
        with grpc.insecure_channel("127.0.0.1:50051") as channel:
            server = rpc.GrpcServiceStub(channel)
            names = []
            for _ in range(15):
                try:
                    samples = server.GetCameraNames(pb.GetCameraNamesRequest(), timeout=2)
                    names = list(samples.camera_names)
                    if len(names) == len(targets):
                        break
                except grpc.RpcError:
                    pass
                time.sleep(.5)
            record = dict(cameras=names, requested_world_poses=targets,
                          platform=call("get_simulation_state"), cameras_mounted=False)
            try:
                source = server.LoadLocalEnv(pb.LoadLocalEnvRequest(req_type=pb.LoadLocalEnvRequest.XML_FILE_CONTENT),
                                             timeout=5)
                if source.xml_content:
                    (output / "runtime-generated.xml").write_bytes(source.xml_content)
                record["model"] = {key: value for key, value in MessageToDict(source).items()
                                   if key != "xmlContent"}
                record["model_counts"] = MessageToDict(server.QueryModelInfo(pb.QueryModelInfoRequest(), timeout=3))
                record["properties"] = {name: MessageToDict(server.GetCameraProperties(
                    pb.GetCameraPropertiesRequest(camera_name=name), timeout=3)) for name in names}
                png = server.GetCameraFramePNG(pb.GetCameraFramePNGRequest(image_path=str(output / "native.png")),
                                               timeout=12)
                record["still"] = MessageToDict(png)
                try:
                    if len(names) == len(targets):
                        role_map = {role: next((name for name in names if name.startswith(prefab)), None)
                                    for role, prefab in camera_prefabs.items()}
                        if all(role_map.values()):
                            record["indexed_streams"] = capture_live(role_map, targets, output)
                        else:
                            record["indexed_streams_error"] = f"Could not bind roles: {role_map}"
                except (grpc.RpcError, ValueError, TimeoutError, OSError) as exc:
                    record["indexed_streams_error"] = f"{type(exc).__name__}: {exc}"
            except (grpc.RpcError, ValueError) as exc:
                record["capture_error"] = str(exc)
            (output / "camera-probe.json").write_text(json.dumps(record, indent=2) + "\n")
    finally:
        try:
            call("stop_simulation")
        finally:
            call("load_layout", layout_path=str(workspace / "blank-original.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("layout", "inputs", "workspace", "cli", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    probe(*(getattr(args, name).resolve() for name in ("layout", "inputs", "workspace", "cli", "output")))
