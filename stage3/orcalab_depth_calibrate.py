"""Characterize native NPY depth encoding against flat surfaces at known distances."""

import argparse
from itertools import permutations
from pathlib import Path
import time

import grpc
import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc

from stage3.inputs import write
from stage3.orcalab_camera_probe import call_editor
from stage3.orcalab_contact_probe import enable_view
from stage3.orcalab_wrist_probe import capture


def run(workspace, cli, output):
    def call(name, **kwargs):
        return call_editor(cli, workspace, name, **kwargs)

    output.mkdir(parents=True, exist_ok=True)
    data = []
    for height in (1.35, 1.7, 2.05):
        call("load_layout", layout_path=str(workspace / "blank-original.json"))
        started = False
        try:
            call("add_actor", actor_name="flat_table_depth", actor_path="assets/_runtime/libero_stage3_guide_table/table")
            call("set_actor_transform", actor_path="/flat_table_depth", position=[0, 0, .8],
                 rotation=[0, 0, 0], scale=1.0)
            call("add_actor", actor_name="depth_camera", actor_path="prefabs/mujococamera256")
            call("set_actor_transform", actor_path="/depth_camera", position=[0, 0, height],
                 rotation=[-90, 0, 0], scale=1.0)
            call("start_simulation", program_name="external")
            started = True
            with grpc.insecure_channel("127.0.0.1:50051") as channel:
                grpc.channel_ready_future(channel).result(timeout=15)
                server = rpc.GrpcServiceStub(channel)
                camera = enable_view(server, "mujococamera256", 45, depth=True)
                pose = server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4)
                target = output / f"camera-{height:.2f}"
                target.mkdir(exist_ok=True)
                report = capture(server, target, pose.qpos, 6101)
                path = target / "depth" / (camera + "_depth_0.npy")
                deadline = time.monotonic() + 5
                while not path.is_file() or path.stat().st_size < 256 * 256 * 4 + 128:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"No completed depth snapshot at {path}")
                    time.sleep(.1)
                raw = np.load(path, allow_pickle=False)
                if raw.shape != (256, 256) or raw.dtype != np.dtype(">f4"):
                    raise ValueError(f"Unexpected depth surface: {raw.dtype} {raw.shape}")
                expected = height - (.8 + .025)
                data.append((expected, raw.view(np.uint8).reshape(256, 256, 4)))
                write(target / "pose.json", dict(camera=report, known_center_ray_distance_m=expected))
        finally:
            if started:
                call("stop_simulation")
            call("load_layout", layout_path=str(workspace / "blank-original.json"))

    options = []
    for order in permutations(range(4)):
        observed = []
        for _, raw in data:
            block = np.ascontiguousarray(raw[127:129, 127:129, order]).view(">f4")
            usable = block[np.isfinite(block)]
            observed.append(float(np.median(usable.astype(np.float64))) if usable.size else None)
        error = max(abs(estimate - truth) if estimate is not None else float("inf")
                    for estimate, (truth, _) in zip(observed, data, strict=True))
        options.append(dict(order=order, observed_m=observed, max_error_m=error if np.isfinite(error) else None))
    options.sort(key=lambda row: row["max_error_m"] if row["max_error_m"] is not None else float("inf"))
    write(output / "calibration.json", dict(true_distances_m=[expected for expected, _ in data],
                                           candidates=options, declared_dtype=">f4"))
    print(options[:3], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("workspace", "cli", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(*(getattr(args, name).resolve() for name in ("workspace", "cli", "output")))
