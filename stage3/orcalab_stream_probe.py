"""Measure whether native camera messages carry an injected simulate_index."""

import asyncio
import json
import time

import grpc
import websockets
import av
import numpy as np
from orca_gym.protos import mjc_message_pb2 as pb
from orca_gym.protos import mjc_message_pb2_grpc as rpc


async def capture_stub(server, role_map, targets, frames, output, *, joint_index=None, retransmit=False):
    """Keep real engine indices separate from client-side receive order."""
    ports = [18765 + i for i in range(len(role_map))]
    evidence = {}
    enabled = []
    requests = []
    connected = {role: asyncio.Event() for role in role_map}
    try:
        for (role, name), port in zip(role_map.items(), ports, strict=True):
            server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=False), timeout=3)
            response = server.SetCameraProperties(pb.SetCameraPropertiesRequest(
                camera_name=name, property=pb.CameraProperty(color_port=port, width=256, height=256,
                                                            capture_rgb=True, use_nvenc=False,
                                                            vertical_fov=float(targets[role]["fovy"]))), timeout=3)
            if response.status != pb.SetCameraPropertiesResponse.SUCCESS:
                raise ValueError(response.error_message)
            response = server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=True),
                                                  timeout=3)
            if response.status:
                raise ValueError(response.error_message)
            enabled.append(name)

        async def capture_one(role, port):
            async for socket in websockets.connect(f"ws://127.0.0.1:{port}", open_timeout=2):
                connected[role].set()
                with (output / f"{role}.h264").open("wb") as video:
                    headers, payload_sizes = [], []
                    try:
                        for _ in range(180 if joint_index is not None else 40):
                            message = await asyncio.wait_for(socket.recv(), timeout=3.0)
                            if not isinstance(message, bytes) or len(message) <= 8:
                                continue
                            index = int.from_bytes(message[:8], "little")
                            headers.append(index)
                            video.write(message[8:])
                            payload_sizes.append(len(message) - 8)
                            if set(frames).issubset(headers):
                                break
                    except TimeoutError:
                        pass
                    finally:
                        evidence[role] = dict(port=port, headers=headers, payload_sizes=payload_sizes,
                                              registered_name=role_map[role], messages=len(headers))
                    return

        async def update():
            snapshot = server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=3)
            if not snapshot.qpos:
                raise ValueError("No initialized runtime state for camera update")
            await asyncio.gather(*(event.wait() for event in connected.values()))
            for number, index in enumerate(frames):
                qpos = list(snapshot.qpos)
                if joint_index is not None:
                    qpos[joint_index] += .15 * (number % 2)
                begin = time.time_ns()
                first_ack = None
                submissions = 12 if joint_index is None or retransmit else 1
                request = pb.UpdateLocalEnvRequest(qpos=qpos, time=number * .002,
                                                   simulate_index=index, request_idr=True)
                for _ in range(submissions):
                    await asyncio.to_thread(server.UpdateLocalEnv, request, timeout=3)
                    if first_ack is None:
                        first_ack = time.time_ns()
                    await asyncio.sleep(.06 if joint_index is None or retransmit else .65)
                requests.append(dict(index=index, client_send_ns=begin, client_ack_ns=first_ack,
                                     hold_end_ns=time.time_ns(), submissions=submissions,
                                     joint_value=None if joint_index is None else qpos[joint_index]))

        try:
            await asyncio.wait_for(asyncio.gather(
                update(), *(capture_one(n, p) for n, p in zip(role_map, ports, strict=True))), timeout=16)
        except TimeoutError:
            pass
    finally:
        for name in enabled:
            server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(camera_name=name, enabled=False), timeout=3)
    return dict(requested_indices=frames, cameras=evidence, requests=requests, shared_raw_headers=sorted(
        set.intersection(*(set(v["headers"]) for v in evidence.values())) if evidence else set()))


def decode_single_packets(indexed, output):
    frames = {}
    for role, camera in indexed["cameras"].items():
        decoder = av.CodecContext.create("h264", "r")
        by_header = {}
        with (output / f"{role}.h264").open("rb") as source:
            for header, length in zip(camera["headers"], camera["payload_sizes"], strict=True):
                try:
                    packet = av.Packet(source.read(length))
                    packet.pts = header
                    decoded = decoder.decode(packet)
                except av.error.FFmpegError:
                    continue
                for frame in decoded:
                    if frame.pts is not None:
                        by_header[frame.pts] = frame.to_ndarray(format="rgb24")
        try:
            pending = decoder.decode(None)
        except av.error.FFmpegError:
            pending = []
        for frame in pending:
            if frame.pts is not None:
                by_header[frame.pts] = frame.to_ndarray(format="rgb24")
        frames[role] = by_header
    if len(frames) != 2:
        return []
    shared = sorted(set.intersection(*(set(view) for view in frames.values())))
    for stamp in shared:
        values = {role: view[stamp] for role, view in frames.items()}
        np.savez_compressed(output / f"pair-{stamp}.npz", **values)
    return shared


def capture_live(role_map, targets, output):
    with grpc.insecure_channel("127.0.0.1:50051") as channel:
        result = asyncio.run(capture_stub(rpc.GrpcServiceStub(channel), role_map, targets,
                                          [1201, 1202, 1203], output))
    result["paired_decoded_headers"] = decode_single_packets(result, output)
    (output / "indexed-streams.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def analyse_held_steps(result, output):
    views = sorted(result["cameras"])
    intervals = []
    for request in result["requests"]:
        # Associate samples by a host-time window for this diagnostic only.
        # Wait 150 ms beyond acknowledgment to discard renderer/encoder transition frames.
        start = request["client_ack_ns"] + 150_000_000
        end = request["hold_end_ns"]
        candidates = [stamp for stamp in result["paired_decoded_headers"] if start <= stamp < end]
        pairs = []
        for stamp in candidates:
            with np.load(output / f"pair-{stamp}.npz", allow_pickle=False) as arrays:
                pairs.append({role: arrays[role].astype(np.float64) for role in views})
        if pairs:
            intervals.append(dict(index=request["index"], joint_value=request["joint_value"],
                                  pairs=len(pairs), mean={role: np.mean([pair[role] for pair in pairs], axis=0)
                                                          for role in views}))
    differences = []
    for i, left in enumerate(intervals):
        for right in intervals[i + 1:]:
            differences.append(dict(indices=[left["index"], right["index"]],
                                    same_pose=left["joint_value"] == right["joint_value"],
                                    mean_absolute_rgb_delta={role: float(np.abs(
                                        left["mean"][role] - right["mean"][role]).mean()) for role in views}))
    return dict(method="post-acknowledgment host-time windows for held snapshots",
                windows=[{key: value for key, value in row.items() if key != "mean"} for row in intervals],
                comparisons=differences,
                echoed_requested_indices=sorted(set(result["requested_indices"]) & set(result["shared_raw_headers"])))


def capture_held_steps(server, role_map, targets, joint_index, output, retransmit):
    output.mkdir(parents=True, exist_ok=True)
    result = asyncio.run(capture_stub(server, role_map, targets, [4101, 4102, 4103, 4104, 4105],
                                      output, joint_index=joint_index, retransmit=retransmit))
    result["paired_decoded_headers"] = decode_single_packets(result, output)
    result["retransmit_same_step"] = retransmit
    result["held_state_checks"] = analyse_held_steps(result, output)
    (output / "held-state-streams.json").write_text(json.dumps(result, indent=2) + "\n")
    return result["held_state_checks"]
