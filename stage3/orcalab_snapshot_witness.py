"""Test renderer-visible snapshot identity using OrcaLab's public local API."""

import hashlib
import math
import time
from copy import deepcopy
from uuid import uuid4

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from orca_gym.protos import mjc_message_pb2 as pb

from stage3.inputs import digest, write
from stage3.orcalab_camera_probe import NATIVE_CAMERA_BASIS


VIEWS = {"agentview": "mujococamera256", "robot0_eye_in_hand": "mujococamera512"}
WITNESSES = ("frame_witness_desk", "frame_witness_wrist")
SIZE = 384
MARGIN = (SIZE - 256) // 2
PIXELS = [(350, y) for y in (82, 154, 226, 298, 118, 190, 262, 334)]
RADIUS = 18


def add_witnesses(layout):
    source, = [actor for actor in layout["actors"] if actor["name"] == "cream_cheese_1_main"]
    for number, name in enumerate(WITNESSES):
        actor = deepcopy(source)
        actor.update(name=name, path=f"/{name}")
        actor["transform"].update(position=[number, 0, -3], scale=.05)
        layout["actors"].append(actor)


def configure_overscan(server, names, targets):
    for role, camera in VIEWS.items():
        name, = [name for name in names if name.startswith(camera)]
        half_angle = math.radians(targets[role]["fovy"]) / 2
        fov = math.degrees(2 * math.atan(SIZE / 256 * math.tan(half_angle)))
        for enabled in (False, True):
            response = server.SetStreamingEnabled(pb.SetStreamingEnabledRequest(
                camera_name=name, enabled=enabled), timeout=4)
            if response.status:
                raise ValueError(response.error_message)
            if not enabled:
                response = server.SetCameraProperties(pb.SetCameraPropertiesRequest(
                    camera_name=name, property=pb.CameraProperty(
                        width=SIZE, height=SIZE, vertical_fov=fov, capture_rgb=True)), timeout=4)
                if response.status:
                    raise ValueError(response.error_message)


def load_pair(output, size):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        try:
            pair = {}
            for role, camera in VIEWS.items():
                with Image.open(output / "color" / f"{camera}_color_0.png") as image:
                    if image.size != (size, size):
                        raise ValueError(f"{role}: received {image.size}, expected {(size, size)}")
                    pair[role] = np.asarray(image.convert("RGB"))
            return pair
        except OSError:
            time.sleep(.05)
    raise TimeoutError(f"Incomplete OrcaLab PNG pair in {output}")


def get_scores(pair, baseline):
    scores = {}
    for role in VIEWS:
        difference = np.abs(pair[role].astype(np.int16) - baseline[role]).max(axis=2)
        scores[role] = [float(difference[y-RADIUS:y+RADIUS, x-RADIUS:x+RADIUS].mean())
                        for x, y in PIXELS]
    return scores


def check_symbol(scores, expected):
    for role in VIEWS:
        values = scores[role]
        other = max(value for index, value in enumerate(values) if index != expected)
        if values[expected] < 4 or values[expected] < 2 * max(other, 1):
            raise ValueError(f"{role}: expected marker {expected}, guard scores {values}")


def witness_position(pose, fovy, slot):
    x, y = PIXELS[slot]
    distance = .06
    scale = distance * math.tan(math.radians(fovy) / 2) / 128
    camera_to_world = Rotation.from_quat(pose["xyzw"]) * NATIVE_CAMERA_BASIS.inv()
    return np.asarray(pose["position"]) + camera_to_world.apply(
        [(x - SIZE / 2) * scale, (SIZE / 2 - y) * scale, -distance])


def probe_witness(server, names, targets, joints, capture, moving_index, output, reset_from=None):
    output.mkdir(parents=True, exist_ok=False)
    qpos = np.asarray(server.QueryAllQposQvelQacc(pb.QueryAllQposQvelQaccRequest(), timeout=4).qpos)
    addresses = []
    for name in WITNESSES:
        joint, = [joint for joint in joints if joint.name.startswith(name) and joint.type == 0]
        addresses.append(joint.qpos_idx_start)
    report = {"capture_run_id": uuid4().hex, "reset_from": str(reset_from) if reset_from else None,
              "marker_qpos_addresses": addresses, "raw_size": SIZE, "crop_margin": MARGIN,
              "guard_centers": PIXELS, "samples": []}
    source = (slice(MARGIN, SIZE - MARGIN), slice(MARGIN, SIZE - MARGIN))
    baselines = {}
    poses = {}
    nominal = {}
    captured = {}

    def take(name, snapshot, step, size):
        folder = output / name
        result = capture(server, folder, snapshot, step)
        return result["poses"], load_pair(folder, size)

    try:
        for movement in (0, 1):
            snapshot = qpos.copy()
            snapshot[moving_index] += .15 * movement
            _, nominal[movement] = take(f"nominal-{movement}", snapshot, 6100 + movement, 256)
        configure_overscan(server, names, targets)
        for movement in (0, 1):
            snapshot = qpos.copy()
            snapshot[moving_index] += .15 * movement
            poses[movement], baselines[movement] = take(f"hidden-{movement}", snapshot, 6200 + movement, SIZE)
        bank = 4 if reset_from else 0
        for offset, movement in enumerate((0, 1, 1, 0)):
            slot = bank + offset
            snapshot = qpos.copy()
            snapshot[moving_index] += .15 * movement
            for (role, camera), address in zip(VIEWS.items(), addresses, strict=True):
                snapshot[address:address + 3] = witness_position(
                    poses[movement][camera], targets[role]["fovy"], slot)
            index = 6300 + offset
            begin = time.monotonic()
            actual_pose, pair = take(f"step-{index}", snapshot, index, SIZE)
            np.save(output / f"step-{index}" / "submitted-qpos.npy", snapshot, allow_pickle=False)
            captured[slot] = pair
            scores = get_scores(pair, baselines[movement])
            row = {"requested_step": index, "witness_slot": slot, "guard_scores": scores,
                   "snapshot_without_witness_sha256": hashlib.sha256(
                       np.delete(snapshot, [offset for address in addresses for offset in range(address, address + 7)]
                                 ).astype("<f8").tobytes()).hexdigest(),
                   "snapshot_with_witness_sha256": hashlib.sha256(snapshot.astype("<f8").tobytes()).hexdigest(),
                   "native_png_sha256": {role: digest(output / f"step-{index}" / "color"
                                                        / f"{camera}_color_0.png")
                                         for role, camera in VIEWS.items()},
                   "pose_translation_error_m": {role: math.dist(actual_pose[camera]["position"],
                                                                 poses[movement][camera]["position"])
                                                for role, camera in VIEWS.items()},
                   "crop_changed_pixels": {role: int(np.count_nonzero(
                       (pair[role][source] != baselines[movement][role][source]).any(axis=2))) for role in VIEWS},
                   "crop_marker_mean_delta": {role: float(np.abs(
                       pair[role][source].astype(np.int16) - baselines[movement][role][source]).mean())
                                              for role in VIEWS},
                   "crop_native_256_mean_delta": {role: float(np.abs(
                       pair[role][source].astype(np.int16) - nominal[movement][role]).mean()) for role in VIEWS},
                   "elapsed_s": time.monotonic() - begin}
            report["samples"].append(row)
            try:
                check_symbol(scores, slot)
                if max(row["pose_translation_error_m"].values()) > 1e-5:
                    raise ValueError("Camera pose changed between the reference image and the tagged capture")
                row["verified"] = True
            except ValueError as exc:
                row["verified"] = False
                row["error"] = str(exc)
        rejected = []
        for stale, current, movement in ((0, 3, 0), (1, 2, 1)):
            stale += bank
            current += bank
            for role in VIEWS:
                replay = {**captured[current], role: captured[stale][role]}
                try:
                    check_symbol(get_scores(replay, baselines[movement]), current)
                except ValueError:
                    rejected.append({"stale_slot": stale, "expected_slot": current, "role": role})
        report["stale_single_camera_rejections"] = rejected
        reset_rejections = []
        if reset_from:
            for offset, movement in enumerate((0, 1, 1, 0)):
                index = 6300 + offset
                old = load_pair(reset_from / f"step-{index}", SIZE)
                for role in VIEWS:
                    replay = {**captured[bank + offset], role: old[role]}
                    try:
                        check_symbol(get_scores(replay, baselines[movement]), bank + offset)
                    except ValueError:
                        reset_rejections.append({"reused_step": index, "prior_run_camera": role})
        report["previous_run_rejections"] = reset_rejections
        report["passed"] = (all(row["verified"] for row in report["samples"]) and len(rejected) == 4
                            and len(reset_rejections) == (8 if reset_from else 0))
    finally:
        write(output / "snapshot-witness.json", report)
    return report
