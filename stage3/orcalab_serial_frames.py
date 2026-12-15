"""Diagnose native unmarked PNG acquisition with one outstanding request."""

import hashlib
import math
import time
from uuid import uuid4

from PIL import Image
from orca_gym.protos import mjc_message_pb2 as pb

from stage3.inputs import write


CAMERAS = ("mujococamera256", "mujococamera512")


def probe(server, output, moving_index, settle_seconds=0.0, step_before_capture=False):
    output.mkdir(parents=True, exist_ok=False)
    query = pb.QueryAllQposQvelQaccRequest()
    server.SetSimulationState(pb.SetSimulationStateRequest(state=pb.PAUSED), timeout=4)
    if step_before_capture:
        server.SetOptTimestep(pb.SetOptTimestepRequest(timestep=.002), timeout=4)
    timestep = server.QueryOptConfig(pb.QueryOptConfigRequest(), timeout=4).timestep
    if step_before_capture and not math.isclose(timestep, .002, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Unexpected runtime timestep: {timestep}")
    snapshot = server.QueryAllQposQvelQacc(query, timeout=4)
    initial = list(snapshot.qpos)
    zero_velocity = [0.0] * len(snapshot.qvel)
    report = {"world_session": uuid4().hex, "samples": [],
              "render_completion_barrier": None, "physical_step_verified": False,
              "settle_seconds": settle_seconds, "step_before_capture": step_before_capture,
              "configured_timestep_seconds": timestep}
    try:
        for reset in (0, 1):
            for index, displacement in enumerate((0.0, .15, .15, 0.0)):
                state = initial.copy()
                state[moving_index] += displacement
                sample = {"client_sequence": index, "client_generation": reset,
                          "requested_index": 7300 + index, "frames": {},
                          "confirmed_physical_substep": None}
                report["samples"].append(sample)
                folder = output / f"generation-{reset}" / f"sequence-{index}"
                folder.mkdir(parents=True)
                server.SetQpos(pb.SetQposRequest(qpos=state), timeout=4)
                server.SetQvel(pb.SetQvelRequest(qvel=zero_velocity), timeout=4)
                server.MJ_Forward(pb.MJ_ForwardRequest(), timeout=4)
                before = server.QueryAllQposQvelQacc(query, timeout=4)
                if not all(math.isclose(a, b, abs_tol=1e-7, rel_tol=0)
                           for a, b in zip(before.qpos, state, strict=True)):
                    raise ValueError("OrcaLab did not read back the requested pose before capture")
                if step_before_capture:
                    acknowledgement = server.MJ_Step(pb.MJ_StepRequest(nstep=1), timeout=4)
                    stepped = server.QueryAllQposQvelQacc(query, timeout=4)
                    sample["requested_steps"] = 1
                    sample["step_acknowledgement_bytes"] = len(acknowledgement.SerializeToString())
                    sample["qpos_delta_after_step"] = max(abs(a - b)
                                                           for a, b in zip(before.qpos, stepped.qpos, strict=True))
                    before = stepped
                    state = list(stepped.qpos)
                begin = time.monotonic_ns()
                server.UpdateLocalEnv(pb.UpdateLocalEnvRequest(
                    qpos=state, time=index * .002, simulate_index=7300 + index,
                    request_idr=True), timeout=4)
                sample["update_ack_elapsed_ns"] = time.monotonic_ns() - begin
                if settle_seconds:
                    time.sleep(settle_seconds)
                response = server.GetCameraFramePNG(pb.GetCameraFramePNGRequest(image_path=str(folder)), timeout=8)
                sample["rpc_poses"] = {item.name: {"position": list(item.pos), "quaternion": list(item.quat)}
                                       for item in response.name_transform}
                deadline = time.monotonic() + 4
                while time.monotonic() < deadline:
                    for camera in CAMERAS:
                        if camera in sample["frames"]:
                            continue
                        path = folder / "color" / f"{camera}_color_0.png"
                        try:
                            with Image.open(path) as image:
                                image.load()
                                if image.size != (256, 256):
                                    raise ValueError(f"{camera} returned size {image.size}")
                                rgb = image.convert("RGB").tobytes()
                        except OSError:
                            continue
                        sample["frames"][camera] = {"sha256_rgb_uint8": hashlib.sha256(rgb).hexdigest(),
                                                     "file": str(path.relative_to(output))}
                    if len(sample["frames"]) == len(CAMERAS):
                        break
                    time.sleep(.04)
                after = server.QueryAllQposQvelQacc(query, timeout=4)
                sample["runtime_pose_held"] = before.qpos == after.qpos and before.qvel == after.qvel
                sample["runtime_moving_joint_position"] = before.qpos[moving_index]
                if not sample["runtime_pose_held"]:
                    raise ValueError("Runtime positions or velocities changed during capture")
                sample["missing_cameras"] = sorted(set(CAMERAS) - sample["frames"].keys())
                sample["elapsed_ns"] = time.monotonic_ns() - begin
                sample["usable_for_official_evaluation"] = False
    finally:
        write(output / "serial-frames.json", report)
    return report


def audit_faults(first, second):
    """Run the frame contract against captured pixels and injected producer stamps."""
    from dataclasses import replace

    import numpy as np

    from stage3.frames import Frame, SampleStamp, validate_frames
    from stage3.inputs import read

    def load_run(folder):
        info = read(folder / "serial-frames.json")
        frames = {}
        for sample in info["samples"]:
            generation, sequence = sample["client_generation"], sample["client_sequence"]
            stamp = SampleStamp(info["world_session"], generation, sample["requested_index"],
                                sequence, sequence * .002)
            pair = {}
            for name, details in sample["frames"].items():
                with Image.open(folder / details["file"]) as image:
                    rgb = np.asarray(image.convert("RGB"))
                if hashlib.sha256(rgb.tobytes()).hexdigest() != details["sha256_rgb_uint8"]:
                    raise ValueError(f"Captured image digest differs: {details['file']}")
                pair[name] = Frame(name, stamp, rgb)
            frames[generation, sequence] = pair
        return frames

    before, after = load_run(first), load_run(second)
    cases = []
    valid_pairs = 0
    for generation, sequence in ((0, 1), (0, 2), (1, 1), (1, 2)):
        current = after[generation, sequence]
        target = current[CAMERAS[0]].stamp
        validate_frames(reversed(list(current.values())), CAMERAS, target, 256)
        valid_pairs += 1
        sources = {
            "late_previous_step": after[generation, sequence - 1],
            "future_frame_out_of_order": after[generation, sequence + 1],
            "from_other_acquisition_same_step": before[generation, sequence],
        }
        if generation:
            sources["prior_generation_reused_step"] = after[0, sequence]
        if sequence == 2:
            sources["prior_step_same_pose"] = after[generation, 1]
        for affected, other in (CAMERAS, CAMERAS[::-1]):
            injected = {kind: [current[other], pair[affected]] for kind, pair in sources.items()}
            injected["missing_one_view"] = [current[other]]
            injected["duplicated_view"] = [current[other], current[other]]
            injected["truncated_rgb"] = [current[other], replace(current[affected], rgb=current[affected].rgb[:-1])]
            for kind, frames in injected.items():
                try:
                    validate_frames(frames, CAMERAS, target, 256)
                except ValueError as exc:
                    cases.append(dict(case=kind, camera=affected, generation=generation, sequence=sequence,
                                      rejected=True, detail=str(exc)))
                else:
                    raise AssertionError(f"Frame contract accepted {kind} for {affected}")
    return dict(stamp_source="injected client identities for validator testing only",
                source_images="unmarked native PNGs", valid_reordered_pairs=valid_pairs, cases=cases,
                official_physical_substep_verified=False)


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = audit_faults(args.first, args.second)
    write(args.output, report)
    print(f"{len(report['cases'])} faults rejected; {report['valid_reordered_pairs']} reordered pairs accepted")
