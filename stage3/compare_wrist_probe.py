"""Report pose, pixel and first-action deltas for the two mounted-camera snapshots."""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image

from stage2.candidate import CandidateEnv
from stage2.evaluate import FrozenPolicy
from stage2.replay import PROPRIO, VIEWS
from stage3.inputs import read, write


def compare(resources, probe, task):
    stage = resources / "stage3"
    case = next(row for row in read(stage / "trials.json")["trials"]
                if row["task"] == task and row["initial_index"] == 0)
    record = read(probe / "wrist-motion.json")
    source = resources / "stage2"
    provenance = read(source / "policy-provenance.json")
    backbone = (source / "hf-cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
                / "snapshots" / provenance["backbone_revision"])
    env = CandidateEnv(resources / case["bundle"], camera_size=256)
    policy = None
    try:
        env.reset(0)
        state = env.initial["official"][0].copy()
        env.set_init_state(state)
        joints = {}
        for native, value in record.get("runtime_scalar_joints", {}).items():
            candidates = [joint for joint in env.metadata["joint_names"] if native.endswith("joint_" + joint)]
            if len(candidates) == 1:
                expected = env.data.joint(candidates[0]).qpos.item()
                joints[candidates[0]] = dict(reference=expected, native=value, abs_delta=abs(expected - value))
        snapshots = []
        worker_env = os.environ.copy()
        worker_env.pop("PYTHONPATH", None)
        policy = FrozenPolicy(source / "policy-release/bin/python", source / "smolvla", backbone,
                              env=worker_env)
        for phase, expected_pose in zip(("before", "after"), record["reference_errors"], strict=True):
            if phase == "after":
                name = record["perturbed_joint"].split("_joint_", 1)[1]
                state[1 + env.model.joint(name).qposadr.item()] += record["perturbation"]
            obs = env.set_init_state(state)
            platform = {key: obs[key] for key in PROPRIO}
            views = {}
            for view, camera in zip(VIEWS, ("mujococamera256", "mujococamera512"), strict=True):
                path = probe / phase / "color" / f"{camera}_color_0.png"
                with Image.open(path) as file:
                    actual = np.array(file.convert("RGB"))
                if actual.shape != obs[view].shape:
                    raise ValueError(f"Unexpected native capture shape: {actual.shape}")
                platform[view] = actual
                delta = np.abs(obs[view].astype(np.int16) - actual)
                views[view] = dict(pixel_mean_abs=float(delta.mean()),
                                   changed_pixels=int(np.count_nonzero(np.any(delta != 0, axis=2))))
            policy.reset(case["policy_seed"], case["language"])
            expected_action = policy.action(obs).copy()
            policy.reset(case["policy_seed"], case["language"])
            actual_action = policy.action(platform).copy()
            snapshots.append(dict(phase=phase, wrist_pose_error=expected_pose, views=views,
                                  reference_first_action=expected_action.tolist(),
                                  native_pixels_first_action=actual_action.tolist(),
                                  first_action_max_abs=float(np.max(np.abs(expected_action - actual_action)))))
        write(probe / "first-action-comparison.json",
              dict(task=task, original_native_scalar_joints=joints, samples=snapshots,
                   scope="Frozen LIBERO proprioception and language. Images rendered in the separate scenes."))
    finally:
        if policy is not None:
            policy.close()
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("task")
    args = parser.parse_args()
    compare(args.resources.resolve(), args.probe.resolve(), args.task)
