"""Compare two renderers on exactly the same recorded scenes and robot states."""

import argparse
from pathlib import Path

import numpy as np

from stage2.evaluate import FrozenPolicy
from stage2.replay import PROPRIO, VIEWS
from stage3.inputs import read, write


def compare(resources, task, alternate, output, run_policy):
    case = next(row for row in read(resources / "stage3/trials.json")["trials"] if row["task"] == task)
    source = resources / "stage2"
    original = resources / "stage3/render-calibration" / (task + ".npz")
    policy = None
    if run_policy:
        provenance = read(source / "policy-provenance.json")
        backbone = (source / "hf-cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
                    / "snapshots" / provenance["backbone_revision"])
        policy = FrozenPolicy(source / "policy-release/bin/python", source / "smolvla", backbone)
    try:
        with np.load(original, allow_pickle=False) as expected, np.load(alternate, allow_pickle=False) as actual:
            np.testing.assert_array_equal(expected["trace_indices"], actual["trace_indices"])
            np.testing.assert_array_equal(expected["states"], actual["states"])
            np.testing.assert_array_equal(expected["fixtures"], actual["fixtures"])
            results = []
            for index, trace_index in enumerate(expected["trace_indices"]):
                row = dict(trace_index=int(trace_index), views={})
                for view in VIEWS:
                    before, after = expected[view][index], actual[view][index]
                    if before.shape != after.shape or after.dtype != np.uint8:
                        raise ValueError(f"Unexpected image format: {view}, sample {trace_index}")
                    delta = np.abs(before.astype(np.int16) - after)
                    row["views"][view] = dict(mean_abs=float(delta.mean()), max_abs=int(delta.max()),
                                             changed_pixels=int(np.count_nonzero(np.any(delta, axis=2))))
                if policy:
                    common = {key: expected[key][index] for key in PROPRIO}
                    policy.reset(case["policy_seed"], case["language"])
                    before_action = policy.action(common | {key: expected[key][index] for key in VIEWS})
                    policy.reset(case["policy_seed"], case["language"])
                    after_action = policy.action(common | {key: actual[key][index] for key in VIEWS})
                    row["first_action_max_abs"] = float(np.max(np.abs(before_action - after_action)))
                results.append(row)
        write(output, dict(task=task, reference=str(original), comparison=str(alternate), samples=results))
    finally:
        if policy:
            policy.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("task")
    parser.add_argument("alternate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--policy", action="store_true")
    args = parser.parse_args()
    compare(args.resources, args.task, args.alternate, args.output, args.policy)
