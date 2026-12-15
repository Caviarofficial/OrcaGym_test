"""Compare complete matched closed-loop trials and emit per-task results."""

import argparse
import json
from pathlib import Path

import numpy as np


def discordance_upper_bound(disagreements, trials):
    # One-sided 95% Wilson limit. The limit stays positive when no pair differed.
    z = 1.6448536269514722
    p = disagreements / trials
    z2 = z * z / trials
    return (p + z2 / 2 + z * np.sqrt(p * (1 - p) / trials + z2 / (4 * trials))) / (1 + z2)


def compare(reference, candidate):
    native = json.loads((reference / "report.json").read_text())
    actual = json.loads((candidate / "report.json").read_text())
    for key in ("max_steps", "trials", "parallelism", "warmup_steps", "tasks",
                "bundle_manifest_sha256", "checkpoint_sha256", "policy_config_sha256",
                "backbone", "policy_seed"):
        if native[key] != actual[key]:
            raise ValueError(f"Run configuration differs: {key}")
    if native.get("initial_offset", 0) != actual.get("initial_offset", 0):
        raise ValueError("Initial-state offsets differ")
    rng = np.random.default_rng(0)
    report = []
    for task in native["tasks"]:
        rows = [[row for row in report_["results"] if row["task"] == task]
                for report_ in (native, actual)]
        if any(len(side) != native["trials"] for side in rows):
            raise ValueError(f"Incomplete trials: {task}")
        trial_details = []
        for left, right in zip(*rows):
            for key in ("trial", "initial_index", "policy_seed"):
                if left[key] != right[key]:
                    raise ValueError(f"Unpaired trial: {task}, {key}")
            with np.load(reference / left["trace"]) as a, np.load(candidate / right["trace"]) as b:
                first = {}
                for key in ("states", "actions", "input_frame_sha256", "dones"):
                    count = min(len(a[key]), len(b[key]))
                    differing = np.flatnonzero(np.any(
                        (a[key][:count] != b[key][:count]).reshape(count, -1), axis=1))
                    first[key] = int(differing[0]) if len(differing) else (
                        count if len(a[key]) != len(b[key]) else None
                    )
            trial_details.append(dict(trial=left["trial"], initial_index=left["initial_index"],
                                      policy_seed=left["policy_seed"],
                                      reference_success=left["success"], candidate_success=right["success"],
                                      reference_steps=left["steps"], candidate_steps=right["steps"],
                                      first_difference=first))
        native_success = np.array([r["success"] for r in rows[0]], dtype=int)
        candidate_success = np.array([r["success"] for r in rows[1]], dtype=int)
        delta = candidate_success - native_success
        bootstrap = rng.choice(delta, (10000, len(delta)), replace=True).mean(axis=1)
        report.append(dict(task=task, trials=len(delta),
                           reference_success=int(native_success.sum()),
                           candidate_success=int(candidate_success.sum()),
                           improved=int((delta == 1).sum()), regressed=int((delta == -1).sum()),
                           paired_delta=float(delta.mean()),
                           bootstrap_95_ci=np.quantile(bootstrap, [.025, .975]).tolist(),
                           discordance_95_upper=float(discordance_upper_bound(
                               int(np.count_nonzero(delta)), len(delta))),
                           details=trial_details))
    return report


def qualify(repeatability, candidate):
    repeat = {row["task"]: row for row in repeatability}
    if len(candidate) != 10 or len(repeat) != 10 or set(repeat) != {row["task"] for row in candidate}:
        raise ValueError("Qualification requires all ten LIBERO-Goal tasks")
    rows = []
    for row in candidate:
        again = repeat[row["task"]]
        if row["trials"] != 20 or again["trials"] != 20:
            raise ValueError("Qualification requires 20 trials per task")
        if row["reference_success"] != again["reference_success"]:
            raise ValueError(f"Mismatched reference result: {row['task']}")
        floor = min(again["reference_success"], again["candidate_success"]) - 1
        rows.append(dict(task=row["task"], minimum_successes=max(0, floor),
                         candidate_success=row["candidate_success"],
                         passed=row["candidate_success"] >= floor))
    baseline = sum(row["reference_success"] for row in repeat.values())
    repeat_total = sum(row["candidate_success"] for row in repeat.values())
    total = sum(row["candidate_success"] for row in candidate)
    total_floor = max(0, min(baseline, repeat_total) - 10)
    return dict(passed=all(row["passed"] for row in rows) and total >= total_floor,
                minimum_successes=total_floor, candidate_success=total, total_trials=200,
                tasks=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--repeatability", type=Path)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    report = compare(args.reference, args.candidate)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if args.repeatability is not None:
        if args.qualification is None:
            parser.error("--repeatability also requires --qualification")
        baseline = json.loads(args.repeatability.read_text())
        result = qualify(baseline, report)
        args.qualification.write_text(json.dumps(result, indent=2) + "\n")
        raise SystemExit(not result["passed"])
