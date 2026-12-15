"""Summarize the exact 80-trial CPU regression against the frozen stage-two traces."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from stage2.paired_report import compare
from stage3.inputs import SUITES, read, write


def report(resources):
    inputs = read(resources / "stage3/trials.json")
    suites = {row["task"]: row["suite"] for row in inputs["trials"]}
    counts = {suite: Counter(trials=0, original=0, prior_cpu=0, current_cpu=0,
                             outcome_agreement=0, identical_traces=0) for suite in SUITES}
    results = []
    warmup_delta = 0.0
    for seed in (0, 1):
        old = resources / f"stage2/standard-seed{seed}-candidate"
        new = resources / f"stage3/cpu-seed{seed}"
        original = resources / f"stage2/standard-seed{seed}-reference"
        old_rows = {row["task"]: row for row in read(old / "report.json")["results"]}
        new_rows = {row["task"]: row for row in read(new / "report.json")["results"]}
        original_rows = {row["task"]: row for row in read(original / "report.json")["results"]}
        for task_result in compare(old, new):
            task = task_result["task"]
            previous = old_rows[task]
            current = new_rows[task]
            reference = original_rows[task]
            detail, = task_result["details"]
            count = counts[suites[task]]
            count["trials"] += 1
            count["original"] += reference["success"]
            count["prior_cpu"] += previous["success"]
            count["current_cpu"] += current["success"]
            count["outcome_agreement"] += reference["success"] == previous["success"] == current["success"]
            count["identical_traces"] += all(value is None for value in detail["first_difference"].values())
            with np.load(old / previous["trace"]) as before, np.load(new / current["trace"]) as after:
                warmup_delta = max(warmup_delta, float(np.max(np.abs(before["states"][:6] - after["states"][:6]))))
            results.append(dict(task=task, suite=suites[task], seed=seed,
                                original=reference["success"], **detail))
    if any(row["trials"] != 20 for row in counts.values()):
        raise ValueError("Expected precisely 20 trials per suite")
    summary = dict(suites=counts, warmup_state_max_abs_delta=warmup_delta, results=results)
    write(resources / "stage3/cpu-regression.json", summary)
    return counts, warmup_delta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    print(report(parser.parse_args().resources.resolve()))
