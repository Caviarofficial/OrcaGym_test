"""Verify paired LIBERO coverage and aggregate results by suite and scene."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def summarize(bundle, protocol, paired_runs):
    manifest = read(bundle / "manifest.json")
    all_tasks = manifest["tasks"]
    suites = manifest["suites"]
    task_set = set(all_tasks)
    standard = {"libero_spatial", "libero_object", "libero_goal", "libero_10"}
    if not standard.issubset(suites) or any(len(suites[name]) != 10 for name in standard):
        raise ValueError("Expected the four standard LIBERO suites")
    if len(all_tasks) != sum(map(len, suites.values())) or task_set != {
        name for names in suites.values() for name in names
    }:
        raise ValueError("Task registry contains missing or repeated names")
    checks = {name: protocol[f"{name}-000"] for name in all_tasks}
    results = {name: [] for name in all_tasks}
    for paired in paired_runs:
        if {row["task"] for row in paired} != task_set or len(paired) != len(task_set):
            raise ValueError("Closed-loop results differ from the task registry")
        for row in paired:
            results[row["task"]].append(row)
    seeds = set()
    for name, runs in results.items():
        keys = {(detail["initial_index"], detail["policy_seed"])
                for row in runs for detail in row["details"]}
        if set(suites) == standard and keys != {(0, 0), (1, 1)}:
            raise ValueError(f"{name} requires both requested paired seeds")
        if len(keys) != sum(row["trials"] for row in runs):
            raise ValueError(f"Repeated trial in {name}")
        seeds.update(seed for _, seed in keys)
    for name, expected in manifest["sha256"].items():
        with (bundle / name).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"Bundle file changed: {name}")

    def totals(names):
        return {
            "tasks": len(names),
            "trials": sum(row["trials"] for name in names for row in results[name]),
            "reference_success": sum(row["reference_success"] for name in names for row in results[name]),
            "candidate_success": sum(row["candidate_success"] for name in names for row in results[name]),
            "regressions": sum(row["regressed"] for name in names for row in results[name]),
            "improvements": sum(row["improved"] for name in names for row in results[name]),
        }

    metadata = {name: read(bundle / name / "task.json") for name in all_tasks}
    layouts = Counter(meta["scenario"] for meta in metadata.values() if meta["scenario"])
    scene_families = Counter(meta["problem"] for meta in metadata.values())
    predicate_counts = Counter(goal[0] for meta in metadata.values() for goal in meta["goals"])
    return dict(
        libero_revision=manifest["libero_revision"],
        policy_seeds=sorted(seeds),
        **totals(all_tasks),
        scenes=dict(named_layouts=layouts, problem_families=scene_families,
                    task_scene_instances=len(metadata),
                    distinct_scene_xml=len({digest for path, digest in manifest["sha256"].items()
                                            if path.endswith("/scene.xml")})),
        predicates=predicate_counts,
        suites={suite: totals(names) for suite, names in suites.items()},
        per_task={name: totals([name]) for name in all_tasks},
        protocol_max_delta={key: max(row[key] for row in checks.values())
                            for key in next(iter(checks.values()))},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("paired", type=Path, nargs="+")
    args = parser.parse_args()
    result = summarize(args.bundle, read(args.protocol), [read(path) for path in args.paired])
    args.output.write_text(json.dumps(result, indent=2) + "\n")
