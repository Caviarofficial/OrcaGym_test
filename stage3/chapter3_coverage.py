"""Join the frozen 80 LIBERO trials to current CPU and OrcaLab evidence."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from stage2.candidate import CandidateEnv
from stage3.inputs import read, write


def restore_cpu(resources, row, capture):
    # Each distributed trial bundle has one reset/furniture record, independently of official indexing.
    index = row["initial_index"]
    env = CandidateEnv(resources / row["bundle"], camera_size=0)
    try:
        env.reset(0)
        goal = env.initial["official"][index]
        env.set_init_state(goal)
        actual = env.get_sim_state()
        np.testing.assert_allclose(actual, goal, rtol=0, atol=1e-8)
        return dict(restored=True, state_sha256=hashlib.sha256(actual.astype("<f8").tobytes()).hexdigest(),
                    initial_predicates=[bool(env.predicates.evaluate(item)) for item in env.metadata["goals"]],
                    closed_loop=dict(success=capture["candidate_success"], steps=capture["candidate_steps"],
                                     reference_success=capture["reference_success"],
                                     reference_steps=capture["reference_steps"]))
    finally:
        env.close()


def run(resources, output):
    stage = resources / "stage3"
    trials = read(stage / "trials.json")["trials"]
    evidence = read(stage / "cpu-regression.json")["results"]
    task_assets = read(stage / "platform/native-coverage.json")["tasks"]
    key = lambda row: (row["task"], row["initial_index"])
    cpu = {key(row): row for row in evidence}
    if len(trials) != len(cpu) or len(cpu) != 80 or len(task_assets) != 40:
        raise ValueError("Expected 80 unique runs over 40 tasks")
    restores = {}
    probes = stage / "platform/chapter3-probes"
    native_paths = sorted((probes / "fixture-restores-verified").glob("*/control-rpc.json"))
    if len(native_paths) != 2:
        raise ValueError("Expected both native fixture and coordinate restore reports")
    for path in native_paths:
        record = read(path)
        restores[path.parent.name] = record.get("native_restores", [])
    rows = []
    for row in trials:
        task, index = key(row)
        asset = task_assets[task]
        checks = [item for item in restores.get(task, []) if item["initial_index"] == index]
        rows.append(dict(task=task, suite=row["suite"], seed=row["environment_seed"], official_index=index,
                         source_instances_mapped=len(asset["instances"]),
                         exact_native_instances=asset["exact_native_instances"],
                         pending_native_instances=asset["pending_layout_instances"],
                         reopened_native_layout=asset["reopened_layout"],
                         reopened_layout_initial_index=0 if asset["reopened_layout"] else None,
                         cpu=restore_cpu(resources, row, cpu[task, index]),
                         native_coordinate_checks=checks,
                         native_full_restore_verified=False,
                         native_restore_remaining=("simulation_clock_and_controller_state"
                                                   if checks else "native_layout_not_tested"),
                         native_closed_loop_verified=False))
    if {key(row) for row in trials} != set(cpu):
        raise ValueError("Trial keys differ between the frozen and executed manifests")
    summary = dict(tasks=len(task_assets), trials=len(rows), source_mapped=len(rows),
                   cpu_restores=sum(row["cpu"]["restored"] for row in rows),
                   cpu_closed_loop=sum(bool(row["cpu"]["closed_loop"]) for row in rows),
                   native_layout_pilots=sum(bool(task["reopened_layout"]) for task in task_assets.values()),
                   native_trials_with_coordinate_checks=sum(bool(row["native_coordinate_checks"]) for row in rows),
                   native_trials_with_fixture_collider_checks=sum(
                       any(check["fixture_geometry_count"] == 4 for check in row["native_coordinate_checks"])
                       for row in rows),
                   native_full_restores_verified=0, native_closed_loop_verified=0)
    write(output, dict(summary=summary, trials=rows))
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("output", type=Path)
    run(**vars(parser.parse_args()))
