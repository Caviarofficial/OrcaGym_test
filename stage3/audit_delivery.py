"""Recheck the manifests and pre-Euler evidence on the resources volume."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stage2.replay import TASKS
from stage3.inputs import SUITES, digest, read, write


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(resources, require_camera_witness=False):
    stage = resources / "stage3"
    trials = read(stage / "trials.json")["trials"]
    identities = {(row["task"], row["environment_seed"], row["initial_index"]) for row in trials}
    require(len(trials) == len(identities) == 80, "Expected 80 distinct trial inputs")
    require(Counter((row["suite"], row["environment_seed"]) for row in trials) ==
            {(suite, seed): 10 for suite in SUITES for seed in (0, 1)}, "Wrong suite or seed coverage")
    for row in trials:
        require(row["environment_seed"] == row["initial_index"] == row["policy_seed"],
                f"Unpaired seed or state for {row['task']}")
        require(digest(resources / row["initial_file"]) == row["initial_sha256"], "Changed official initial-state file")
        for name, field in (("scene.xml", "scene_sha256"), ("initial.npz", "exported_initial_sha256"),
                            ("task.bddl", "bddl_sha256")):
            require(digest(resources / row["bundle"] / name) == row[field], f"Changed trial payload {name}")
        for original in row["traces"].values():
            require(digest(resources / original["path"]) == original["sha256"], "Changed previous trace")
    drawer, bowl = TASKS
    demos = read(stage / "demonstrations.json")["trials"]
    require({(row["task"], row["episode"], row["reference_steps"], row["reference_success"])
             for row in demos} == {(drawer, 0, 128, True), (drawer, 1, 128, True),
                                  (bowl, 0, 90, False), (bowl, 1, 77, True)}, "Pilot demo mismatch")
    for demo in demos:
        for field in ("payload", "scene", "reference_trace"):
            require(digest(resources / demo[field]) == demo[field + "_sha256"], f"Changed demo {field}")
    reset = read(stage / "frames-and-layouts.json")["cross_task_reset"]
    require(set(reset) == set(TASKS) and all(row["state_pose_exact"] for row in reset.values()),
            "Cross-task reconstruction evidence incomplete")
    frames = read(stage / "frames-and-layouts.json")
    require({"missing", "stale", "previous_reset", "wrong_world", "wrong_format"}
            <= set(frames["rejected"]), "Required frame failure injections missing")
    axis = read(stage / "pilot-axis-paired.json")
    require(len(axis) == 4 and all(float(probe["states"]) <= 1e-8 and
                                    float(probe["controls"]) <= 1e-8 for probe in axis.values()),
            "Axis-control parity evidence incomplete")
    euler = read(stage / "missing-euler.json")["tasks"]
    require(euler and all(row["stage"] == "import" and row["confirmed_physics_steps"] == 0 for row in euler),
            "Missing SDK did not fail at initialization")
    predicate = read(stage / "predicates-paired.json")
    require(predicate["trials"] == 80 and predicate["comparisons"] == 722, "Predicate coverage mismatch")
    cpu = read(stage / "cpu-regression.json")
    require(len(cpu["results"]) == 80 and cpu["warmup_state_max_abs_delta"] == 0,
            "Incomplete CPU closed-loop regression")
    repeated = read(stage / "moka-fixed-actions.json")
    require(all(row["state_max_abs"] == 0 and row["outcome_identical"] for row in repeated.values()),
            "The reported CPU replay discrepancy was not isolated")
    bundle = stage / "assets/libero-orcalab-seed0-pilots.zip"
    with ZipFile(bundle) as archive:
        manifest = read_from_zip(archive, "manifest.json")
        require(set(archive.namelist()) == {*manifest["files"], "manifest.json"}, "Archive entries differ from manifest")
        for name, expected in manifest["files"].items():
            with archive.open(name) as file:
                require(hashlib.file_digest(file, "sha256").hexdigest() == expected, f"Archive digest differs: {name}")
        for task in TASKS:
            fields = read_from_zip(archive, f"verification/{task}-contact-fields.json")
            require(fields["matching_all_fields"] == fields["expected"] == 155 and
                    not fields["missing"] and not fields["mismatches"], f"{task}: contact field audit incomplete")
            poses = read_from_zip(archive, f"verification/{task}-contact-poses.json")
            require(len(poses["samples"]) == (36 if task == bowl else 6) and not poses["goal_mismatches"],
                    f"{task}: native predicate samples incomplete")
    coverage = read(stage / "platform/native-coverage.json")["summary"]
    require(coverage["tasks"] == 40 and coverage["verified_native_instances"] == 18,
            "Native scene coverage inventory mismatch")
    platform = stage / "platform"
    action = read(platform / "native-guide-wrist-policy/first-action-comparison.json")
    require(len(action["samples"]) == 2, "Expected two reference versus native observation samples")
    streaming = read(platform / "native-held-state-retransmit/held-state/held-state-streams.json")
    require(len(streaming["requests"]) == 5 and not streaming["held_state_checks"]["echoed_requested_indices"],
            "Camera synchronization evidence needs review")
    depth = read(platform / "native-bowl-occlusion/depth-comparison.json")
    occlusion = depth["ref_plate_occluded_by_bowl"]
    require(occlusion["reference_pixels"] > 0 and occlusion["native_median_depth_decrease_m"] > .001,
            "Native occlusion diagnostic has no positive depth signal")
    result = dict(official_trials=len(trials), prior_trace_digests=160, demonstration_starts=len(demos),
                  cpu_trials=len(cpu["results"]), predicate_states=predicate["comparisons"],
                  pilot_contacts_verified=310, package_files=len(manifest["files"]),
                  native_layout_inventory=coverage,
                  native_capture_per_physics_substep="external_interface_unverified",
                  public_asset_redistribution="source_rights_unverified",
                  native_occlusion=occlusion, control_sequences_checked=len(axis),
                  rejected_camera_fault_cases=len(frames["rejected"]))
    if require_camera_witness:
        result["orcalab_held_snapshot_witness"] = audit_camera_witness(platform)
    write(stage / "delivery-audit.json", result)
    return result


def audit_camera_witness(platform):
    root = platform / "native-snapshot-witness-qualified"
    repeat = platform / "native-snapshot-witness-qualified-reset"
    views = {"agentview": "mujococamera256", "robot0_eye_in_hand": "mujococamera512"}
    steps = list(range(6300, 6304))
    runs = []
    for directory in (root, repeat):
        folder = directory / "snapshot-witness"
        witness = read(folder / "snapshot-witness.json")
        require(witness["passed"] and [row["requested_step"] for row in witness["samples"]] == steps,
                f"Incomplete snapshot witness at {folder}")
        rows = witness["samples"]
        require(all(rows[a]["snapshot_without_witness_sha256"] == rows[b]["snapshot_without_witness_sha256"]
                    and rows[a]["witness_slot"] != rows[b]["witness_slot"] for a, b in ((0, 3), (1, 2))),
                f"Stale-frame injections must use equal physical positions and different markers at {folder}")
        require(len(witness["stale_single_camera_rejections"]) == 4, f"Missing in-run fault cases at {folder}")
        for row in witness["samples"]:
            submitted = folder / f"step-{row['requested_step']}"
            checked = np.load(submitted / "submitted-qpos.npy", allow_pickle=False)
            require(hashlib.sha256(checked.astype("<f8").tobytes()).hexdigest() ==
                    row["snapshot_with_witness_sha256"], f"Changed submitted snapshot at {submitted}")
            for role, camera in views.items():
                image = submitted / "color" / f"{camera}_color_0.png"
                require(digest(image) == row["native_png_sha256"][role], f"Changed raw image {image}")
        runs.append(witness)
    first, second = runs
    require(first["capture_run_id"] != second["capture_run_id"] and
            {row["witness_slot"] for row in first["samples"]}.isdisjoint(
                row["witness_slot"] for row in second["samples"]),
            "Restart must use a different capture identity and different witness slots")
    require({(row["reused_step"], row["prior_run_camera"]) for row in second["previous_run_rejections"]} ==
            {(step, role) for step in steps for role in views}, "Missing prior-run camera fault checks")
    stale = sum(len(run["stale_single_camera_rejections"]) for run in runs)
    streams = read(root / "held-state/held-state-streams.json")
    require(len(streams["requests"]) == 5 and all(row["submissions"] == 12 for row in streams["requests"]),
            "Repeated state submissions were not recorded")
    echoed = streams["held_state_checks"]["echoed_requested_indices"]
    require(not echoed, "Native step ID was seen; recheck camera capabilities")
    return dict(layout="open_the_middle_drawer_of_the_cabinet",
                held_snapshots_verified=8, raw_pngs_verified=16,
                stale_single_camera_rejections=stale, prior_run_rejections=8,
                paired_h264_frames=len(streams["paired_decoded_headers"]),
                held_stream_windows=len(streams["held_state_checks"]["windows"]),
                native_echoed_step_ids=echoed)


def read_from_zip(archive, name):
    return json.loads(archive.read(name))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("--require-camera-witness", action="store_true")
    args = parser.parse_args()
    print(audit(args.resources.resolve(), args.require_camera_witness))
