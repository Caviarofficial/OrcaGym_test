"""Summarize stage-three section 5–7 evidence from the external probe workspace."""

import argparse
from pathlib import Path

from stage3.inputs import read, write


def audit(root):
    coverage = read(root / "coverage.json")["summary"]
    assert coverage["tasks"] == 40 and coverage["trials"] == coverage["cpu_restores"] == 80
    trials = read(root / "euler-import.json")["tasks"]
    assert len(trials) == 2
    timing = []
    for path in sorted((root / "native-restore").glob("*/control-rpc.json")):
        record = read(path)
        samples = record["cpu"]
        assert [row["initial_index"] for row in samples] == [0, 1, 0]
        assert samples[0]["initial_state"] == samples[2]["initial_state"]
        for row in samples:
            assert row["paused_reads_match"] and row["control"]["confirmed_physics_steps"] == 25
            assert abs(row["one_step_seconds"] - .002) < 1e-8
            assert abs(row["control_seconds"] - .05) < 1e-8
        timing.append(dict(task=path.parent.name, cpu_cases=len(samples),
                           simulator=samples[0]["control"]["core"],
                           service_timestep=record["runtime_requested_options"]["timestep"]))
    assert len(timing) == 2

    controls = []
    native = root / "mjc-controls/native-demos-verified"
    for path in sorted(native.glob("*/control-rpc.json")):
        record = read(path)
        osc = record["native_osc"]
        arms = [i for i, name in enumerate(osc["actuators"]) if "_torq_" in name]
        assert len(osc["actuators"]) == 9 and len(arms) == 7 and len(osc["samples"]) == 15
        assert all(len(row["steps"]) == 25 for row in osc["samples"])
        assert all(abs(sample["commanded"][i] - sample["actuator_force"][i]) <= .002
                   for row in osc["samples"] for sample in row["steps"] for i in arms)
        assert len(record["native_demos"]) == 2
        controls.append(dict(task=path.parent.name, timestep=record["runtime_requested_options"]["timestep"],
                             verified_arm_writes=375,
                             arm_motion_cases=sum(row["panda_arm_motion_observed"] for row in osc["samples"]),
                             demos=[{key: demo[key] for key in ("episode", "steps", "success", "reference_success",
                                                                  "first_predicate_difference")}
                                    for demo in record["native_demos"]]))
    assert len(controls) == 2
    corrected = root / "finger-corrected"
    geometry = sorted((corrected / "gripper-geometry").glob("*/finger-geometry.json"))
    replay = sorted((corrected / "online").glob("*/control-rpc.json"))
    assert len(geometry) == len(replay) == 2
    corrected_trials = []
    for pad_report, replay_report in zip(geometry, replay, strict=True):
        assert pad_report.parent.name == replay_report.parent.name
        pad_cases = read(pad_report)
        demos = read(replay_report)["native_demos"]
        assert len(pad_cases) == 10 and len(demos) == 2
        assert max(row["error_m"] for row in pad_cases) < 1e-6
        corrected_trials.append(dict(task=replay_report.parent.name,
                                     max_pad_error_m=max(row["error_m"] for row in pad_cases),
                                     outcomes=[{key: row[key] for key in ("episode", "steps", "success",
                                                                          "reference_success",
                                                                          "first_predicate_difference")}
                                               for row in demos]))
    display = root / "headless/xvfb"
    photos = {}
    world_ids = set()
    for session in ("held-runtime", "bowl-first", "bowl-restart"):
        capture_path = display / session / "serial-frames/serial-frames.json"
        capture = read(capture_path)
        assert len(capture["samples"]) == 8 and capture["world_session"] not in world_ids
        assert all(row["runtime_pose_held"] and len(row["frames"]) == 2 for row in capture["samples"])
        assert all((capture_path.parent / frame["file"]).is_file()
                   for row in capture["samples"] for frame in row["frames"].values())
        world_ids.add(capture["world_session"])
        photos[session] = dict(pairs=len(capture["samples"]), raw_images=16,
                               physical_step_verified=capture["physical_step_verified"])
    fault_counts = {}
    for key in ("held-runtime-faults", "bowl-restart-faults"):
        faults = read(display / (key + ".json"))
        assert len(faults["cases"]) == 56 and all(case["rejected"] for case in faults["cases"])
        fault_counts[key] = len(faults["cases"])
    stepped = {}
    layout_variants = []
    for task, sample_count in (("open_the_middle_drawer_of_the_cabinet", 6),
                               ("put_the_bowl_on_the_plate", 36)):
        folder = display / "stepped" / task / "serial-frames"
        trial = read(folder / "serial-frames.json")
        assert trial["step_before_capture"] and trial["configured_timestep_seconds"] == .002
        assert len(trial["samples"]) == 8
        for sample in trial["samples"]:
            assert sample["requested_steps"] == 1 and sample["step_acknowledgement_bytes"] == 0
            assert sample["runtime_pose_held"] and len(sample["frames"]) == 2
            assert all((folder / f["file"]).is_file() for f in sample["frames"].values())
        stepped[task] = dict(pairs=8, renderer_step_confirmation=trial["physical_step_verified"])
        experiment = root / "layout-inertia" / task
        contact = read(experiment / "contact/contact-paired.json")
        traces = read(experiment / "online" / task / "control-rpc.json")["native_demos"]
        assert len(contact["samples"]) == sample_count and len(traces) == 2
        layout_variants.append(dict(task=task, contact_cases=sample_count,
                                    contact_mismatches=contact["goal_mismatches"],
                                    demos=[{key: row[key] for key in ("episode", "steps", "success",
                                                                     "reference_success", "first_difference")}
                                           for row in traces]))
    return dict(
        section5=dict(cpu_restores=coverage["cpu_restores"],
                      cpu_closed_loop_records=coverage["cpu_closed_loop"],
                      pilot_timing=timing, native_configuration_and_control=controls,
                      euler_import=[dict(task=row["task"], stage=row["stage"],
                                         confirmed_steps=row["confirmed_physics_steps"]) for row in trials]),
        section6=dict(coverage=coverage, online_osc=controls, corrected_gripper=corrected_trials,
                      calibrated_layout_checks=layout_variants,
                      online_demo_outcomes_match=all(d["success"] == d["reference_success"]
                                                     for row in controls for d in row["demos"])),
        section7=dict(native_unmarked_sessions=photos, after_single_step=stepped, faults_rejected=fault_counts,
                      fallback_evidence="unmarked_serial_probe_and_fault_injections",
                      formal_camera_configuration="existing_qualified_path",
                      physical_step_verified=all(item["physical_step_verified"] for item in photos.values()),
                      virtual_display="Xvfb"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    report = audit(args.root)
    write(args.root / "chapter3-audit.json", report)
    print(report)
