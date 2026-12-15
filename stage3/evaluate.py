"""Run the pinned LIBERO protocol by suite, task and seed."""

import argparse
import json
from pathlib import Path
import subprocess

from stage3.inputs import digest, read, write


def run(resources, side, output, suite=None, task=None, seed=None):
    manifest_path = resources / "stage3/trials.json"
    manifest = read(manifest_path)
    provenance = manifest["policy"]
    source = resources / "stage2"
    interpreter = resources / ".venv/bin/python" if side == "reference" else source / "candidate/bin/python"
    policy = source / "policy-release/bin/python"
    backbone = (source / "hf-cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct"
                / "snapshots" / provenance["backbone_revision"])
    cases = [row for row in manifest["trials"]
             if (suite is None or row["suite"] == suite) and
             (task is None or row["task"] == task) and
             (seed is None or row["environment_seed"] == seed)]
    if not cases:
        raise ValueError("No official trials match the selection")
    for base, files in ((source / "smolvla", provenance["verified_policy_files"]),
                        (backbone, provenance["backbone_files_sha256"])):
        for name, sha in files.items():
            if digest(base / name) != sha:
                raise ValueError(f"Wrong frozen input: {base / name}")
    output.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    implementation = {name: digest(repo / name) for name in (
        "stage2/evaluate.py", "stage2/policy_worker.py", "stage2/candidate.py",
        "stage2/physics.py", "stage3/goals.py", "stage3/frames.py",
    )}
    identity = dict(side=side, expected_trials=len(cases), trial_manifest=digest(manifest_path),
                    implementation=implementation,
                    selection=[(row["task"], row["environment_seed"]) for row in cases])
    # JSON uses lists for selections. Normalize before checking a previous launch.
    identity = json.loads(json.dumps(identity))
    identity_path = output / "selection.json"
    if identity_path.exists() and read(identity_path) != identity:
        raise ValueError("Output directory belongs to a different trial selection")
    write(identity_path, identity)
    for number in sorted({row["environment_seed"] for row in cases}):
        rows = [row for row in cases if row["environment_seed"] == number]
        bundle = (resources / rows[0]["bundle"]).parent
        task_args = []
        for row in rows:
            folder = resources / row["bundle"]
            for name, field in (("task.bddl", "bddl_sha256"), ("scene.xml", "scene_sha256"),
                                ("initial.npz", "exported_initial_sha256")):
                if digest(folder / name) != row[field]:
                    raise ValueError(f"Wrong frozen input: {folder / name}")
            task_args += ["--task", row["task"]]
        target = output / f"seed{number}"
        command = [str(interpreter), "-m", "stage2.evaluate", side, str(bundle), "--output", str(target),
                   "--policy-python", str(policy), "--checkpoint", str(source / "smolvla"),
                   "--backbone", str(backbone), "--trials", "1", "--policy-seed", str(number),
                   "--initial-offset", str(number), "--max-steps", str(manifest["horizon"]), "--resume",
                   *task_args]
        with (output / f"seed{number}.log").open("a") as log:
            process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        if process.returncode:
            status_path = output / f"seed{number}-status.json"
            status = dict(seed=number, expected_trials=len(rows), returncode=process.returncode,
                          log=f"seed{number}.log", completed_trials=0)
            report = target / "report.json"
            if report.exists():
                status["completed_trials"] = len(read(report)["results"])
            write(status_path, status)
            raise RuntimeError(f"Seed {number} failed ({process.returncode}); {output / f'seed{number}.log'}")
    counts = {}
    for row in cases:
        counts.setdefault(row["suite"], dict(trials=0, successes=0))
    for number in sorted({row["environment_seed"] for row in cases}):
        by_task = {row["task"]: row["suite"] for row in cases if row["environment_seed"] == number}
        results = read(output / f"seed{number}/report.json")["results"]
        if len(results) != len(by_task):
            raise ValueError(f"Incomplete seed {number}")
        for row in results:
            counts[by_task[row["task"]]]["trials"] += 1
            counts[by_task[row["task"]]]["successes"] += row["success"]
    write(output / "summary.json", counts)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("side", choices=("reference", "candidate"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--suite")
    parser.add_argument("--task")
    parser.add_argument("--seed", type=int, choices=(0, 1))
    args = parser.parse_args()
    print(run(args.resources.resolve(), args.side, args.output.resolve(), args.suite, args.task, args.seed))
