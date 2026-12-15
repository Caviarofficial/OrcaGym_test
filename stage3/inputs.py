"""Freeze paired trial identity and prepare portable OrcaLab import inputs."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import xml.etree.ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from stage2.replay import TASKS

REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def freeze(resources):
    source = resources / "stage2"
    checkout = resources / "libero-source"
    revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError(f"Unexpected LIBERO revision {revision}")
    upstream = checkout / "libero/libero"
    official_order = runpy.run_path(str(upstream / "benchmark/libero_suite_task_map.py"))["libero_task_map"]
    output = resources / "stage3"
    provenance = read(source / "policy-provenance.json")
    backbone = next((source / "hf-cache/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots").glob(
        provenance["backbone_revision"]))
    for root, files in ((source / "smolvla", provenance["verified_policy_files"]),
                        (backbone, provenance["backbone_sha256"])):
        for name, expected in files.items():
            if digest(root / name) != expected:
                raise ValueError(f"Unexpected policy input: {root / name}")
    provenance["backbone_files_sha256"] = {
        path.name: digest(path) for path in sorted(backbone.iterdir()) if path.is_file()
    }
    rows = []
    layouts = {}
    blobs = {}
    for seed, bundle in enumerate(("all", "standard-seed1")):
        reports = {}
        for side in ("reference", "candidate"):
            path = source / f"standard-seed{seed}-{side}/report.json"
            report = read(path)
            if report["checkpoint_sha256"] != provenance["verified_policy_files"]["model.safetensors"]:
                raise ValueError(f"Checkpoint mismatch: {path}")
            reports[side] = (path.parent, {row["task"]: row for row in report["results"]})
        if set(reports["reference"][1]) != set(reports["candidate"][1]) or len(report["tasks"]) != 40:
            raise ValueError(f"Incomplete seed {seed}")
        suite_orders = defaultdict(int)
        for task in report["tasks"]:
            folder = source / bundle / task
            meta = read(folder / "task.json")
            suite = meta["suite"]
            index = suite_orders[suite]
            suite_orders[suite] += 1
            if official_order[suite][index] != task:
                raise ValueError(f"Unexpected task order: {suite} {task}")
            original = upstream / "init_files" / suite / (task + ".pruned_init")
            if not original.exists():
                matches = list((upstream / "init_files" / suite).glob(task + ".pruned_init*"))
                if len(matches) != 1:
                    raise ValueError(f"Unknown official initial state file for {task}")
                original = matches[0]
            bddl_path = folder / "task.bddl"
            bddl_sha = digest(bddl_path)
            original_sha = digest(original)
            if (bddl_sha != digest(upstream / "bddl_files" / suite / (task + ".bddl"))
                    or bddl_sha != meta["bddl_sha256"] or original_sha != meta["initial_state_sha256"]):
                raise ValueError(f"Official BDDL or initial-state provenance mismatch for {task}")
            archives = {}
            for side, (directory, trials) in reports.items():
                trial = trials[task]
                if trial["initial_index"] != seed or trial["policy_seed"] != seed or meta["seed"] != seed:
                    raise ValueError(f"Unexpected seeds for {task}")
                trace = directory / trial["trace"]
                archives[side] = dict(path=str(trace.relative_to(resources)), sha256=digest(trace),
                                      success=trial["success"], steps=trial["steps"])
            with np.load(folder / "initial.npz") as arrays:
                fixtures = np.column_stack((arrays["body_pos"][0], arrays["body_quat"][0]))
                with np.load(resources / archives["reference"]["path"]) as trace:
                    np.testing.assert_array_equal(arrays["official"][seed], trace["states"][0])
                with np.load(resources / archives["candidate"]["path"]) as trace:
                    np.testing.assert_array_equal(arrays["official"][seed], trace["states"][0])
            scene = folder / "scene.xml"
            rows.append(dict(suite=suite, task=task, task_order=index, task_order_index=0,
                             language=meta["language"], environment_seed=seed, policy_seed=seed,
                             initial_index=seed, initial_file=str(original.relative_to(resources)),
                             initial_sha256=original_sha, bddl_sha256=bddl_sha,
                             bundle=str(folder.relative_to(resources)), scene_sha256=digest(scene),
                             exported_initial_sha256=digest(folder / "initial.npz"),
                             fixtures_sha256=hashlib.sha256(fixtures.tobytes()).hexdigest(),
                             traces=archives))
            if seed == 0:
                layouts[task] = describe_layout(resources, scene, meta, blobs)
            layouts[task].setdefault("fixtures", {})[str(seed)] = dict(
                zip(meta["body_names"], fixtures.tolist(), strict=True))
        if suite_orders != dict.fromkeys(SUITES, 10):
            raise ValueError(f"Unexpected suite counts: {suite_orders}")
    write(output / "trials.json", dict(libero_revision=REVISION, policy=provenance,
                                      control_hz=20, substeps=25, timestep=.002,
                                      warmup=5, horizon=600, camera_size=256, trials=rows))
    write(output / "assets/layouts.json", dict(tasks=layouts, resources=blobs))
    catalog = resources / "generated/catalog"
    models = []
    for package in sorted(catalog.glob("*.zip")):
        target = output / "assets/catalog" / package.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(package, target)
        with ZipFile(target) as archive:
            model = ET.fromstring(archive.read(package.stem + ".xml"))
            details = {tag: [node.attrib for node in model.iter(tag)]
                       for tag in ("compiler", "joint", "geom", "mesh", "material", "texture", "body")}
        models.append(dict(model=package.stem, sha256=digest(target), model_description=details,
                           source=str(package.relative_to(resources)), platform_id=None,
                           platform_status="pending_import", redistribution="pending_source_review"))
    if len(models) != 9:
        raise ValueError("Expected nine standalone models")
    write(output / "assets/catalog.json", models)
    licenses = {}
    with ZipFile(catalog / "panda.zip") as archive:
        for name in ("licenses/LIBERO.txt", "licenses/robosuite.txt"):
            licenses[name] = archive.read(name)
    package_hashes = {}
    for name in ("catalog.json", "files.csv", "preview.jpg"):
        shutil.copyfile(catalog / name, output / "assets/catalog" / name)
    for task in TASKS:
        folder = resources / next(row["bundle"] for row in rows if row["task"] == task)
        with ZipFile(output / "assets" / (task + ".zip"), "w", ZIP_DEFLATED) as archive:
            root = ET.parse(folder / "scene.xml")
            for node in root.iter():
                if "file" in node.attrib:
                    path = (folder / node.get("file")).resolve(strict=True)
                    key = "assets/" + digest(path) + path.suffix
                    if key not in archive.namelist():
                        archive.write(path, key)
                    node.set("file", key)
            archive.writestr("scene.xml", ET.tostring(root.getroot(), encoding="utf-8"))
            archive.write(folder / "task.bddl", "task.bddl")
            archive.write(folder / "task.json", "task.json")
            archive.writestr("layout.json", json.dumps(layouts[task], indent=2))
            for name, notice in licenses.items():
                archive.writestr(name, notice)
        package_hashes[task] = digest(output / "assets" / (task + ".zip"))
    write(output / "assets/import-status.json", dict(
        pilot_layouts=package_hashes, model_count=len(models), scenes=len(layouts),
        known_local_resource_files=len(blobs), missing_local_resources=[],
        platform_mapping="pending", redistribution="pending_source_review",
    ))
    return dict(trials=len(rows), tasks=len(layouts), distinct_resources=len(blobs),
                goals=Counter(goal[0] for layout in layouts.values() for goal in layout["goals"]))


def freeze_demonstrations(resources):
    """Index the four raw HDF5 demonstration starts independently of official resets."""
    import h5py

    root = resources / "stage2"
    replay = root / "replay-reference"
    baseline = {(row["task"], row["episode"]): row for row in read(replay / "report.json")}
    demonstrations = []
    for task in TASKS:
        hdf5 = resources / "datasets" / (task + "_demo.hdf5")
        source = dict(path=str(hdf5.relative_to(resources)), sha256=digest(hdf5))
        directory = root / "goal" / task
        with h5py.File(hdf5, "r") as dataset:
            for episode in (0, 1):
                export = directory / f"demo_{episode}.npz"
                xml = directory / f"demo_{episode}.xml"
                trace = replay / f"{task}-{episode}.npz"
                group = f"/data/demo_{episode}"
                with np.load(export, allow_pickle=False) as example:
                    state = example["state"]
                    np.testing.assert_array_equal(state, dataset[group]["states"][0])
                    np.testing.assert_array_equal(example["actions"], dataset[group]["actions"][:])
                row = baseline[task, episode]
                demonstrations.append(dict(task=task, episode=episode, group=group, state_index=0,
                    source=source, first_state_sha256=hashlib.sha256(state.tobytes()).hexdigest(),
                    payload=str(export.relative_to(resources)), payload_sha256=digest(export),
                    scene=str(xml.relative_to(resources)), scene_sha256=digest(xml),
                    reference_trace=str(trace.relative_to(resources)), reference_trace_sha256=digest(trace),
                    reference_steps=row["steps"], reference_success=row["success"]))
    write(resources / "stage3/demonstrations.json", dict(trials=demonstrations))
    return dict(demonstrations=len(demonstrations))


def describe_layout(resources, scene, meta, blobs):
    root = ET.parse(scene)
    refs = {}
    for node in root.iter():
        if "file" in node.attrib:
            path = (scene.parent / node.get("file")).resolve(strict=True)
            sha = digest(path)
            rel = str(path.relative_to(resources))
            aliases = blobs.setdefault(sha, dict(paths=[], redistribution="pending_source_review"))["paths"]
            if rel not in aliases:
                aliases.append(rel)
            refs[node.get("file")] = sha
    parents = {child: parent for parent in root.iter() for child in parent}
    cameras = [dict(node.attrib, parent=parents[node].get("name")) for node in root.iter("camera")]
    instances = []
    for i, node in enumerate(root.findall("./worldbody/body")):
        name = node.get("name")
        instances.append(dict(instance_id=f"{meta['name']}:{name or i}",
                              source_body=name, platform_asset=None, attributes=node.attrib))
    return dict(scene=str(scene.relative_to(resources)), suite=meta["suite"],
                layout=meta["scenario"], goals=meta["goals"], objects=meta["objects"],
                sites=meta["sites"], cameras=cameras, resources=refs,
                instances=instances,
                joints=meta["joint_names"], actuators=[*meta["arm_actuators"], *meta["finger_actuators"]],
                platform_id=None, platform_status="pending_import")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("--demonstrations", action="store_true")
    args = parser.parse_args()
    freeze_input = freeze_demonstrations if args.demonstrations else freeze
    print(json.dumps(freeze_input(args.resources.resolve()), ensure_ascii=False))
