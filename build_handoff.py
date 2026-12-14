"""Assemble the two-task handoff from verified local inputs and seal it as a ZIP."""
import argparse
import base64
import csv
import hashlib
import io
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import h5py
from packaging.utils import parse_wheel_filename

from prepare_demos import TASKS

HERE = Path(__file__).resolve().parent
NAME = "LIBERO_OrcaGym_For_OrcaLab_20261213"
SCENES = HERE / "results/libero-goal-demo_1.zip"
HF_SHA = {
    TASKS[0]: "20252c7cf98cd7437061f7f200ae7b6cb6219fabbd53b4536dfaa8abda6ab737",
    TASKS[1]: "e69528b0cf10dfc59b20698e12ec2affc03f3887309034d3eb74cac3ec929406",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def put(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)


def wheel_copy(src, dest):
    name = parse_wheel_filename(src.name)[0]
    if name not in ("future", "numpy"):
        put(src, dest)
        return []
    dropped, records = [], []
    with ZipFile(src) as old, ZipFile(dest, "w", ZIP_DEFLATED) as new:
        record = next(n for n in old.namelist() if n.endswith(".dist-info/RECORD"))
        for entry in old.infolist():
            n = entry.filename
            if entry.is_dir() or n == record:
                continue
            if n.endswith(".pyc") or (n.startswith("future/backports/test/") and n.endswith(".pem")):
                dropped.append(n)
                continue
            data = old.read(entry)
            new.writestr(entry, data)
            sha = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            records.append((n, "sha256=" + sha, len(data)))
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator="\n").writerows([*records, (record, "", "")])
        new.writestr(old.getinfo(record), out.getvalue())
    return dropped


def stage(inputs, stage):
    stage.mkdir(parents=True, exist_ok=False)
    pilot = stage / "pilot"
    with ZipFile(SCENES) as archive:
        archive.extractall(pilot)
    for src in HERE.glob("*.py"):
        if (pilot / src.name).exists() or src.name == "export_catalog.py":
            put(src, pilot / src.name)
    (pilot / "README.txt").unlink()
    put(HERE / "ASSET_HANDOFF.md", stage / "00_README_使用说明.md")
    for n in ("run_offline.ps1", "run_offline.sh", "verify_assets.py"):
        put(HERE / n, stage / n)
    for n in ("catalog", "references", "notices", "datasets"):
        shutil.copytree(inputs / n, stage / n)
    put(pilot / "licenses/robosuite.txt", stage / "notices/robosuite.txt")
    for episode in (0, 1):
        src = HERE / "results/core-mujoco" / f"demo_{episode}"
        dest = stage / "references" / f"demo_{episode}"
        put(src / "replay.json", dest / "replay.json")
        if episode == 1:
            for gif in src.glob("*.gif"):
                put(gif, dest / gif.name)
    put(HERE / "results/bundle-demo_1/euler/replay.json", stage / "references/euler-init.json")
    for platform in ("win", "linux"):
        put(inputs / (platform + "-final-replay.json"), stage / "references" / (platform + "-offline-replay.json"))
    tree = json.loads((inputs / "libero-tree.json").read_text(encoding="utf-8"))
    # Include native scene constructors plus the source families actually used by both tasks.
    families = {p.relative_to(pilot / "assets/libero").parts[:2] for p in (pilot / "assets/libero").rglob("*") if p.is_file()}
    for name, expected in tree.items():
        if name.startswith("libero/libero/assets/"):
            parts = Path(name).parts[3:]
            if len(parts) > 1 and parts[0] not in ("scenes", "textures"):
                adjacent_template = len(parts) == 2 and (parts[0], Path(parts[1]).stem) in families
                if parts[:2] not in families and not adjacent_template:
                    continue
        data = (inputs / "LIBERO" / name).read_bytes()
        if hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest() != expected:
            raise ValueError(f"Upstream LIBERO blob differs: {name}")
        put(inputs / "LIBERO" / name, stage / "source/LIBERO" / name)
    for task, sha in HF_SHA.items():
        raw = stage / "datasets" / (task + "_demo.hdf5")
        if digest(raw) != sha:
            raise ValueError(f"Dataset hash differs: {task}")
        with h5py.File(raw) as f:
            for demo in f["data"].values():
                for node in ET.fromstring(demo.attrs["model_file"]).iter():
                    if "file" not in node.attrib:
                        continue
                    prefix, suffix = node.get("file").split("/assets/", 1)
                    family = "robosuite" if prefix.endswith("/robosuite/models") else "libero"
                    path = (pilot / "assets" / family / suffix).resolve()
                    if not path.is_relative_to(pilot.resolve()) or not path.is_file():
                        raise ValueError(f"Missing demonstration asset: {task} {suffix}")
    runtime = stage / "runtime"
    dist = runtime / "wheels"
    dist.mkdir(parents=True)
    sources = {}
    for platform, directory in (("win311", "wheels"), ("linux311", "linux-wheels")):
        locked = []
        record = "wheel-sources.json" if platform == "win311" else "linux-wheel-sources.json"
        metadata = json.loads((inputs / record).read_text(encoding="utf-8"))
        for wheel in sorted((inputs / directory).glob("*.whl")):
            dest = dist / wheel.name
            if not dest.is_file():
                item = metadata[wheel.name].copy()
                if digest(wheel) != item["wheel_sha256"]:
                    raise ValueError(f"Wheel changed: {wheel.name}")
                item["removed_upstream_test_files"] = wheel_copy(wheel, dest)
                item["included_sha256"] = digest(dest)
                sources[wheel.name] = item
            name, version, _, _ = parse_wheel_filename(wheel.name)
            locked.append(f"{name}=={version} --hash=sha256:{sources[wheel.name]['included_sha256']}")
        if not locked:
            raise ValueError(f"Missing wheels for {platform}")
        (runtime / (platform + ".lock")).write_text("\n".join(sorted(locked)) + "\n", encoding="ascii")
    (stage / "notices/wheel-sources.json").write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    for archive in inputs.glob("cpython*.tar.gz"):
        put(archive, runtime / archive.name)
    files = {}
    for p in sorted(stage.rglob("*")):
        if p.is_file():
            if any(s in {".git", "__pycache__", ".run", ".run-linux", ".env"} for s in p.parts) or p.suffix in {".pyc", ".key", ".pem"}:
                raise ValueError(f"Unexpected staged file: {p.name}")
            files[p.relative_to(stage).as_posix()] = dict(bytes=p.stat().st_size, sha256=digest(p))
    py = next(runtime.glob("*windows*.tar.gz"))
    manifest = dict(python_archive=py.relative_to(stage).as_posix(), python_sha256=digest(py), files=files)
    (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def pack(stage, output):
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        temp = Path(tmp) / "package.zip"
        with ZipFile(temp, "w", ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
            for p in sorted(stage.rglob("*")):
                if p.is_file():
                    method = ZIP_STORED if p.suffix in (".gz", ".whl", ".zip", ".jpg", ".gif", ".png") else ZIP_DEFLATED
                    archive.write(p, NAME + "/" + p.relative_to(stage).as_posix(), compress_type=method)
        temp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.inputs) as tmp:
        directory = Path(tmp) / NAME
        stage(args.inputs, directory)
        pack(directory, args.output)
    print(f"{digest(args.output)}  {args.output.name}")
