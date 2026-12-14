"""Export both recorded LIBERO scenes with relative MJCF resource paths."""
import argparse
import io
import json
import tempfile
import xml.etree.ElementTree as ET
from importlib.metadata import distribution, version
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np


def read_manifest(folder):
    return json.loads((folder / "manifest.json").read_text(encoding="utf-8"))


def replay_inputs(folder, task, episode):
    manifest = read_manifest(folder)
    if episode != manifest["episode"] or task not in manifest["tasks"]:
        raise ValueError(f"{task} demo_{episode} is missing from {folder}")
    root = ET.parse(folder / f"{task}.xml")
    # robosuite and OrcaGym each load the XML from a different working directory.
    for node in root.iter():
        if "file" in node.attrib:
            path = (folder / node.get("file")).resolve(strict=True)
            if not path.is_relative_to(folder.resolve()):
                raise ValueError(f"Asset outside the scene bundle: {path}")
            node.set("file", path.as_posix())
    with np.load(folder / f"{task}.npz") as demo:
        return demo["state"], demo["actions"], ET.tostring(root.getroot(), encoding="unicode")


def export(output, episode):
    import robosuite
    from bridge import CHECKOUT, COMMIT, LIBERO, localize_scene
    from prepare_demos import REVISION, TASKS, prepare

    roots = {"robosuite": Path(robosuite.__file__).parent / "models/assets",
             "libero": LIBERO / "assets"}
    assets = {}
    manifest = dict(episode=episode, tasks=list(TASKS), libero_revision=COMMIT,
                    dataset_revision=REVISION, dataset="yifengzhu-hf/LIBERO-datasets",
                    versions={name: version(name) for name in ("orca-gym", "mujoco", "robosuite")})
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        target = Path(tmp) / "scenes.zip"
        with ZipFile(target, "w", ZIP_DEFLATED, compresslevel=6) as archive:
            for task in TASKS:
                with np.load(prepare(task, episode)) as demo:
                    root = ET.fromstring(localize_scene(str(demo["xml"])))
                    buf = io.BytesIO()
                    np.savez_compressed(buf, state=demo["state"], actions=demo["actions"])
                    archive.writestr(f"{task}.npz", buf.getvalue())
                compiler = root.find("compiler")
                if compiler is not None:
                    for key in ("assetdir", "meshdir", "texturedir"):
                        compiler.attrib.pop(key, None)
                for node in root.iter():
                    if "file" not in node.attrib:
                        continue
                    source = Path(node.get("file"))
                    package, base = next((name, path) for name, path in roots.items()
                                         if source.is_relative_to(path))
                    relative = Path("assets", package, source.relative_to(base)).as_posix()
                    assets[relative] = source
                    node.set("file", relative)
                archive.writestr(f"{task}.xml", ET.tostring(root, encoding="utf-8"))
                archive.write(LIBERO / "bddl_files/libero_goal" / f"{task}.bddl", f"{task}.bddl")
            for relative, source in sorted(assets.items()):
                archive.write(source, relative)
            archive.write(CHECKOUT / "LICENSE", "licenses/LIBERO.txt")
            archive.writestr("licenses/robosuite.txt", distribution("robosuite").read_text("LICENSE"))
            for script in ("probe_euler.py", "scene_bundle.py", "run_pilot.py", "bridge.py",
                           "prepare_demos.py", "prepare_runtime.py", "requirements.txt"):
                archive.write(Path(__file__).with_name(script), script)
            archive.writestr("README.txt", (
                "LIBERO-Goal / OrcaGym\n\n"
                "Unpack the ZIP and run these commands in the extracted directory.\n"
                "For a one-step test use an environment with OrcaGym and NumPy. "
                "The Euler test also requires the vendor solver and CUDA.\n"
                "  python probe_euler.py --bundle . --backend mujoco\n"
                "  python probe_euler.py --bundle . --backend euler\n\n"
                "For a full replay, install requirements.txt in a Python 3.11 venv, "
                "run python prepare_runtime.py, and set ORCA_LIBERO_CHECKOUT to a LIBERO "
                "checkout at the commit in manifest.json. Run from that venv:\n"
                f"  python run_pilot.py --bundle . --episode {episode} --backend core-mujoco\n"
                f"  python run_pilot.py --bundle . --episode {episode} --backend euler\n\n"
                "Each MJCF file references the shared assets/ directory. The .npz files "
                "contain the initial state and recorded 7-D actions. The .bddl files "
                "specify the task goals. See manifest.json for upstream revisions.\n"
            ))
            manifest["asset_count"] = len(assets)
            archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
        target.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episode", type=int, default=1)
    args = parser.parse_args()
    export(args.output, args.episode)
