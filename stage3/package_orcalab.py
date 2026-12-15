"""Package the two validated layouts and reproducible local USD import sources."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from stage2.replay import TASKS
from stage3.inputs import digest, read


def build(stage, target):
    platform = stage / "platform"
    asset_audit = platform / "guide-assets-prefab-audit.json"
    if len(read(asset_audit)) != 9:
        raise ValueError("The validated nine-asset catalog is not present")
    files = {f"usd/{path.name}": path for path in (platform / "usd-collision-guide").iterdir()
             if path.suffix in (".png", ".usda")}
    if len([path for path in files.values() if path.suffix == ".usda"]) != 9:
        raise ValueError("Missing USD import inputs")
    for task in TASKS:
        name = task + "-seed0-guide-native-layout"
        file = platform / (name + ".json")
        verification = platform / (name + ".fresh-process.json")
        data = read(verification)
        if Path(data["layout"]) != file or len(data["actors"]) != 9:
            raise ValueError(f"Layout has no corresponding fresh-process validation: {file}")
        files[f"layouts/{task}.json"] = file
        files[f"preview/{task}.png"] = platform / (name + ".fresh-process.png")
        files[f"verification/{task}.json"] = verification
        files[f"calibration/{task}.json"] = platform / (task + "-seed0-guide-actors.json")
        contact = platform / f"contact-fields-runtime-{task}"
        parity = read(contact / "field-parity.json")
        if parity["expected"] != 155 or parity["matching_all_fields"] != 155 or parity["missing"] or parity["mismatches"]:
            raise ValueError(f"Native contact field verification is incomplete for {task}")
        files[f"layouts/{task}-contact.json"] = platform / (name + "-contact.json")
        files[f"verification/{task}-contact-fields.json"] = contact / "field-parity.json"
        files[f"verification/{task}-contact-poses.json"] = contact / "contact-paired.json"

    files["verification/native-coverage.json"] = platform / "native-coverage.json"
    files["verification/native-assets.json"] = asset_audit
    files["verification/source-field-audit.json"] = platform / "guide-assets-source-field-audit.json"
    files["verification/static-policy-input.json"] = platform / "native-guide-wrist-policy/first-action-comparison.json"
    files["verification/bowl-contact.json"] = platform / "native-bowl-guide-contact/contact-paired.json"
    files["verification/drawer-contact.json"] = platform / "native-drawer-guide-contact/contact-paired.json"
    files["verification/depth-calibration.json"] = platform / "native-depth-calibration-verified/calibration.json"
    files["verification/depth-comparison.json"] = platform / "native-bowl-occlusion/depth-comparison.json"

    manifest = dict(
        orcalab_version="26.10.2", seed=0, namespace_prefix="libero_stage3_guide",
        import_options=dict(filter_guide_purpose=True), source_libero_revision=read(stage / "trials.json")["libero_revision"],
        camera_status="poses_supplied_separately_native_layout_requires_camera_registration",
        redistribution_status="local_review_only_pending_source_rights",
        preferred_layout_suffix="-contact.json",
        files={name: digest(file) for name, file in sorted(files.items())},
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=3) as archive:
        for name, source in sorted(files.items()):
            archive.write(source, name)
        with ZipFile(stage / "assets/catalog/panda.zip") as source:
            for name in ("licenses/LIBERO.txt", "licenses/robosuite.txt"):
                license_text = source.read(name)
                archive.writestr(name, license_text)
                manifest["files"][name] = hashlib.sha256(license_text).hexdigest()
        archive.writestr("manifest.json", json.dumps(manifest, indent=2) + "\n")
    with ZipFile(temporary) as archive:
        for name, expected in manifest["files"].items():
            with archive.open(name) as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
                    raise ValueError(f"Invalid archived file: {name}")
    temporary.replace(target)
    return len(manifest["files"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(build(args.stage.resolve(), args.target.resolve()))
