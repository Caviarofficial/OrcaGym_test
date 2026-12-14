"""Export the pilot's nine MJCF models, render previews and check each package."""
import argparse
import csv
import hashlib
import json
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import mujoco
import numpy as np
from PIL import Image, ImageDraw


MODELS = {
    "robot0_base": ("panda", "Panda arm and gripper"),
    "wooden_cabinet_1_main": ("cabinet", "Three-drawer cabinet"),
    "akita_black_bowl_1_main": ("black_bowl", "Black bowl"),
    "plate_1_main": ("plate", "Plate"),
    "table": ("table", "Table"),
    "flat_stove_1_main": ("stove", "Stove with switch"),
    "cream_cheese_1_main": ("cream_cheese", "Cream cheese"),
    "wine_bottle_1_main": ("wine_bottle", "Wine bottle"),
    "wine_rack_1_main": ("wine_rack", "Wine rack"),
}
ASSET_REFS = ("mesh", "material", "texture", "hfield", "skin")


def isolate(xml, body_name):
    root = ET.fromstring(xml)
    world = root.find("worldbody")
    body = world.find(f"body[@name='{body_name}']")
    if body is None:
        raise ValueError(f"Missing body {body_name}")
    world[:] = [body]
    original_pos = body.get("pos", "0 0 0")
    body.set("pos", "0 0 0")
    root.set("model", MODELS[body_name][0])
    names = {n.get("name") for n in body.iter() if n.get("name")}
    for section in ("actuator", "sensor"):
        parent = root.find(section)
        if parent is not None:
            parent[:] = [n for n in parent if n.get("joint", n.get("site")) in names]
    assets = root.find("asset")
    lookup = {(n.tag, n.get("name")): n for n in assets}
    required = set()
    queue = list(body.iter())
    while queue:
        node = queue.pop()
        for kind in ASSET_REFS:
            ref = (kind, node.get(kind))
            if ref[1] and ref not in required:
                required.add(ref)
                queue.append(lookup[ref])
    assets[:] = [n for n in assets if (n.tag, n.get("name")) in required]
    return ET.tostring(root, encoding="utf-8"), original_pos


def export(scenes, output):
    output.mkdir(parents=True, exist_ok=True)
    items, rows = [], []
    sheet = Image.new("RGB", (720, 612), "#e5e5e5")
    draw = ImageDraw.Draw(sheet)
    with ZipFile(scenes) as src:
        manifest = json.loads(src.read("manifest.json"))
        source_xml = src.read(manifest["tasks"][0] + ".xml")
        other_scene = ET.fromstring(src.read(manifest["tasks"][1] + ".xml"))
        for idx, (body_name, (slug, label)) in enumerate(MODELS.items()):
            if other_scene.find(f"./worldbody/body[@name='{body_name}']") is None:
                raise ValueError(f"Missing shared model {body_name}")
            xml, position = isolate(source_xml, body_name)
            resources = sorted({n.attrib["file"] for n in ET.fromstring(xml).iter() if "file" in n.attrib})
            target = output / (slug + ".zip")
            with ZipFile(target, "w", ZIP_DEFLATED) as z:
                z.writestr(slug + ".xml", xml)
                for name in resources:
                    data = src.read(name)
                    z.writestr(name, data)
                    rows.append((slug, name, len(data), hashlib.sha256(data).hexdigest()))
                for name in ("licenses/LIBERO.txt", "licenses/robosuite.txt"):
                    z.writestr(name, src.read(name))
            with tempfile.TemporaryDirectory() as tmp, ZipFile(target) as z:
                z.extractall(tmp)
                model = mujoco.MjModel.from_xml_path(str(Path(tmp) / (slug + ".xml")))
                data = mujoco.MjData(model)
                if slug == "panda":
                    data.qpos[:] = (0, -0.6, 0, -2, 0, 1.6, 0.8, 0.02, 0.02)
                mujoco.mj_forward(model, data)
                # Studio lighting and framing are used only for the catalog image.
                model.vis.headlight.ambient[:] = 0.48
                model.vis.headlight.diffuse[:] = 0.7
                with mujoco.Renderer(model, height=300, width=400) as renderer:
                    camera = mujoco.MjvCamera()
                    mujoco.mjv_defaultFreeCamera(model, camera)
                    camera.azimuth, camera.elevation = -55, -22
                    camera.distance = model.stat.extent * 1.65
                    opt = mujoco.MjvOption()
                    opt.sitegroup[:] = 0
                    if (model.geom_group == 1).any():
                        opt.geomgroup[0] = 0
                    renderer.update_scene(data, camera=camera, scene_option=opt)
                    rgba = Image.fromarray(renderer.render())
                    renderer.enable_segmentation_rendering()
                    mask = Image.fromarray(np.uint8(renderer.render()[:, :, 0] >= 0) * 255)
                    box = mask.getbbox()
                    if box is None:
                        raise ValueError(f"Empty preview: {slug}")
                    frame = Image.new("RGB", (240, 180), "#e5e5e5")
                    canvas = Image.new("RGB", rgba.size, "#e5e5e5")
                    canvas.paste(rgba, mask=mask)
                    subject = canvas.crop(box)
                    subject.thumbnail((212, 154), Image.Resampling.LANCZOS)
                    frame.paste(subject, ((240 - subject.width) // 2, (180 - subject.height) // 2))
                mujoco.mj_step(model, data)
                if not np.isfinite(data.qpos).all() or not np.isclose(data.time, model.opt.timestep):
                    raise ValueError(f"Single-step validation failed: {slug}")
            frame.save(output / (slug + ".png"))
            x, y = (idx % 3) * 240, (idx // 3) * 204
            sheet.paste(frame, (x, y))
            draw.text((x + 8, y + 185), label, fill="#222222")
            items.append(dict(id=slug, name=label, source_body=body_name, source_root_position=position,
                              root_position="0 0 0", package=target.name, preview=slug + ".png",
                              resources=len(resources), nq=model.nq, nv=model.nv, nu=model.nu,
                              mujoco_step_seconds=data.time))
    sheet.save(output / "preview.jpg", quality=92)
    with (output / "files.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("model", "resource", "bytes", "sha256"))
        writer.writerows(rows)
    (output / "catalog.json").write_text(json.dumps(dict(source_tasks=manifest["tasks"],
        source_episode=manifest["episode"], model_origin="first task MJCF", models=items), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenes", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.scenes, args.output)
