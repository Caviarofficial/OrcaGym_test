"""Build and reopen pilot layouts against an isolated OrcaLab editor workspace."""

import argparse
import asyncio
from contextlib import nullcontext
import json
import math
from pathlib import Path
import shutil
import subprocess


async def build(cli, workspace, source, client=None, reopen_only=False):
    async def call(name, **kwargs):
        if client:
            reply = await client.call_tool(name, kwargs)
            if reply.is_error:
                raise RuntimeError(f"{name}: {reply.content}")
            result = json.loads(reply.content[0].text)
        else:
            command = [str(cli), "-w", str(workspace), name, "--json", json.dumps(kwargs)]
            process = subprocess.run(command, capture_output=True, check=True, text=True, timeout=45)
            payload = json.loads(process.stdout)
            if payload.get("isError"):
                raise RuntimeError(f"{name}: {payload}")
            result = json.loads(payload["content"][0]["text"])
        if isinstance(result, dict) and result.get("success") is False:
            raise RuntimeError(f"{name}: {result}")
        return result

    async def joint_properties(actor, joint):
        groups = await call("get_actor_properties", asset_path=f"/{actor}/{joint['entity']}")
        if isinstance(groups, dict):
            raise ValueError(f"Joint property query failed: {actor}/{joint['entity']}: {groups}")
        values = {prop["name"]: prop["value"] for group in groups for prop in group["properties"]}
        if values.get("name") != "joint_" + joint["name"]:
            raise ValueError(f"Unexpected joint binding: {values.get('name')}")
        return values

    layout = source.with_name(source.stem.removesuffix("-actors") + "-native-layout.json")
    report = layout.with_suffix(".fresh-process.json" if reopen_only else ".evidence.json")
    original = workspace / "blank-original.json"
    specification = json.loads(source.read_text())
    actors = specification["actors"]
    current = await call("get_all_actors")
    if set(current) != {"/"}:
        raise ValueError("The isolated OrcaLab editor needs a blank layout")
    try:
        if not reopen_only:
            for actor in actors:
                name = actor["name"]
                await call("add_actor", actor_name=name, actor_path=actor["asset"])
                await call("set_actor_transform", actor_path=f"/{name}", position=actor["position"],
                     rotation=actor["rotation"], scale=1.0)
                for joint in actor.get("joints", ()):
                    values = await joint_properties(name, joint)
                    for field in ("initQpos", "damping", "armature", "frictionloss"):
                        expected = joint[field]
                        if field not in values or math.isclose(values[field], expected, abs_tol=1e-7):
                            continue
                        await call("set_actor_properties", asset_path=f"/{name}/{joint['entity']}",
                             property_name=field, property_value=expected)
            await call("save_layout", layout_path=str(layout))
            await call("load_layout", layout_path=str(original))
            if set(await call("get_all_actors")) != {"/"}:
                raise ValueError("The blank scene did not reopen")
        await call("load_layout", layout_path=str(layout))
        reopened = await call("get_all_actors")
        after = []
        for actor in actors:
            name = actor["name"]
            path = f"/{name}"
            actual = reopened[path]
            if not all(math.isclose(a, b, abs_tol=1e-5) for a, b in
                       zip(actual["transform.position"], actor["position"], strict=True)):
                raise ValueError(f"Saved transform mismatch: {name}")
            hierarchy = await call("get_entity_hierarchy", asset_path=path)
            if not hierarchy.get("children"):
                raise ValueError(f"Actor missing a native entity subtree: {name}")
            joints = []
            for joint in actor.get("joints", ()):
                values = await joint_properties(name, joint)
                fields = {field: values.get(field) for field in
                          ("initQpos", "damping", "armature", "frictionloss")}
                match = {field: value is not None and math.isclose(value, joint[field], abs_tol=1e-5)
                         for field, value in fields.items()}
                joints.append(dict(expected=joint, actual=fields, matched=match))
            after.append(dict(actor=actual, hierarchy=hierarchy, joints=joints))
        image = await call("get_viewport_camera_info", index=0)
        screenshot = layout.with_suffix(".fresh-process.png" if reopen_only else ".png")
        shutil.copyfile(image["color_path"], screenshot)
        report.write_text(json.dumps(dict(layout=str(layout), actors=after, viewport=str(screenshot),
                                          benchmark_camera_targets=specification["cameras"]),
                                     ensure_ascii=False, indent=2) + "\n")
        print(layout, len(after), flush=True)
    finally:
        await call("load_layout", layout_path=str(original))


async def main(args):
    connection = nullcontext()
    if args.endpoint:
        from fastmcp import Client

        connection = Client(args.endpoint, timeout=45)
    async with connection as client:
        for source in args.inputs:
            await build(args.cli.resolve(), args.workspace.resolve(), source.resolve(), client, args.reopen_only)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cli", type=Path)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--endpoint")
    parser.add_argument("--reopen-only", action="store_true")
    asyncio.run(main(parser.parse_args()))
