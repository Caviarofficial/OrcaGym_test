"""Restore the source collider fields exposed by the OrcaLab editor."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import re

from fastmcp import Client


AXES = ("x", "y", "z")


def make_fields(geom):
    fields = {}
    for name, length in (("friction", 3), ("solref", 2), ("solimp", 3)):
        for axis, value in zip(AXES[:length], geom[name][:length], strict=True):
            fields[f"{name}.{axis}"] = value
    for name in ("condim", "margin", "priority"):
        fields[name] = geom[name]
    return fields


def descendants(node):
    yield node
    for child in node["children"]:
        yield from descendants(child)


def map_entities(hierarchy, source):
    found = {}
    for node in descendants(hierarchy):
        name = node["name"]
        aliases = [key for key in source if name.endswith("collision_" + re.sub("[^0-9A-Za-z_]", "_", key))]
        if len(aliases) > 1:
            raise ValueError(f"Ambiguous native collider {name}: {aliases}")
        if aliases:
            key, = aliases
            if key in found:
                raise ValueError(f"Multiple native entities for {key}")
            found[key] = name
    return found


async def run(inputs, reference_layout, endpoint):
    spec = json.loads(inputs.read_text())
    out = reference_layout.with_name(reference_layout.stem + "-contact.json")
    evidence = out.with_suffix(".evidence.json")
    blank = reference_layout.parent / "blank-original.json"
    async with Client(endpoint, timeout=40) as client:
        async def call(name, **params):
            response = await client.call_tool(name, params)
            value = json.loads(response.content[0].text)
            if response.is_error or (isinstance(value, dict) and
                                     (value.get("error") or value.get("success") is False)):
                raise RuntimeError(f"{name}: {value}")
            return value

        async def property_values(path):
            groups = await call("get_actor_properties", asset_path=path)
            return {prop["name"]: prop["value"] for group in groups for prop in group["properties"]}

        def same(a, b):
            return isinstance(a, (int, float)) and math.isclose(a, b, rel_tol=0, abs_tol=1e-7)

        table = {}
        try:
            await call("load_layout", layout_path=str(reference_layout))
            for actor, colliders in spec.items():
                tree = await call("get_entity_hierarchy", asset_path="/" + actor)
                entities = map_entities(tree, colliders)
                for geom, values in colliders.items():
                    item = table[geom] = dict(actor=actor, expected=make_fields(values),
                                              unsupported_solimp_tail=values["solimp"][3:])
                    if geom not in entities:
                        item["error"] = "source collider has no exact native entity mapping"
                        continue
                    path = item["path"] = "/" + actor + "/" + entities[geom]
                    before = item["before"] = await property_values(path)
                    item["writes"] = {}
                    for field, expected in item["expected"].items():
                        if field in before and not same(before[field], expected):
                            try:
                                await call("set_actor_properties", asset_path=path, property_name=field,
                                           property_value=expected)
                                item["writes"][field] = "accepted"
                            except RuntimeError as exc:
                                item["writes"][field] = str(exc)
            await call("save_layout", layout_path=str(out))
            await call("load_layout", layout_path=str(blank))
            await call("load_layout", layout_path=str(out))
            for item in table.values():
                if "path" not in item:
                    continue
                actual = await property_values(item["path"])
                item["after_reopen"] = {field: actual.get(field) for field in item["expected"]}
                item["mismatches"] = [field for field, value in item["expected"].items()
                                      if not same(actual.get(field), value)]
        finally:
            evidence.write_text(json.dumps(dict(layout=str(out), collision_entities=table),
                                           indent=2, ensure_ascii=False) + "\n")
            await call("load_layout", layout_path=str(blank))
    print(out, len(table), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("--endpoint", default="http://127.0.0.1:12345/mcp")
    args = parser.parse_args()
    asyncio.run(run(args.inputs.resolve(), args.layout.resolve(), args.endpoint))
