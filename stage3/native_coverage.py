"""Audit imported OrcaLab task assets against the frozen forty LIBERO layouts."""

import argparse
from pathlib import Path

from stage3.inputs import read, write


def audit(resources):
    stage = resources / "stage3"
    layouts = read(stage / "assets/layouts.json")
    known = {item["source_body"]: item["id"]
             for item in read(stage / "assets/catalog/catalog.json")["models"]}
    imported = stage / "platform/guide-assets-prefab-audit.json"
    guide = imported.is_file()
    runtime = read(imported if guide else stage / "platform/local-asset-audit.json")
    pilots = {}
    suffix = "-seed0-guide-native-layout.fresh-process.json" if guide else "-seed0-native-layout.evidence.json"
    for artifact in sorted((stage / "platform").glob("*" + suffix)):
        data = read(artifact)
        task = artifact.name.removesuffix(suffix)
        pilots[task] = dict(layout=str(Path(data["layout"]).relative_to(resources)),
                            native_instances={entry["actor"]["name"] for entry in data["actors"]})
    results = {}
    comp_fields = ("friction", "solref", "solimp", "condim", "margin", "priority")
    for task, layout in layouts["tasks"].items():
        pilot = pilots.get(task)
        instances = []
        verified_fields = {}
        parity_dir = stage / f"platform/contact-fields-runtime-{task}"
        parity = parity_dir / "field-parity.json"
        if parity.is_file():
            contact = read(parity)
            if not contact["missing"] and not contact["mismatches"]:
                verified_fields = dict(fields=list(comp_fields), collider_count=contact["matching_all_fields"],
                                       evidence=str(parity.relative_to(resources)))
        for item in layout["instances"]:
            body = item["source_body"]
            model = known.get(body)
            asset = runtime.get(model)
            verified = pilot is not None and body in pilot["native_instances"]
            if verified and asset is None:
                raise ValueError(f"No asset audit for {task}, {body}")
            row = dict(source_body=body, instance_id=item["instance_id"],
                       status="reopened_native_pilot" if verified else "exact_native_binding_unverified")
            if asset:
                row["candidate_asset_by_source_body"] = asset["asset" if guide else "spawnable"]["asset_id"]
            instances.append(row)
        requirements = dict(
            movable_and_fixture_objects={name: dict(body=obj["body"], joints=obj["joints"],
                                                    colliders=obj["contact_geoms"])
                                         for name, obj in layout["objects"].items()},
            areas={name: dict(parent=site["parent"], size=site["size"])
                   for name, site in layout["sites"].items()},
            cameras={cam["name"]: cam["parent"] for cam in layout["cameras"]},
        )
        results[task] = dict(suite=layout["suite"], instances=instances,
                             reference_bindings=requirements, verified_native_contact_fields=verified_fields,
                             pending_contact_fields=[] if verified_fields else list(comp_fields),
                             pending_layout_instances=[item["instance_id"] for item in instances
                                                       if item["status"] != "reopened_native_pilot"],
                             reopened_layout=pilot["layout"] if pilot else None,
                             exact_native_instances=sum(item["status"] == "reopened_native_pilot" for item in instances),
                             source_regions=len(layout["sites"]), source_resources=len(layout["resources"]),
                             native_contact_and_render_protocol="not_yet_qualified",
                             redistribution_review="original_mesh_and_texture_permissions_pending")
    stats = dict(tasks=len(results), reopened_pilots=len(pilots), source_resources=len(layouts["resources"]),
                 total_instances=sum(len(row["instances"]) for row in results.values()),
                 verified_native_instances=sum(row["exact_native_instances"] for row in results.values()))
    if stats["tasks"] != 40 or stats["reopened_pilots"] != 2:
        raise ValueError(f"Incomplete coverage inventory: {stats}")
    write(stage / "platform/native-coverage.json", dict(summary=stats, tasks=results))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    print(audit(parser.parse_args().resources.resolve()))
