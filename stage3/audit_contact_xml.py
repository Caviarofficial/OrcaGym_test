"""Compare effective contact parameters of the native XML against exact source bindings."""

import argparse
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np

from stage3.inputs import read, write


def audit(spec, evidence, output, target):
    source = read(spec)
    fields = read(evidence)["collision_entities"]
    xml = ET.parse(output)
    uuid_suffix = re.compile(r"_[0-9a-f]{8}(?:_[0-9a-f]{4}){3}_[0-9a-f]{12}$", re.IGNORECASE)
    native = [(uuid_suffix.sub("", node.get("name")), node)
              for node in xml.iter("geom") if node.get("name")]
    mismatches = []
    missing = []
    matched = 0
    for actor, geometries in source.items():
        for name, row in geometries.items():
            expected = {key: np.atleast_1d(value) for key, value in row.items()}
            entity = fields[name].get("path", "").rsplit("/", 1)[-1]
            prefix = actor + "_" + entity
            # The export adds a UUID to the entity name. Texture-derived prefab
            # leaf names may include extra source prefixes, so fall back to
            # the same collision key used by the native editor binding.
            matches = [node for key, node in native
                       if entity and (key == prefix or key == f"{actor}_collision_{name}")]
            if len(matches) != 1:
                missing.append(dict(actor=actor, source_geom=name, matches=len(matches)))
                continue
            node, = matches
            mismatched = {}
            for key, value in expected.items():
                text = node.get(key)
                if key == "condim" and text is None:
                    text = "3"
                if key in ("margin", "priority") and text is None:
                    text = "0"
                if text is None:
                    mismatched[key] = dict(source=value.tolist(), native=None)
                    continue
                native_value = np.fromstring(text, sep=" ")
                if key == "solimp" and len(native_value) == 3:
                    native_value = np.r_[native_value, 0.5, 2.0]
                if value.shape != native_value.shape or not np.allclose(value, native_value, rtol=0, atol=1e-7):
                    mismatched[key] = dict(source=value.tolist(), native=native_value.tolist())
            if mismatched:
                mismatches.append(dict(actor=actor, source_geom=name, fields=mismatched))
            else:
                matched += 1
    write(target, dict(expected=sum(map(len, source.values())), matching_all_fields=matched,
                       missing=missing, mismatches=mismatches))
    print(matched, "fully matched;", len(mismatches), "field differences;", len(missing), "unbound", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("spec", "edited", "native", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    audit(args.spec, args.edited, args.native, args.output)
