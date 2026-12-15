"""Author measured finger collision, visual and mass positional offsets."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from stage3.inputs import read, write


def build(source, output, observations):
    stage = Usd.Stage.Open(str(source))
    rows = [row for path in observations for row in read(path)]
    report = {}
    for index, side in enumerate(("left", "right"), start=1):
        pad = f"gripper0_finger{index}_pad_collision"
        values = np.asarray([row["correction_in_native_body_m"] for row in rows if row["pad"] == pad])
        if len(values) < 5 or np.ptp(values, axis=0).max() > 1e-5:
            raise ValueError(f"Correction for {pad} is not pose-invariant across the supplied sweep")
        delta = values.mean(axis=0)
        body = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendChild(f"gripper0_{side}finger"))
        for child in body.GetChildren():
            transform = UsdGeom.Xformable(child)
            op, = [op for op in transform.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate]
            op.Set(op.Get() + Gf.Vec3d(*delta))
        center = UsdPhysics.MassAPI(body).GetCenterOfMassAttr()
        center.Set(center.Get() + Gf.Vec3f(*delta))
        report[side] = {"offset_m": delta.tolist(), "max_component_spread_m": float(np.ptp(values, axis=0).max()),
                        "samples": len(values)}
    output.parent.mkdir(parents=True, exist_ok=True)
    stage.GetRootLayer().Export(str(output))
    write(output.with_suffix(".calibration.json"), report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("observations", type=Path, nargs="+")
    build(**vars(parser.parse_args()))
