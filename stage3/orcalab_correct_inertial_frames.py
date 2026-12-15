"""Calibrate Panda USD inertias against the body frames compiled by OrcaLab."""

import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdPhysics
from scipy.spatial.transform import Rotation

from stage2.candidate import CandidateEnv
from stage2.physics import OrcaPhysics
from stage3.inputs import write
from stage3.orcalab_recovered_replay import align_inertial_frames, binding, transfer


def calibrate(resources, source, recovered, output, task=None):
    stage = Usd.Stage.Open(str(source))
    calibrations = {}
    for folder in sorted(recovered.glob("*/offline-controls")):
        task = folder.parent.name
        reference = CandidateEnv(resources / "stage2/all" / task, camera_size=0)
        imported = OrcaPhysics(folder / "cpu-with-panda-controls.xml")
        try:
            reference.reset(0)
            reference.set_init_state(reference.initial["official"][0])
            transfer(reference.model, imported, binding(reference.model, imported.model),
                     reference.data.qpos, reference.data.qvel)
            imported.mj_forward()
            # Finger corrections move the geometry and inertial center around the imported origin.
            # Calculate the required absolute inertial center in that original frame.
            rows = align_inertial_frames(reference, imported, reference.metadata["eef_site"])
            payload = {}
            for entry in rows:
                name = entry["body"]
                body_id = imported.model.body("robot0_base_" + name).id
                payload[name] = dict(mass=float(imported.model.body_mass[body_id]),
                                     center=imported.model.body_ipos[body_id].copy(),
                                     inertia=imported.model.body_inertia[body_id].copy(),
                                     axes=imported.model.body_iquat[body_id].copy())
            calibrations[task] = payload
        finally:
            imported.close()
            reference.close()

    first, second = calibrations.values()
    reference_values = calibrations[task] if task else first
    deltas = {}
    for name, values in reference_values.items():
        first_values, second_values = first[name], second[name]
        r0, r1 = (Rotation.from_quat(row["axes"], scalar_first=True).as_matrix()
                  for row in (first_values, second_values))
        matrix_delta = np.linalg.norm(r0 @ np.diag(first_values["inertia"]) @ r0.T -
                                     r1 @ np.diag(second_values["inertia"]) @ r1.T)
        center_delta = np.linalg.norm(first_values["center"] - second_values["center"])
        deltas[name] = dict(center_difference_m=float(center_delta), inertia_tensor_difference=float(matrix_delta),
                           passed=bool(matrix_delta <= 1e-5 and center_delta <= 1e-5),
                           mass=values["mass"], center=values["center"].tolist(),
                           inertia=values["inertia"].tolist(), axes=values["axes"].tolist())
        body = stage.GetPrimAtPath(stage.GetDefaultPrim().GetPath().AppendChild(name))
        api = UsdPhysics.MassAPI(body)
        api.GetMassAttr().Set(values["mass"])
        api.GetCenterOfMassAttr().Set(Gf.Vec3f(*values["center"]))
        api.GetDiagonalInertiaAttr().Set(Gf.Vec3f(*values["inertia"]))
        api.GetPrincipalAxesAttr().Set(Gf.Quatf(float(values["axes"][0]), Gf.Vec3f(*values["axes"][1:])))
    output.parent.mkdir(parents=True, exist_ok=True)
    write(output.with_suffix(".calibration.json"), dict(task=task, links=deltas))
    failed = [name for name, row in deltas.items() if not row["passed"]]
    if failed and not task:
        raise ValueError(f"Scene-dependent calibration: {', '.join(failed)}")
    stage.GetRootLayer().Export(str(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("resources", "source", "recovered", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--task", help="Author a single-layout diagnostic variant")
    calibrate(**vars(parser.parse_args()))
