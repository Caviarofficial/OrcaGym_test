"""Measure whether native depth changes where the reference bowl occludes the plate."""

import argparse
from pathlib import Path

import numpy as np

from stage3.inputs import read, write


def compare(calibration, snapshots, output):
    learned = read(calibration)
    best = learned["candidates"][0]
    if len(learned["true_distances_m"]) < 3 or best["max_error_m"] is None or best["max_error_m"] > 1e-4:
        raise ValueError("Native depth encoding has not passed the known-distance calibration")
    take = tuple(best["order"])
    frames = []
    for phase in ("original", "center_+0.002"):
        folder = snapshots / phase
        raw = np.load(folder / "depth/mujococamera256_depth_0.npy", allow_pickle=False)
        if raw.dtype != np.dtype(">f4") or raw.shape != (256, 256):
            raise ValueError(f"Unexpected native depth array declaration at {folder}")
        block = raw.view(np.uint8).reshape(256, 256, 4)
        depth = np.ascontiguousarray(block[..., take]).view(">f4")[..., 0].astype(np.float64)
        with np.load(folder / "reference-depth-and-masks.npz", allow_pickle=False) as reference:
            frames.append((depth, reference["depth"], reference["bowl"], reference["plate"]))
    (native_before, reference_before, _, plate_before), (native_after, reference_after, bowl, plate_after) = frames
    valid = (np.isfinite(native_before) & np.isfinite(native_after) &
             (native_before > 0) & (native_after > 0) &
             (native_before < 5) & (native_after < 5))
    obscured = plate_before & bowl
    shared_plate = plate_before & plate_after
    native_delta = native_before - native_after
    reference_delta = reference_before - reference_after

    def summarize(mask):
        pixels = mask & valid
        native_values = native_delta[pixels]
        reference_values = reference_delta[pixels]
        if not native_values.size:
            raise ValueError("No valid corresponding pixels in depth mask")
        return dict(reference_pixels=int(mask.sum()), valid_native_pixels=int(pixels.sum()),
                    native_nearer_by_over_1mm=int((native_values > .001).sum()),
                    reference_nearer_by_over_1mm=int((reference_values > .001).sum()),
                    native_median_depth_decrease_m=float(np.median(native_values)),
                    reference_median_depth_decrease_m=float(np.median(reference_values)))

    report = dict(calibration=best, native_payload_order=list(take),
                  ref_plate_occluded_by_bowl=summarize(obscured),
                  ref_plate_visible_in_both=summarize(shared_plate))
    write(output, report)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("calibration", "snapshots", "output"):
        parser.add_argument(field, type=Path)
    args = parser.parse_args()
    compare(args.calibration, args.snapshots, args.output)
