"""Synchronized camera exchange independent of renderer implementation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SampleStamp:
    world: str
    reset: int
    substep: int
    sequence: int
    time: float


@dataclass(frozen=True)
class Frame:
    camera: str
    stamp: SampleStamp
    rgb: np.ndarray


def validate_frames(frames, cameras, stamp, size):
    observations = {}
    for frame in frames:
        key = frame.camera + "_image"
        if frame.camera not in cameras or key in observations:
            raise ValueError(f"Unexpected or repeated camera {frame.camera}")
        if frame.stamp != stamp:
            raise ValueError(f"Frame {frame.camera} is from {frame.stamp}, expected {stamp}")
        if frame.rgb.dtype != np.uint8 or frame.rgb.shape != (size, size, 3):
            raise ValueError(f"Invalid RGB format for {frame.camera}")
        observations[key] = frame.rgb
    if len(observations) != len(cameras):
        raise ValueError("Missing camera frame")
    return observations
