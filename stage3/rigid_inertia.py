"""Combine source inertias when an imported rigid body owns welded children."""

import mujoco
import numpy as np


def welded_inertia(model, data, owner):
    bodies = [owner]
    for index in range(owner + 1, model.nbody):
        if model.body_parentid[index] in bodies and model.body_jntnum[index] == 0:
            bodies.append(index)
    masses = model.body_mass[bodies]
    # Preserve the source principal axes when there is nothing to combine.
    if np.count_nonzero(masses[1:]) == 0:
        return (bodies, float(masses[0]), model.body_ipos[owner].copy(),
                model.body_inertia[owner].copy(), model.body_iquat[owner].copy())
    frame = data.xmat[owner].reshape(3, 3)
    positions = (data.xipos[bodies] - data.xpos[owner]) @ frame
    center = np.average(positions, axis=0, weights=masses)
    tensor = np.zeros((3, 3))
    for body, mass, position in zip(bodies, masses, positions):
        if mass == 0:
            continue
        basis = frame.T @ data.ximat[body].reshape(3, 3)
        offset = position - center
        tensor += basis @ np.diag(model.body_inertia[body]) @ basis.T
        tensor += mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    orientation = np.empty(4)
    mujoco.mju_mat2Quat(orientation, np.ascontiguousarray(axes).ravel())
    return bodies, float(masses.sum()), center, moments, orientation
