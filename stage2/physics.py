"""OrcaGym physics selection and synchronized MuJoCo-host compatibility."""

from contextlib import contextmanager
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from orca_gym.core.euler.mujoco_sim_core import MuJoCoSimCore


BACKENDS = ("mujoco", "euler")


class EulerSDKUnavailable(RuntimeError):
    """The Euler module cannot be imported by the selected interpreter."""


def require_euler():
    try:
        from orca.euler import SolverMujocoSingleWorld
    except ImportError as exc:
        raise EulerSDKUnavailable(f"Euler SDK import failed: {exc}") from exc
    return SolverMujocoSingleWorld


@contextmanager
def prepared_scene(path, fixtures):
    """Bake scenario poses into the model loaded by both the Euler GPU and host."""
    if fixtures is None:
        yield Path(path)
        return
    path = Path(path)
    model = mujoco.MjModel.from_xml_path(str(path))
    positions, quaternions = fixtures
    changed = np.flatnonzero(
        np.any(model.body_pos != positions, axis=1)
        | np.any(model.body_quat != quaternions, axis=1)
    )
    if not changed.size:
        yield path
        return
    root = ET.parse(path)
    bodies = {body.get("name"): body for body in root.iter("body") if body.get("name")}
    for node in root.iter():
        if "file" in node.attrib:
            node.set("file", str((path.parent / node.get("file")).resolve(strict=True)))
    for index in changed:
        name = model.body(int(index)).name
        if name not in bodies:
            raise ValueError(f"Cannot bake changed body {name!r} from {path}")
        body = bodies[name]
        for key in ("axisangle", "xyaxes", "zaxis", "euler"):
            body.attrib.pop(key, None)
        body.set("pos", " ".join(map(str, positions[index])))
        body.set("quat", " ".join(map(str, quaternions[index])))
    with tempfile.TemporaryDirectory() as tmp:
        baked = Path(tmp) / "scene.xml"
        root.write(baked, encoding="utf-8")
        yield baked


class OrcaPhysics:
    """Expose live OrcaGym host state in the form expected by its OSC controller."""

    def __init__(self, path, backend="mujoco", fixtures=None):
        if backend not in BACKENDS:
            raise ValueError(f"Unknown physics backend: {backend}")
        self.backend = backend
        self.solver = None
        self.steps = 0
        self._joint_indexes = {}
        self._actuators = {}
        self._geometry = {}
        if backend == "euler":
            solver_type = require_euler()
            from orca_gym.core.euler.mujoco_sim_core_euler import MuJoCoSimCoreEuler

            self.core = MuJoCoSimCoreEuler()
            with prepared_scene(path, fixtures) as model_path:
                self.core.init_simulation(str(model_path), device="cuda", nworld=1)
            self.solver = self.core.solver
            if not isinstance(self.solver, solver_type):
                self.close()
                raise RuntimeError("OrcaGym did not initialize the requested Euler solver")
            reported_device = self.evidence()["reported_device"]
            if reported_device and not reported_device.lower().startswith("cuda"):
                self.close()
                raise RuntimeError(f"Expected a CUDA Euler solver, got {reported_device}")
        else:
            self.core = MuJoCoSimCore()
            self.core.init_simulation(str(path))
        self.core.sync_to_view(self)
        if fixtures is not None:
            self.verify_fixture_poses(fixtures)
        self.opt = self.model.opt

    def verify_fixture_poses(self, fixtures):
        positions, quaternions = fixtures
        np.testing.assert_allclose(self.model.body_pos, positions, rtol=0, atol=1e-10)
        dots = np.einsum("ij,ij->i", self.model.body_quat, quaternions)
        np.testing.assert_allclose(np.abs(dots), 1, rtol=0, atol=1e-10)

    def reset(self):
        self.core.reset_data()
        self.core.sync_to_view(self)
        self.steps = 0

    def restore(self, state):
        state = np.asarray(state)
        if state.shape != (1 + self.model.nq + self.model.nv,) or not np.isfinite(state).all():
            raise ValueError("Invalid flattened LIBERO state")
        self.core.set_qpos_qvel(state[1:1 + self.model.nq], state[1 + self.model.nq:])
        self.data.time = state[0]
        self.mj_forward()
        if self.solver is not None:
            np.testing.assert_allclose(self.data.time, state[0], rtol=0, atol=1e-5)
            np.testing.assert_allclose(self.data.qpos, state[1:1 + self.model.nq], rtol=0, atol=1e-5)
            np.testing.assert_allclose(self.data.qvel, state[1 + self.model.nq:], rtol=0, atol=1e-5)

    def evidence(self):
        solver = self.solver
        return dict(
            physics_backend=self.backend, core=type(self.core).__name__,
            solver=None if solver is None else type(solver).__name__,
            requested_device="cuda" if solver is not None else "cpu",
            reported_device=None if solver is None else str(getattr(solver, "device", "") or "") or None,
            confirmed_physics_steps=self.steps, host_requires_mujoco=True,
        )

    def close(self):
        if self.solver is None:
            self.core.close_provider_sensors()
        else:
            close = getattr(self.solver, "close", None)
            if callable(close):
                close()
            self.solver = None
            self.core = None

    def _sync_from_mjdata(self, data, model):
        self.data = data
        self.model = model

    def mj_forward(self):
        self.core.forward()
        if self.solver is not None:
            self.core.sync_to_view(self)

    def step(self, ctrl):
        before = float(self.data.time)
        self.core.set_ctrl(ctrl)
        self.core.step(1)
        if self.solver is not None:
            self.core.sync_to_view(self)
            elapsed = float(self.data.time) - before
            if not np.isclose(elapsed, self.opt.timestep, rtol=0, atol=1e-5):
                raise RuntimeError(f"Euler physical clock advanced by {elapsed:g}, expected {self.opt.timestep:g}")
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("Euler returned a non-finite state after synchronization")
        self.steps += 1

    def query_site_pos_and_mat(self, names):
        return {name: dict(xpos=self.data.site(name).xpos, xmat=self.data.site(name).xmat)
                for name in names}

    def query_joint_qpos(self, names):
        return {name: self.data.joint(name).qpos for name in names}

    def query_joint_qvel(self, names):
        return {name: self.data.joint(name).qvel for name in names}

    def mj_jac_site(self, names):
        result = {}
        for name in names:
            jacp, jacr = np.zeros((2, 3, self.model.nv))
            mujoco.mj_jacSite(self.model, self.data, jacp, jacr, self.model.site(name).id)
            result[name] = dict(jacp=jacp, jacr=jacr)
        return result

    def mj_fullM(self):
        matrix = np.empty((self.model.nv, self.model.nv))
        mujoco.mj_fullM(self.model, self.data, matrix)
        return matrix



    @property
    def timestep(self):
        return float(self.opt.timestep)

    @property
    def time(self):
        return float(self.data.time)

    def validate_joint_layout(self, metadata, task):
        names = [self.model.joint(i).name for i in range(self.model.njnt)]
        if (names != metadata["joint_names"]
                or list(self.model.jnt_qposadr) != metadata["qpos_addresses"]
                or list(self.model.jnt_dofadr) != metadata["qvel_addresses"]):
            raise ValueError(f"Unexpected coordinate layout for {task}")

    def controller_joint_indexes(self, names):
        key = tuple(names)
        if key not in self._joint_indexes:
            ids = [self.model.joint(name).id for name in names]
            self._joint_indexes[key] = dict(joints=names, qpos=self.model.jnt_qposadr[ids],
                                            qvel=self.model.jnt_dofadr[ids])
        return self._joint_indexes[key]

    def positions(self, names):
        return self.data.qpos[self.controller_joint_indexes(names)["qpos"]]

    def velocities(self, names):
        return self.data.qvel[self.controller_joint_indexes(names)["qvel"]]

    def joint_position(self, name):
        return self.data.joint(name).qpos

    def body_position(self, name):
        return self.data.body(name).xpos

    def body_quaternion(self, name):
        return self.data.body(name).xquat

    def site_pose(self, name):
        site = self.data.site(name)
        return site.xpos, site.xmat.reshape(3, 3)

    def has_contact(self, left, right):
        a = self._geom_ids(left)
        b = self._geom_ids(right)
        return any((pair.geom1 in a and pair.geom2 in b) or
                   (pair.geom2 in a and pair.geom1 in b) for pair in self.data.contact)

    def _geom_ids(self, names):
        key = tuple(names)
        if key not in self._geometry:
            self._geometry[key] = {self.model.geom(name).id for name in names}
        return self._geometry[key]

    def set_site_visible(self, name, active):
        alpha = self.model.site(name).rgba
        if bool(alpha[3] > 0) != active:
            alpha[3] = 1 - alpha[3]

    def set_fixture_poses(self, positions, quaternions):
        np.copyto(self.model.body_pos, positions)
        np.copyto(self.model.body_quat, quaternions)

    def set_site_colors(self, colors):
        np.copyto(self.model.site_rgba, colors)

    def set_joint_positions(self, names, positions):
        self.data.qpos[self.controller_joint_indexes(names)["qpos"]] = positions
        if self.solver is not None:
            self.core.set_qpos_qvel(self.data.qpos, self.data.qvel)

    def _actuator_ids(self, names):
        key = tuple(names)
        if key not in self._actuators:
            self._actuators[key] = [self.model.actuator(name).id for name in names]
        return self._actuators[key]

    def actuator_limits(self, names):
        return self.model.actuator_ctrlrange[self._actuator_ids(names)]

    def set_actuators(self, names, controls):
        self.data.ctrl[self._actuator_ids(names)] = controls

    def advance(self):
        self.step(self.data.ctrl)

    def snapshot(self):
        return np.concatenate(([self.time], self.data.qpos, self.data.qvel))


class HostCameras:
    source = "mujoco-egl"

    def __init__(self, world, size):
        self.world = world
        self.renderer = mujoco.Renderer(world.model, height=size, width=size)
        self.options = mujoco.MjvOption()
        self.options.geomgroup[0] = 0

    def capture(self, cameras, stamp):
        from stage3.frames import Frame

        for name in cameras:
            self.renderer.update_scene(self.world.data, camera=name, scene_option=self.options)
            yield Frame(name, stamp, self.renderer.render()[::-1].copy())

    def close(self):
        self.renderer.close()
