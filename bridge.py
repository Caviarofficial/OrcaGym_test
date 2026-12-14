"""LIBERO tabletop task logic and OSC controller on OrcaGym's offline physics API."""
import asyncio
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import robosuite
import yaml
from orca_gym.core.euler.mujoco_sim_core import MuJoCoSimCore
from orca_gym.core.euler.mujoco_sim_core_euler import MuJoCoSimCoreEuler
from orca_gym.core.orca_gym_local import OrcaGymLocal
from robosuite.utils.binding_utils import MjSim

from prepare_demos import CACHE

COMMIT = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
CHECKOUT = Path(os.environ.get("ORCA_LIBERO_CHECKOUT", CACHE / "libero-source"))
LIBERO = CHECKOUT / "libero/libero"
sys.path.insert(0, str(CHECKOUT))
config = CACHE / f"config-{CHECKOUT.name}"
config.mkdir(parents=True, exist_ok=True)
os.environ["LIBERO_CONFIG_PATH"] = str(config)
if not (config / "config.yaml").exists():
    paths = dict(benchmark_root=LIBERO, bddl_files=LIBERO / "bddl_files",
                 init_states=LIBERO / "init_files", datasets=CACHE, assets=LIBERO / "assets")
    (config / "config.yaml").write_text(yaml.safe_dump({k: str(v) for k, v in paths.items()}))

from libero.libero.envs import TASK_MAPPING

NativeTabletop = TASK_MAPPING["libero_tabletop_manipulation"]
CORE_BACKENDS = ("core-mujoco", "euler")


def localize_scene(xml):
    """Resolve machine-specific paths embedded in the public demonstration."""
    root = ET.fromstring(xml)
    for element in root.iter():
        if "file" not in element.attrib:
            continue
        prefix, suffix = element.attrib["file"].split("/assets/", 1)
        if prefix.endswith("/robosuite/models"):
            assets = Path(robosuite.__file__).parent / "models/assets"
        elif prefix.endswith("/chiliocosm") or prefix.endswith("/libero"):
            assets = LIBERO / "assets"
        else:
            raise ValueError(f"Unknown asset prefix {prefix}")
        path = (assets / suffix).resolve(strict=True)
        element.set("file", path.as_posix())
    return ET.tostring(root, encoding="unicode")


class OrcaSim(MjSim):
    def __init__(self, xml):
        self.scene_dir = tempfile.TemporaryDirectory()
        scene = Path(self.scene_dir.name) / "scene.xml"
        scene.write_text(xml, encoding="utf-8")
        self.backend = OrcaGymLocal(None, skip_grpc_load=True, local_xml_path=str(scene))
        option = ET.fromstring(xml).find("option")
        timestep = option.get("timestep", "0.002") if option is not None else "0.002"
        self.backend.set_time_step(float(timestep))
        asyncio.run(self.backend.init_simulation(str(scene)))
        # robosuite's controller and LIBERO predicates must see the same live
        # MjModel / MjData that OrcaGym advances, including contacts and Jacobians.
        super().__init__(self.backend._mjModel)
        self.data._data = self.backend._mjData
        self.physics_steps = 0

    def forward(self):
        self.backend.mj_forward()

    def step(self, with_udd=True):
        self.backend.set_ctrl(self.data.ctrl)
        self.backend.mj_step(nstep=1)
        self.physics_steps += 1

    def free(self):
        super().free()
        self.scene_dir.cleanup()


class EulerRuntimeUnavailable(RuntimeError):
    """The Euler solver could not be imported while creating a GPU world."""


class CoreReplaySim(MjSim):
    """Adapt OrcaGym's single-world core to robosuite's controller and renderer."""
    def __init__(self, scene, backend):
        if backend == "euler":
            self.core = MuJoCoSimCoreEuler()
            try:
                self.core.init_simulation(str(scene), device="cuda", nworld=1)
            except RuntimeError as exc:
                if isinstance(exc.__cause__, ImportError):
                    raise EulerRuntimeUnavailable(str(exc)) from exc.__cause__
                raise
        elif backend == "core-mujoco":
            self.core = MuJoCoSimCore()
            self.core.init_simulation(str(scene))
        else:
            raise ValueError(f"Unknown core backend {backend}")
        self.physics_steps = 0
        self.core.sync_to_view(self)

    def _sync_from_mjdata(self, data, model):
        # This is the view callback used by both OrcaGym cores. Bind robosuite
        # to the synchronized host data so contacts, Jacobians and images agree.
        if not hasattr(self, "model"):
            super().__init__(model)
        self.data._data = data

    def reset(self):
        self.core.reset_data()
        self.core.sync_to_view(self)
        self.physics_steps = 0

    def forward(self):
        # robosuite can write joint positions directly during reset.
        self.core.set_qpos_qvel(self.data.qpos, self.data.qvel)
        self.core.forward()
        self.core.sync_to_view(self)

    def step(self, with_udd=True):
        self.core.set_ctrl(self.data.ctrl)
        self.core.step(nstep=1)
        self.core.sync_to_view(self)
        self.physics_steps += 1


class LiberoTabletop(NativeTabletop):
    def _assert_problem_name(self):
        if self.parsed_problem["problem_name"] != NativeTabletop.__name__.lower():
            raise ValueError("Expected a LIBERO tabletop BDDL problem")

    def check_success(self):
        return self._check_success()


class FixedCoreTabletop(LiberoTabletop):
    """Use the recorded fixture layout for every reset of this replay environment."""
    def __init__(self, *args, scene_xml_text, core_backend, **kwargs):
        self.scene_xml_text = scene_xml_text
        self.core_backend = core_backend
        super().__init__(*args, **kwargs)

    def _initialize_sim(self, xml_string=None):
        self.deterministic_reset = True
        with tempfile.TemporaryDirectory() as tmp:
            scene = Path(tmp) / "scene.xml"
            scene.write_text(xml_string or self.scene_xml_text, encoding="utf-8")
            self.sim = CoreReplaySim(scene, self.core_backend)
        self.sim.forward()
        self.initialize_time(self.control_freq)

    def reset(self):
        self.deterministic_reset = True
        return super().reset()


class OrcaTabletop(LiberoTabletop):
    def reset(self):
        obs = super().reset()
        self.sim.backend.update_data()
        return obs

    def step(self, action):
        transition = super().step(action)
        self.sim.backend.update_data()
        return transition

    def set_init_state(self, state):
        self.sim.set_state_from_flattened(state)
        self.sim.forward()
        self._post_process()
        self.sim.backend.update_data()
        return self._get_observations(force_update=True)

    def _initialize_sim(self, xml_string=None):
        xml = xml_string or self.model.get_xml()
        if self._xml_processor is not None:
            xml = self._xml_processor(xml)
        self.sim = OrcaSim(xml)
        self.sim.forward()
        self.initialize_time(self.control_freq)


def make_env(task, backend, cameras=True, *, scene_xml=None, bddl_file=None):
    options = {}
    if backend in CORE_BACKENDS:
        if scene_xml is None:
            raise ValueError("A fixed LIBERO scene XML is required for core replay")
        options.update(scene_xml_text=scene_xml, core_backend=backend)
        task_class = FixedCoreTabletop
    else:
        task_class = {"orca": OrcaTabletop, "native": NativeTabletop}[backend]
    return task_class(
        str(bddl_file or LIBERO / "bddl_files/libero_goal" / f"{task}.bddl"),
        robots=["Panda"], controller_configs=robosuite.load_controller_config(default_controller="OSC_POSE"),
        initialization_noise=None, control_freq=20, hard_reset=False, has_renderer=False,
        has_offscreen_renderer=cameras, use_camera_obs=cameras,
        camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=128, camera_widths=128,
        **options,
    )
