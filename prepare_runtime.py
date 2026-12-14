"""Adapt the pinned legacy robosuite bindings inside the pilot venv."""
import sys
import sysconfig
from pathlib import Path


def replace_pinned(path, old, new, expected=1):
    text = path.read_text(encoding="utf-8")
    if text.count(new) == expected:
        return
    if text.count(old) != expected:
        raise RuntimeError(f"Unexpected robosuite source: {path}")
    path.write_text(text.replace(old, new), encoding="utf-8")


if __name__ == "__main__":
    from importlib.metadata import version

    if sys.prefix == sys.base_prefix or version("robosuite") != "1.4.1" or version("mujoco") != "3.12.0":
        raise RuntimeError("Use the project venv with robosuite 1.4.1 and MuJoCo 3.12.0")
    suite = Path(sysconfig.get_path("purelib")) / "robosuite"
    bindings = suite / "utils/binding_utils.py"
    replace_pinned(suite / "controllers/base_controller.py",
                 "self.sim.model._model, mass_matrix, self.sim.data.qM",
                 "self.sim.model._model, self.sim.data._data, mass_matrix")
    if sys.platform == "win32":
        replace_pinned(bindings, 'os.path.dirname(__file__), "mujoco.dll"',
                     'os.path.dirname(mujoco.__file__), "mujoco.dll"')
        replace_pinned(bindings, 'if macros.MUJOCO_GPU_RENDERING and',
                     'if _SYSTEM != "Windows" and macros.MUJOCO_GPU_RENDERING and')
    elif sys.platform.startswith("linux"):
        # The Linux 3.12 binding compares a joint enum and a NumPy scalar
        # asymmetrically in tuple membership. Use the C enum's integer value.
        replace_pinned(bindings, "joint_type = self.jnt_type[joint_id]",
                     "joint_type = int(self.jnt_type[joint_id])", expected=2)
