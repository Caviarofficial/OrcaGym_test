"""Try a zero-control step on the requested OrcaGym core using a LIBERO demo's initial state."""
import argparse
import json
import tempfile
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

import numpy as np
from orca_gym.core.euler.mujoco_sim_core import MuJoCoSimCore
from orca_gym.core.euler.mujoco_sim_core_euler import MuJoCoSimCoreEuler, prepare_host_model
from orca_gym.core.euler.orca_gym_data_view import OrcaGymDataView

from scene_bundle import read_manifest


@contextmanager
def probe_inputs(task, episode, bundle):
    if bundle is not None:
        with np.load(bundle / f"{task}.npz") as demo:
            yield (bundle / f"{task}.xml").resolve(strict=True), demo["state"]
        return
    from bridge import localize_scene
    from prepare_demos import prepare
    with np.load(prepare(task, episode)) as demo, tempfile.TemporaryDirectory() as tmp:
        scene = Path(tmp) / "scene.xml"
        scene.write_text(localize_scene(str(demo["xml"])), encoding="utf-8")
        yield scene, demo["state"]


def probe(task, backend, episode=1, bundle=None):
    result = dict(task=task, episode=episode, stage="prepare_scene", confirmed_physics_steps=0)
    try:
        with probe_inputs(task, episode, bundle) as (scene, state):
            model = prepare_host_model(str(scene), timestep=0.002)
            if len(state) != 1 + model.nq + model.nv:
                raise ValueError("Unexpected demo state dimensions")
            result["host_model"] = dict(nq=model.nq, nv=model.nv, nu=model.nu)
            result["stage"] = f"init_{backend}"
            if backend == "euler":
                core = MuJoCoSimCoreEuler()
                core.init_simulation(str(scene), device="cuda", nworld=1, timestep=0.002)
            else:
                core = MuJoCoSimCore()
                core.init_simulation(str(scene))
            result["stage"] = "restore_state"
            core.set_qpos_qvel(state[1:1 + model.nq], state[1 + model.nq:])
            core.forward()
            view = OrcaGymDataView()
            core.sync_to_view(view)
            np.testing.assert_allclose(view.qpos, state[1:1 + model.nq], atol=1e-5, rtol=0)
            np.testing.assert_allclose(view.qvel, state[1 + model.nq:], atol=1e-5, rtol=0)
            result["stage"] = "single_step"
            start = view.time
            core.set_ctrl(np.zeros(model.nu))
            core.step(nstep=1)
            core.sync_to_view(view)
            np.testing.assert_allclose(view.time - start, 0.002, atol=1e-6)
            if not np.isfinite(view.qpos).all() or not np.isfinite(view.qvel).all():
                raise ValueError("Non-finite simulation state after stepping")
            result.update(stage="completed", confirmed_physics_steps=1, elapsed_sim_seconds=view.time - start)
    except Exception as exc:
        result["error"] = str(exc)
        if exc.__cause__:
            result["cause"] = str(exc.__cause__)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=("euler", "mujoco"), default="euler")
    parser.add_argument("--bundle", type=Path, help="Directory containing the unpacked scene bundle")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    backend = args.backend
    if args.bundle is None:
        from prepare_demos import REVISION, TASKS
        tasks, revision, episode = TASKS, REVISION, 1
    else:
        manifest = read_manifest(args.bundle)
        tasks, revision, episode = manifest["tasks"], manifest["dataset_revision"], manifest["episode"]
    rows = [probe(name, backend, episode, args.bundle) for name in tasks]
    output = args.output or Path(__file__).parent / f"results/{backend}_probe.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = dict(orca_gym=version("orca-gym"), backend=backend, device="cuda" if backend == "euler" else "cpu",
                  dataset_revision=revision, tasks=rows)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output)
    raise SystemExit(0 if all(row["confirmed_physics_steps"] == 1 for row in rows) else 1)
