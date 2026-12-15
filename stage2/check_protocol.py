"""Record official initial states, five warm-up steps and deterministic control probes."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage2.evaluate import reference_env
from stage2.replay import PROPRIO, VIEWS


def check(bundle, output, backend, trials, restore_all=False):
    manifest = json.loads((bundle / "manifest.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for task in manifest["tasks"]:
        folder = bundle / task
        meta = json.loads((folder / "task.json").read_text())
        with np.load(folder / "initial.npz") as arrays:
            official = arrays["official"]
        if backend == "reference":
            env = reference_env(folder)
            env.seed(meta["seed"])

            def state():
                return env.get_sim_state()

            def controls():
                return env.sim.data.ctrl.copy()

            host_model, host_data = lambda: env.sim.model._model, lambda: env.sim.data._data

            def predicates():
                return [bool(env.env._eval_predicate(goal)) for goal in meta["goals"]]
        else:
            from stage2.candidate import CandidateEnv
            env = CandidateEnv(folder, camera_size=256)
            state = env.get_sim_state

            def controls():
                return env.data.ctrl.copy()

            host_model, host_data = lambda: env.model, lambda: env.data

            def predicates():
                return [bool(env.predicates.evaluate(goal)) for goal in meta["goals"]]
        if restore_all:
            from stage2.candidate import CandidateEnv
            unrendered = CandidateEnv(folder, camera_size=0)
            try:
                unrendered.reset(0)
                for initial in official:
                    unrendered.set_init_state(initial)
                    np.testing.assert_array_equal(unrendered.get_sim_state(), initial)
                    if not np.isfinite(unrendered.data.xpos).all():
                        raise ValueError(f"Invalid body transforms in {task}")
            finally:
                unrendered.close()
        try:
            for trial in range(trials):
                env.reset()
                reset_state = state()
                reset_fixtures = np.column_stack((host_model().body_pos, host_model().body_quat))
                obs = env.set_init_state(official[trial])
                initial = state()
                data = host_data()
                body_pose = np.column_stack((data.xpos, data.xquat))
                camera_pose = np.column_stack((data.cam_xpos, data.cam_xmat))
                values = [predicates()]
                images = {key: [obs[key]] for key in VIEWS}
                proprio = {key: [obs[key]] for key in PROPRIO}
                trajectory, ctrl, done, targets = [initial], [controls()], [], []
                probes = np.concatenate((np.zeros((5, 7)), np.eye(7) * .5, np.eye(7) * -.5))
                for action in probes:
                    obs, _, success, _ = env.step(action)
                    controller = (env.robots[0].controller if backend == "reference"
                                  else env.controller)
                    targets.append(np.concatenate((controller.goal_pos, controller.goal_ori.ravel())))
                    trajectory.append(state())
                    ctrl.append(controls())
                    values.append(predicates())
                    done.append(bool(success))
                    for key in VIEWS:
                        images[key].append(obs[key])
                    for key in PROPRIO:
                        proprio[key].append(obs[key])
                np.savez_compressed(output / f"{task}-{trial:03d}.npz", reset_state=reset_state,
                                    states=trajectory, controls=ctrl, targets=targets, predicates=values,
                                    reset_fixtures=reset_fixtures, body_pose=body_pose,
                                    camera_pose=camera_pose,
                                    done=done, **images, **proprio)
            print(task, trials, f"restored={len(official) if restore_all else trials}", flush=True)
        finally:
            env.close()


def compare(reference, candidate, output):
    files = sorted(reference.glob("*.npz"))
    if not files or {path.name for path in files} != {path.name for path in candidate.glob("*.npz")}:
        raise ValueError("Protocol probe sets differ")
    rows = {}
    for path in files:
        with np.load(path) as native, np.load(candidate / path.name) as actual:
            if set(native.files) != set(actual.files):
                raise ValueError(f"Protocol fields differ in {path.name}")
            rows[path.stem] = {
                key: float(np.max(np.abs(native[key].astype(float) - actual[key])))
                for key in native.files
            }
    output.write_text(json.dumps(rows, indent=2) + "\n")
    for case, deltas in rows.items():
        for key, delta in deltas.items():
            limit = 1 if key in VIEWS else 1e-8
            if delta > limit:
                raise ValueError(f"{case}: {key} delta {delta:g} exceeds {limit:g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "candidate", "compare"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--comparison", type=Path)
    parser.add_argument("--restore-all", action="store_true")
    args = parser.parse_args()
    if args.backend == "compare":
        if args.comparison is None:
            parser.error("compare requires --comparison with the candidate trace directory")
        compare(args.bundle, args.comparison, args.output)
    else:
        if args.restore_all and args.backend != "candidate":
            parser.error("--restore-all is for the isolated candidate")
        check(args.bundle.resolve(), args.output, args.backend, args.trials, args.restore_all)
