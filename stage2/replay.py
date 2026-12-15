"""Generate independent positive and negative traces for the two pilot tasks."""

import argparse
import json
from pathlib import Path

import numpy as np


TASKS = {
    "open_the_middle_drawer_of_the_cabinet": (True, True),
    "put_the_bowl_on_the_plate": (False, True),
}
VIEWS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIO = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")


def replay(backend, folder, episode, output, physics_backend="mujoco"):
    with np.load(folder / f"demo_{episode}.npz", allow_pickle=False) as demo:
        initial, actions = demo["state"], demo["actions"]
    if backend == "reference":
        from bridge import make_env
        env = make_env(folder.name, "native", bddl_file=folder / "task.bddl")
    else:
        from stage2.candidate import CandidateEnv
        env = CandidateEnv(folder, demo=episode, backend=physics_backend)
    trajectory, observations, controls, predicates = [], [], [], []
    try:
        if backend == "reference":
            env.reset_from_xml_string((folder / f"demo_{episode}.xml").read_text()
                                      .replace('file="../assets/', f'file="{folder.parent}/assets/'))
            env.sim.set_state_from_flattened(initial)
            env.sim.forward()
            env._post_process()
            obs = env._get_observations(force_update=True)
            state = lambda: env.sim.get_state().flatten()
            ctrl = lambda: env.sim.data.ctrl.copy()
            done = bool(env._check_success())
        else:
            env.reset(0)
            obs = env.set_init_state(initial)
            state = env.get_sim_state
            ctrl = lambda: env.data.ctrl.copy()
            done = all(env.predicates.evaluate(goal) for goal in env.metadata["goals"])
        np.testing.assert_allclose(state(), initial, rtol=0, atol=1e-5 if physics_backend == "euler" else 1e-10)
        for index in range(len(actions) + 1):
            trajectory.append(state())
            observations.append({key: np.asarray(obs[key]) for key in (*VIEWS, *PROPRIO)})
            controls.append(ctrl())
            predicates.append(bool(done))
            if done or index == len(actions):
                break
            obs, _, done, _ = env.step(actions[index])
        passed = bool(done) == TASKS[folder.name][episode]
        np.savez_compressed(output, states=np.stack(trajectory), ctrl=np.stack(controls),
                            predicates=predicates, **{
                                key: np.stack([obs[key] for obs in observations])
                                for key in (*VIEWS, *PROPRIO)
                            })
        return dict(task=folder.name, episode=episode, steps=index, success=bool(done),
                    expected=TASKS[folder.name][episode], passed=passed,
                    physics_steps=None if backend == "reference" else env.physics.steps,
                    solver="robosuite.mujoco" if backend == "reference" else type(env.physics.core).__name__,
                    physics=None if backend == "reference" else env.physics.evidence())
    finally:
        env.close()


def compare(reference, candidate, output):
    rows = []
    for task in TASKS:
        for episode in range(2):
            file = f"{task}-{episode}.npz"
            with np.load(reference / file) as native, np.load(candidate / file) as actual:
                common = min(len(native["states"]), len(actual["states"]))
                deltas = {}
                first = {}
                for key in native.files:
                    delta = np.abs(native[key][:common].astype(float) - actual[key][:common])
                    delta = delta.reshape(common, -1).max(axis=1)
                    deltas[key] = float(delta.max())
                    changed = np.flatnonzero(delta > (1e-8 if key == "states" else 0))
                    first[key] = int(changed[0]) if changed.size else None
                rows.append(dict(task=task, episode=episode,
                                 reference_steps=len(native["states"]) - 1,
                                 candidate_steps=len(actual["states"]) - 1,
                                 max_abs_delta=deltas, first_difference=first))
    output.write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "candidate", "compare"])
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--physics-backend", choices=["mujoco", "euler"], default="mujoco")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.physics_backend == "euler" and args.backend != "candidate":
        parser.error("Euler is available on the candidate side")
    if args.backend == "compare":
        compare(*args.inputs, args.output)
        return
    (bundle,) = args.inputs
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in TASKS:
        for episode in range(2):
            path = args.output / f"{task}-{episode}.npz"
            rows.append(replay(args.backend, bundle.resolve() / task, episode, path, args.physics_backend))
            print(rows[-1], flush=True)
    (args.output / "report.json").write_text(json.dumps(rows, indent=2) + "\n")
    if any(not row["passed"] for row in rows):
        raise SystemExit(3 if args.physics_backend == "euler" else 1)


if __name__ == "__main__":
    main()
