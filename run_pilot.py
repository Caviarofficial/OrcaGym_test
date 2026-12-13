import argparse
import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
from PIL import Image

from bridge import CACHE, COMMIT, CORE_BACKENDS, EulerRuntimeUnavailable, localize_scene, make_env
from prepare_demos import TASKS, REVISION
from scene_bundle import replay_inputs


def replay(task, backend, episode, output, cameras, bundle=None):
    bddl = None
    if bundle is None:
        with np.load(CACHE / f"{task}-demo_{episode}.npz") as demo:
            state, actions = demo["state"], demo["actions"]
            xml = localize_scene(str(demo["xml"]))
    else:
        state, actions, xml = replay_inputs(bundle, task, episode)
        bddl = bundle / f"{task}.bddl"
    env = make_env(task, backend, cameras, scene_xml=xml, bddl_file=bddl)
    try:
        if backend in CORE_BACKENDS:
            env.reset()
        else:
            env.reset_from_xml_string(xml)
        if backend == "orca":
            obs = env.set_init_state(state)
        else:
            env.sim.set_state_from_flattened(state)
            env.sim.forward()
            env._post_process()
            obs = env._get_observations(force_update=True)
        actual_state = env.sim.get_state()
        np.testing.assert_allclose(actual_state.qpos, state[1:1 + env.sim.model.nq], rtol=0, atol=1e-5)
        np.testing.assert_allclose(actual_state.qvel, state[1 + env.sim.model.nq:], rtol=0, atol=1e-5)
        start_time = env.sim.data.time
        if env._check_success():
            raise RuntimeError("Initial state already satisfies the goal")
        trajectory = [env.sim.data.qpos.copy()]
        frames = []
        def capture():
            if cameras and backend != "native":
                views = [np.flipud(obs[n]) for n in ("agentview_image", "robot0_eye_in_hand_image")]
                frames.append(Image.fromarray(np.concatenate(views, axis=1)))
        capture()
        for step, action in enumerate(actions, 1):
            obs, reward, done, _ = env.step(action)
            trajectory.append(env.sim.data.qpos.copy())
            if step % 3 == 0 or done:
                capture()
            if done:
                break
        success = bool(env._check_success())
        if frames:
            frames[0].save(output / f"{task}.gif", save_all=True, append_images=frames[1:],
                           duration=150, loop=0)
        result = dict(task=task, backend=backend, episode=episode, steps=step,
                      initial_success=False, success=success, reward=float(reward),
                      elapsed_sim_seconds=float(env.sim.data.time - start_time),
                      action_dim=env.action_dim)
        if cameras:
            result["camera_shapes"] = {k: list(obs[k].shape) for k in
                                        ("agentview_image", "robot0_eye_in_hand_image")}
        if backend != "native":
            result["orca_physics_steps"] = env.sim.physics_steps
            if env.sim.physics_steps != step * round(env.control_timestep / env.model_timestep):
                raise RuntimeError("Unexpected number of OrcaGym physics steps")
            np.testing.assert_allclose(result["elapsed_sim_seconds"], step * env.control_timestep,
                                       rtol=1e-3, atol=1e-4)
        if backend == "orca":
            np.testing.assert_array_equal(env.sim.backend.data.qpos, env.sim.data.qpos)
        if backend in CORE_BACKENDS:
            result["solver_core"] = type(env.sim.core).__name__
        if not np.isfinite(trajectory).all():
            raise ValueError("Non-finite simulation trajectory")
        return result, np.asarray(trajectory)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--episode", type=int, default=1)
    parser.add_argument("--backend", choices=("orca", *CORE_BACKENDS), default="orca")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bundle", type=Path, help="Load the recorded scenes and actions from an unpacked bundle")
    parser.add_argument("--no-cameras", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        base = Path(__file__).parent / "results"
        if args.backend in CORE_BACKENDS:
            base = base / args.backend
        args.output = base / f"demo_{args.episode}"
    args.output.mkdir(exist_ok=True, parents=True)
    report = dict(versions={p: version(p) for p in ("orca-gym", "mujoco", "robosuite")},
                  libero_revision=COMMIT, dataset_revision=REVISION, backend=args.backend, tasks=[])
    for task in args.task or TASKS:
        native, baseline = replay(task, "native", args.episode, args.output, not args.no_cameras, args.bundle)
        try:
            orca, actual = replay(task, args.backend, args.episode, args.output, not args.no_cameras, args.bundle)
        except EulerRuntimeUnavailable as exc:
            report["tasks"].append(dict(native=native, orca=dict(task=task, backend=args.backend,
                                        success=None, status="runtime_unavailable", error=str(exc),
                                        cause=str(exc.__cause__), orca_physics_steps=0)))
            continue
        common = min(len(baseline), len(actual))
        error = float(np.max(np.abs(baseline[:common] - actual[:common])))
        report["tasks"].append(dict(native=native, orca=orca, max_abs_qpos_error=error,
                                    aligned_control_steps=common - 1))
    report["passed"] = all(
        t["native"]["success"] and t["orca"]["success"] and
        (args.backend == "euler" or
         (t["native"]["steps"] == t["orca"]["steps"] and t["max_abs_qpos_error"] < 1e-8))
        for t in report["tasks"]
    )
    dest = args.output / "replay.json"
    dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(dest, flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
