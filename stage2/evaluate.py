"""Run the pinned LIBERO single-environment evaluation protocol with a frozen policy."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from stage2.replay import PROPRIO, VIEWS


class FrozenPolicy:
    def __init__(self, python, checkpoint, backbone, *, env=None):
        self.process = subprocess.Popen(
            [str(python), "-m", "stage2.policy_worker", str(checkpoint), "--backbone", str(backbone)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
        )
        if self.process.stdout.readline() != b"ready\n":
            self.close()
            raise RuntimeError("Policy did not report ready")

    def reset(self, seed, language):
        self.process.stdin.write(f"reset {seed} {language}\n".encode())

    def action(self, obs):
        self.process.stdin.write(b"step\n")
        state = np.concatenate([np.asarray(obs[key]).reshape(-1) for key in PROPRIO])
        self.process.stdin.write(state.astype("<f8").tobytes())
        for key in VIEWS:
            frame = obs[key]
            if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Unexpected policy frame {key}: {frame.shape}, {frame.dtype}")
            self.process.stdin.write(frame.tobytes())
        self.process.stdin.flush()
        raw = self.process.stdout.read(7 * 4)
        if len(raw) != 7 * 4:
            raise RuntimeError("Policy did not return seven action values")
        return np.frombuffer(raw, dtype="<f4")

    def close(self):
        self.process.stdin.close()
        self.process.wait()
        self.process.stdout.close()


def reference_env(folder, camera_size=256):
    import bridge  # Sets configuration and path for the pinned LIBERO source.
    from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv

    factory = OffScreenRenderEnv if camera_size else ControlEnv
    env = factory(bddl_file_name=str(folder / "task.bddl"),
                             camera_heights=max(1, camera_size), camera_widths=max(1, camera_size),
                             use_camera_obs=bool(camera_size), has_offscreen_renderer=bool(camera_size))
    return env


def candidate_env(folder, camera_size=256, backend="mujoco"):
    from stage2.candidate import CandidateEnv

    return CandidateEnv(folder, camera_size=camera_size, backend=backend)


def evaluate(args, policy, manifest, completed):
    for task in args.task or manifest["tasks"]:
        folder = args.bundle / task
        metadata = json.loads((folder / "task.json").read_text())
        with np.load(folder / "initial.npz", allow_pickle=False) as arrays:
            official = arrays["official"]
        if args.trials > metadata["reset_trials"]:
            raise ValueError(f"{task} has only {metadata['reset_trials']} exported resets")
        if args.backend == "reference":
            env = reference_env(folder)
            env.seed(metadata["seed"])
        else:
            env = candidate_env(folder, backend=args.physics_backend)
        try:
            for trial in range(args.trials):
                env.reset()
                if (task, trial) in completed:
                    continue
                policy.reset(args.policy_seed + trial, metadata["language"])
                index = (args.initial_offset + trial) % len(official)
                obs = env.set_init_state(official[index])
                states = [env.get_sim_state().copy()]
                actions, rewards, dones, frames = [], [], [], []
                render_steps, predicate_steps = [], []
                for action in np.zeros((5, 7)):
                    obs, _, _, _ = env.step(action)
                    states.append(env.get_sim_state().copy())
                for step in range(1, args.max_steps + 1):
                    frames.append([hashlib.sha256(obs[key].tobytes()).hexdigest() for key in VIEWS])
                    action = policy.action(obs)
                    obs, reward, done, info = env.step(action)
                    if args.backend == "candidate":
                        render_steps.append(info["sample_substep"])
                        predicate_steps.append(info["predicate_substep"])
                    actions.append(action)
                    rewards.append(reward)
                    dones.append(bool(done))
                    states.append(env.get_sim_state().copy())
                    if done:
                        break
                trace = args.output / f"{task}-{trial:03d}.npz"
                np.savez_compressed(trace, states=states, actions=actions, rewards=rewards, dones=dones,
                                    input_frame_sha256=frames, sample_substeps=render_steps,
                                    predicate_substeps=predicate_steps, **{key: obs[key] for key in VIEWS})
                result = dict(task=task, trial=trial, initial_index=index, policy_seed=args.policy_seed + trial,
                              success=dones[-1], steps=step, first_success=step if dones[-1] else None,
                              trace=trace.name)
                if args.backend == "candidate":
                    if env.physics.steps != env.control_steps * (step + 5):
                        raise RuntimeError(f"Unexpected physics step count for {task}, trial {trial}")
                    result.update(solver=type(env.physics.core).__name__,
                                  physics_steps=env.physics.steps, physics=env.physics.evidence(),
                                  renderer=env.renderer.source,
                                  controller=type(env.controller).__qualname__)
                yield result
        except Exception as exc:
            raise RuntimeError(f"Evaluation failed for {task} (environment seed {metadata['seed']})") from exc
        finally:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "candidate"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy-python", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--backbone", type=Path, required=True)
    parser.add_argument("--physics-backend", choices=["mujoco", "euler"], default="mujoco")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--initial-offset", type=int, default=0)
    parser.add_argument("--task", action="append")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.trials < 1 or args.max_steps < 1 or args.initial_offset < 0:
        parser.error("trials and max-steps must be positive and initial-offset nonnegative")
    if args.physics_backend == "euler":
        if args.backend != "candidate":
            parser.error("Euler is available on the candidate side")
        from stage2.physics import require_euler
        require_euler()
    args.bundle = args.bundle.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)


def run(args):
    manifest_path = args.bundle / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if args.task and (len(set(args.task)) != len(args.task)
                      or not set(args.task).issubset(manifest["tasks"])):
        raise ValueError("tasks must be unique entries in the bundle manifest")
    record = dict(backend=args.backend, max_steps=args.max_steps, trials=args.trials, parallelism=1,
                  warmup_steps=5, tasks=args.task or manifest["tasks"],
                  bundle_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
                  results=[])
    with (args.checkpoint / "model.safetensors").open("rb") as file:
        record["checkpoint_sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    record["policy_config_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.checkpoint.glob("*.json"))
    }
    if args.physics_backend == "euler":
        record["physics_backend"] = "euler"
    record["policy_seed"] = args.policy_seed
    if args.initial_offset:
        record["initial_offset"] = args.initial_offset
    record["backbone"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(args.backbone.glob("*.json"))
    }
    report = args.output / "report.json"
    if report.exists():
        if not args.resume:
            raise ValueError("an evaluation already exists here; select a new directory or use --resume")
        previous = json.loads(report.read_text())
        previous_results = previous.pop("results")
        if previous != {key: value for key, value in record.items() if key != "results"}:
            raise ValueError("the previous run used a different configuration")
        for row in previous_results:
            if not (args.output / row["trace"]).is_file():
                raise ValueError(f"missing recorded trace {row['trace']}")
        record["results"] = previous_results
    completed = {(row["task"], row["trial"]) for row in record["results"]}
    if len(completed) == len(record["tasks"]) * args.trials:
        return
    policy = FrozenPolicy(args.policy_python, args.checkpoint, args.backbone)
    try:
        for result in evaluate(args, policy, manifest, completed):
            print(json.dumps(result), flush=True)
            record["results"].append(result)
            temporary = report.with_suffix(".tmp")
            temporary.write_text(json.dumps(record, indent=2) + "\n")
            temporary.replace(report)
    finally:
        policy.close()


if __name__ == "__main__":
    main()
