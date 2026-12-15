"""Exercise the engine boundary used by the LIBERO evaluator, with auditable failure."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np

from stage2.runtime_audit import audit_runtime


def probe(folder, backend, index, camera_size, service_pids):
    row = dict(task=folder.name, requested_backend=backend, initial_index=index,
               stage="import", confirmed_physics_steps=0, acceptance_passed=False)
    env = None
    try:
        from stage2.candidate import CAMERAS, CandidateEnv
        from stage2.physics import require_euler

        if backend == "euler":
            require_euler()
        row["stage"] = "load_scene"
        env = CandidateEnv(folder, camera_size=camera_size, backend=backend)
        row["stage"] = "restore_initial_state"
        env.reset(0)
        state = env.initial["official"][index]
        env.set_init_state(state)
        np.testing.assert_allclose(env.get_sim_state(), state, rtol=0, atol=1e-5)
        row["fixture_and_joint_map_checked"] = True
        physics = env.physics
        row["stage"] = "single_physics_step"
        before = float(physics.data.time)
        physics.step(np.zeros(env.model.nu))
        elapsed = float(physics.data.time) - before
        np.testing.assert_allclose(elapsed, physics.opt.timestep, rtol=0, atol=1e-5)
        row.update(confirmed_physics_steps=physics.steps, single_step_sim_seconds=elapsed)
        # Reset the diagnostic step so the policy control sees a normal benchmark initial state.
        env.reset(0)
        env.set_init_state(state)
        row["stage"] = "control_step_and_observations"
        obs, _, _, info = env.step(np.zeros(env.action_dim))
        if env.physics.steps != env.control_steps:
            raise RuntimeError("Wrong number of physics substeps for a policy action")
        np.testing.assert_allclose(env.get_sim_state()[0] - state[0], 0.05, atol=1e-4, rtol=0)
        row["control"] = env.physics.evidence()
        row["predicates"] = info["predicates"]
        row["contacts"] = int(env.data.ncon)
        row["camera_frames"] = {
            name: dict(shape=list(obs[f"{name}_image"].shape),
                       dtype=str(obs[f"{name}_image"].dtype),
                       sha256=hashlib.sha256(obs[f"{name}_image"].tobytes()).hexdigest())
            for name in CAMERAS if camera_size
        }
        for frame in row["camera_frames"].values():
            if frame["shape"] != [camera_size, camera_size, 3] or frame["dtype"] != "uint8":
                raise ValueError("Unexpected camera contract")
        row["stage"] = "device_evidence"
        if backend == "euler":
            device = row["control"]["reported_device"]
            if not device or not device.lower().startswith("cuda"):
                raise RuntimeError(f"Euler did not report an observed CUDA device: {device!r}")
        row.update(stage="completed", acceptance_passed=True)
    except Exception as exc:
        row.update(error_type=type(exc).__name__, error=str(exc))
    finally:
        row["runtime_audit"] = audit_runtime(service_pids)
        if env:
            env.close()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--task", action="append", required=True)
    parser.add_argument("--backend", choices=("mujoco", "euler"), default="euler")
    parser.add_argument("--initial-index", type=int, default=0)
    parser.add_argument("--camera-size", type=int, default=128)
    parser.add_argument("--service-pid", type=int, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.initial_index < 0 or args.camera_size < 0 or any(pid <= 0 for pid in args.service_pid):
        parser.error("Initial index and camera size must be nonnegative; service PIDs must be positive")
    manifest = json.loads((args.bundle / "manifest.json").read_text())
    if not set(args.task).issubset(manifest["tasks"]):
        parser.error("Every requested task must belong to the bundle")
    rows = [probe(args.bundle / task, args.backend, args.initial_index, args.camera_size, args.service_pid)
            for task in args.task]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(orca_gym=version("orca-gym"), tasks=rows), indent=2) + "\n")
    print(args.output)
    raise SystemExit(not all(row["acceptance_passed"] for row in rows))


if __name__ == "__main__":
    main()
