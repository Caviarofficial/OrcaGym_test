"""Compare named state and task predicates across the two isolated runtimes."""

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from stage3.frames import Frame, SampleStamp, validate_frames
from stage3.inputs import read, write
from stage2.replay import PROPRIO, TASKS, VIEWS


def perturbations(meta, model, data, initial):
    """Exercise each goal around its relevant boundary using the same poses on both sides."""
    for index, (kind, target, *other) in enumerate(meta["goals"]):
        site = meta["sites"].get(target)
        obj = meta["objects"][site["parent"] if site else target]
        if kind in ("open", "close", "turnon"):
            names = site["joints"] if site else obj["joints"]
            for limit in obj["articulation"][f"default_{kind}_ranges"]:
                for delta in (-1e-5, 0, 1e-5):
                    state = initial.copy()
                    for name in names:
                        state[1 + model.joint(name).qposadr.item()] = limit + delta
                    yield f"{index}:{limit}:{delta}", state
            continue
        joints = [model.joint(name) for name in obj["joints"]]
        free = next((joint for joint in joints if joint.type.item() == 0), None)
        if free is None:
            raise ValueError(f"No free joint for {target}")
        support = other[0]
        if support in meta["sites"]:
            anchor = data.site(support).xpos.copy()
            size = meta["sites"][support]["size"]
            offsets = [(0, 0, 0), (0, 0, size[2]),
                       (size[0] - 1e-5, 0, size[2]), (size[0] + 1e-5, 0, size[2]),
                       (0, 0, size[2] + .11)]
        else:
            anchor = data.body(meta["objects"][support]["body"]).xpos.copy()
            offsets = [(0, 0, 0), (0, 0, .1), (.02999, 0, .01), (.03001, 0, .01)]
        start = 1 + free.qposadr.item()
        original = data.body(obj["body"]).xpos.copy()
        for i, offset in enumerate(offsets):
            state = initial.copy()
            state[start:start + 3] += anchor + offset - original
            yield f"{index}:pose:{i}", state


def predicates(resources, side):
    if side == "candidate":
        from stage2.candidate import CandidateEnv
    else:
        from stage2.evaluate import reference_env
    rows = read(resources / "stage3/trials.json")["trials"]
    report = {}
    for row in rows:
        folder = resources / row["bundle"]
        meta = read(folder / "task.json")
        with np.load(folder / "initial.npz") as bundle:
            initial = bundle["official"][row["initial_index"]]
            expected_fixtures = np.column_stack((bundle["body_pos"][0], bundle["body_quat"][0]))
        if side == "candidate":
            env = CandidateEnv(folder, camera_size=0)
            env.reset(0)
            env.set_init_state(initial)
            model, data = env.model, env.data
            restore = env.restore
            evaluate = env.predicates.evaluate
        else:
            env = reference_env(folder, camera_size=0)
            env.seed(row["environment_seed"])
            env.reset()
            env.set_init_state(initial)
            model, data = env.sim.model._model, env.sim.data._data

            def restore(state):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()

            evaluate = env.env._eval_predicate
        try:
            np.testing.assert_array_equal(env.get_sim_state(), initial)
            np.testing.assert_array_equal(np.column_stack((model.body_pos, model.body_quat)), expected_fixtures)
            with np.load(resources / row["traces"]["reference"]["path"]) as trace:
                states = trace["states"]
            samples = [("reset", initial), ("warmup", states[5]), ("last", states[-1])]
            samples.extend(perturbations(meta, model, data, initial))
            outcomes = {}
            for label, state in samples:
                restore(state)
                values = [bool(evaluate(goal)) for goal in meta["goals"]]
                outcomes[label] = dict(goals=values, success=all(values))
            report[f"{row['environment_seed']}:{row['task']}"] = outcomes
        finally:
            env.close()
    write(resources / f"stage3/predicates-{side}.json", report)
    return len(report), sum(len(value) for value in report.values())


def replay_reset_order(resources, rows, size):
    """Close a task, run the other task, then reconstruct the original task."""
    from stage2.candidate import CAMERAS, CandidateEnv

    previous = {}
    fresh = {}
    for task in (*TASKS, *TASKS):
        row = next(row for row in rows if row["task"] == task and row["initial_index"] == 0)
        env = CandidateEnv(resources / row["bundle"], camera_size=size)
        try:
            samples = []
            for index in (0, 1, 0):
                env.reset(0)
                official = env.initial["official"][index]
                obs = env.set_init_state(official)
                np.testing.assert_array_equal(env.get_sim_state(), official)
                state = hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()
                cameras = {name: env.data.camera(name).xmat.copy().tolist() for name in CAMERAS}
                pixels = {view: obs[view].copy() for view in VIEWS}
                samples.append((state, cameras, pixels))
            assert samples[0][:2] == samples[2][:2]
            for view in VIEWS:
                np.testing.assert_array_equal(samples[0][2][view], samples[2][2][view])
            if task in previous:
                sensor_delta = {}
                for current, baseline in zip(samples, previous[task], strict=True):
                    assert current[:2] == baseline[:2], task
                for view in VIEWS:
                    sensor_delta[view] = max(int(np.abs(a[2][view].astype(np.int16) - b[2][view]).max())
                                             for a, b in zip(samples, previous[task], strict=True))
                    if sensor_delta[view] > 1:
                        raise ValueError(f"{task}: reopened camera pixels differ by {sensor_delta}")
                fresh[task] = dict(state_pose_exact=True, max_rgb_delta=sensor_delta)
            else:
                previous[task] = samples
        finally:
            env.close()
    return fresh


def frames_and_layouts(resources):
    from stage2.candidate import CAMERAS, CandidateEnv
    import mujoco
    from tempfile import TemporaryDirectory

    target = resources / "stage3"
    rows = read(target / "trials.json")["trials"]
    data = {}
    size = 256
    catalog_checks = {}
    for package in sorted((target / "assets/catalog").glob("*.zip")):
        with TemporaryDirectory() as folder:
            with ZipFile(package) as archive:
                archive.extractall(folder)
            model = mujoco.MjModel.from_xml_path(str(Path(folder) / (package.stem + ".xml")))
            before, instance = mujoco.MjData(model), mujoco.MjData(model)
            mujoco.mj_forward(model, before)
            mujoco.mj_forward(model, instance)
            if package.stem == "cabinet":
                middle = next(model.joint(index) for index in range(model.njnt)
                              if "middle_level" in model.joint(index).name)
                instance.qpos[middle.qposadr.item()] = -.15
                mujoco.mj_forward(model, instance)
                assert before.joint(middle.name).qpos.item() == 0
                assert instance.joint(middle.name).qpos.item() == -.15
            catalog_checks[package.stem] = dict(joints=model.njnt, geometries=model.ngeom)

    for task in TASKS:
        row = next(row for row in rows if row["task"] == task)
        with TemporaryDirectory() as folder:
            with ZipFile(target / "assets" / (task + ".zip")) as archive:
                archive.extractall(folder)
            loaded = [mujoco.MjModel.from_xml_path(str(Path(folder) / "scene.xml")) for _ in range(2)]
            for key in ("body_pos", "body_quat", "cam_pos", "cam_quat"):
                np.testing.assert_array_equal(getattr(loaded[0], key), getattr(loaded[1], key))
        env = CandidateEnv(resources / row["bundle"], camera_size=size)
        try:
            checks = []
            for initial_index in (0, 1, 0):
                env.reset(0)
                obs = env.set_init_state(env.initial["official"][initial_index])
                np.testing.assert_array_equal(env.get_sim_state(), env.initial["official"][initial_index])
                # Calibrate the adapter against raw pixels and the camera's world transform.
                snapshot = {}
                for camera, key in zip(CAMERAS, VIEWS):
                    renderer = env.renderer
                    renderer.renderer.update_scene(env.data, camera=camera, scene_option=renderer.options)
                    raw = renderer.renderer.render()
                    np.testing.assert_array_equal(obs[key], raw[::-1])
                    if np.array_equal(raw, raw[::-1]):
                        raise ValueError(f"Camera orientation probe is symmetric: {camera}")
                    snapshot[camera] = dict(position=env.data.camera(camera).xpos.tolist(),
                                            rotation=env.data.camera(camera).xmat.tolist(),
                                            fovy=float(env.model.camera(camera).fovy.item()),
                                            width=size, height=size, color="RGB uint8")
                checks.append((env.get_sim_state().copy(), [obs[key].copy() for key in VIEWS]))
            np.testing.assert_array_equal(checks[0][0], checks[-1][0])
            for left, right in zip(checks[0][1], checks[-1][1]):
                np.testing.assert_array_equal(left, right)
            if task == "put_the_bowl_on_the_plate":
                bowl = env.metadata["objects"]["akita_black_bowl_1"]
                state = env.get_sim_state()
                body_xyz = env.data.body(bowl["body"]).xpos.copy()
                geom = bowl["contact_geoms"][0]
                geom_xyz = env.data.geom(geom).xpos.copy()
                offset = np.array([.024, -.011, .005])
                address = 1 + env.model.joint(bowl["joints"][-1]).qposadr.item()
                state[address:address + 3] += offset
                env.restore(state)
                np.testing.assert_allclose(env.data.geom(geom).xpos - geom_xyz, offset, atol=1e-12)
                np.testing.assert_allclose(env.predicates.position("akita_black_bowl_1") - body_xyz,
                                           offset, atol=1e-12)

            # Save fixed states plus camera poses and pixels for the next renderer.
            with np.load(resources / row["traces"]["reference"]["path"]) as trace:
                states = trace["states"]
            selected = sorted({0, 5, len(states) // 2, len(states) - 1})
            rgb = {key: [] for key in VIEWS}
            camera_poses = []
            proprioception = {key: [] for key in PROPRIO}
            for index in selected:
                current = env.set_init_state(states[index])
                for key in VIEWS:
                    rgb[key].append(current[key])
                for key in PROPRIO:
                    proprioception[key].append(current[key])
                camera_poses.append([np.r_[env.data.camera(camera).xpos, env.data.camera(camera).xmat]
                                     for camera in CAMERAS])
            fixtures = np.column_stack((env.model.body_pos, env.model.body_quat))
            capture_path = target / "render-calibration" / f"{task}.npz"
            capture_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(capture_path, trace_indices=selected,
                                camera_world_poses=camera_poses, states=states[selected],
                                fixtures=fixtures, **rgb, **proprioception)
            env.reset(0)
            env.set_init_state(env.initial["official"][0])
            wrist = np.copy(env.data.camera(CAMERAS[1]).xmat)
            samples = []
            for _ in range(3):
                moved, _, _, info = env.step([0, 0, 0, .4, 0, 0, 0])
                samples.append(info)
            if np.array_equal(wrist, env.data.camera(CAMERAS[1]).xmat) or np.array_equal(
                    checks[-1][1][1], moved[VIEWS[1]]):
                raise ValueError("Wrist camera did not move")
            data[task] = dict(reopened_mjcf=True, camera_calibration=snapshot, samples=samples,
                              renderer=env.renderer.source)
        finally:
            env.close()
    stamp = SampleStamp("test-scene", 1, 25, 5, .05)
    pixels = np.zeros((size, size, 3), dtype=np.uint8)
    valid = [Frame(name, stamp, pixels) for name in CAMERAS]
    validate_frames(valid, CAMERAS, stamp, size)
    injections = dict(
        missing=valid[:1], duplicate=[valid[0]] * 2,
        stale=[valid[0], replace(valid[1], stamp=replace(stamp, substep=24))],
        previous_reset=[valid[0], replace(valid[1], stamp=replace(stamp, reset=0))],
        wrong_time=[valid[0], replace(valid[1], stamp=replace(stamp, time=.048))],
        wrong_sequence=[valid[0], replace(valid[1], stamp=replace(stamp, sequence=4))],
        wrong_world=[valid[0], replace(valid[1], stamp=replace(stamp, world="other-scene"))],
        wrong_format=[valid[0], replace(valid[1], rgb=pixels.astype(float))],
    )
    for failure, frames in injections.items():
        try:
            validate_frames(frames, CAMERAS, stamp, size)
        except ValueError as exc:
            injections[failure] = str(exc)
        else:
            raise ValueError(f"Frame validator accepted {failure}")
    write(target / "frames-and-layouts.json", dict(tasks=data, packages=catalog_checks, rejected=injections,
                                                              cross_task_reset=replay_reset_order(resources, rows, size)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("resources", type=Path)
    parser.add_argument("check", choices=("candidate", "reference", "compare", "frames"))
    args = parser.parse_args()
    if args.check == "compare":
        target = args.resources / "stage3"
        native = read(target / "predicates-reference.json")
        actual = read(target / "predicates-candidate.json")
        if native != actual:
            differences = [name for name in native if native[name] != actual.get(name)]
            raise ValueError(f"Predicate results differ: {differences}")
        samples = [sample for case in native.values() for sample in case.values()]
        partial = sum(len(row["goals"]) > 1 and any(row["goals"]) and not row["success"]
                      for row in samples)
        summary = dict(trials=len(native), comparisons=len(samples), partial_composite=partial)
        if summary["trials"] != 80 or not partial:
            raise ValueError(f"Incomplete task verification: {summary}")
        write(target / "predicates-paired.json", summary)
        print(summary)
    elif args.check == "frames":
        frames_and_layouts(args.resources)
    else:
        print(predicates(args.resources, args.check))
