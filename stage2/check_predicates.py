"""Exercise the two pilot task predicate boundaries with identical simulator states."""

import argparse
import json
from pathlib import Path

import numpy as np

from stage2.replay import TASKS


def check(bundle, traces, backend):
    output = {}
    for task in TASKS:
        folder = bundle / task
        with np.load(traces / f"{task}-1.npz", allow_pickle=False) as trace:
            states = trace["states"]
        meta = json.loads((folder / "task.json").read_text())
        if backend == "reference":
            from bridge import make_env
            env = make_env(task, "native", cameras=False, bddl_file=folder / "task.bddl")
            env.reset_from_xml_string((folder / "demo_1.xml").read_text()
                                      .replace('file="../assets/', f'file="{bundle}/assets/'))
            model = env.sim.model._model

            def evaluate(state):
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                return bool(env._check_success())

            def contact(left, right):
                return bool(env.check_contact(env.get_object(left), env.get_object(right)))
        else:
            from stage2.candidate import CandidateEnv
            env = CandidateEnv(folder, demo=1, camera_size=0)
            model = env.model
            contact = env.predicates.contact

            def evaluate(state):
                env.restore(state)
                return all(env.predicates.evaluate(goal) for goal in meta["goals"])
        try:
            result = {"initial": evaluate(states[0]), "demonstrated": evaluate(states[-1])}
            if task.startswith("open_"):
                site = meta["sites"][meta["goals"][0][1]]
                limits = meta["objects"][site["parent"]]["articulation"]["default_open_ranges"]
                address = model.joint(site["joints"][0]).qposadr.item() + 1
                state = states[-1].copy()
                state[address] = max(limits)
                result["at_threshold"] = evaluate(state)
                state[address] = np.nextafter(max(limits), -np.inf)
                result["past_threshold"] = evaluate(state)
                expected = {"initial": False, "demonstrated": True,
                            "at_threshold": False, "past_threshold": True}
            else:
                _, bowl_name, plate_name = meta["goals"][0]
                bowl = meta["objects"][bowl_name]
                address = model.joint(bowl["joints"][-1]).qposadr.item() + 1
                state = states[-1].copy()
                state[address + 2] += 0.08
                result["above_without_contact"] = evaluate(state)
                result["raised_contact"] = contact(bowl_name, plate_name)
                state = states[-1].copy()
                state[address] += 0.045
                result["laterally_offset"] = evaluate(state)
                result["offset_contact"] = contact(bowl_name, plate_name)
                expected = {"initial": False, "demonstrated": True,
                            "above_without_contact": False, "raised_contact": False,
                            "laterally_offset": False, "offset_contact": True}
            if result != expected:
                raise ValueError(f"{task}: observed {result}, expected {expected}")
            output[task] = result
        finally:
            env.close()
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=["reference", "candidate"])
    parser.add_argument("bundle", type=Path)
    parser.add_argument("traces", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = check(args.bundle.resolve(), args.traces, args.backend)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
