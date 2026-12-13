"""Cache only the action sequence, initial state and MJCF of each public demo."""
import argparse
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
from huggingface_hub import HfFileSystem

REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
TASKS = ("open_the_middle_drawer_of_the_cabinet", "put_the_bowl_on_the_plate")
CACHE = Path(os.environ.get("ORCA_LIBERO_CACHE",
             Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache")) / "orca-libero-pilot"))


@contextmanager
def open_dataset(task, remote):
    local_root = os.environ.get("ORCA_LIBERO_DATASETS")
    if local_root:
        with h5py.File(Path(local_root) / f"{task}_demo.hdf5", "r") as file:
            yield file
        return
    with HfFileSystem().open(remote, "rb", block_size=131072) as stream, h5py.File(stream) as file:
        yield file


def prepare(task, episode):
    CACHE.mkdir(parents=True, exist_ok=True)
    target = CACHE / f"{task}-demo_{episode}.npz"
    if target.exists():
        return target
    remote = f"datasets/yifengzhu-hf/LIBERO-datasets@{REVISION}/libero_goal/{task}_demo.hdf5"
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
        partial = Path(tmp) / target.name
        with open_dataset(task, remote) as file:
            demo = file[f"data/demo_{episode}"]
            np.savez_compressed(partial, actions=demo["actions"][:], state=demo["states"][0],
                                xml=demo.attrs["model_file"], source=remote, episode=episode)
        partial.replace(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episode", type=int, default=1)
    args = parser.parse_args()
    for name in TASKS:
        print(prepare(name, args.episode), flush=True)
