"""Apply the wrist attachment through the running OrcaLab editor service."""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np
import orcalab
from orcalab.actor import AssetActor
from orcalab.cli_options import CliOptions
from orcalab.config_service import ConfigService
from orcalab.entity_path import EntityPath, NameWithIndex
from orcalab.entity_info import EntityInfo
from orcalab.local_scene import LocalScene
from orcalab.path import Path as ActorPath
from orcalab.remote_scene import RemoteScene
from orcalab.transform import Transform


def entity_tree(node):
    path = node["entity_path"].removeprefix("/<root>").strip("/")
    segments = []
    for part in path.split("/") if path else []:
        name, _, index = part.rpartition(":")
        if not name:
            name, index = part, "0"
        segments.append(NameWithIndex(name, int(index)))
    entity = EntityInfo(node["entity_id"], node["name"], EntityPath(segments),
                        [entity_tree(child) for child in node["children"]])
    for child in entity.children:
        child.parent = entity
    return entity


async def run(workspace, layout, hierarchy, undo):
    config = ConfigService()
    config.init_config(Path(orcalab.__file__).parent, workspace, CliOptions())
    scene = LocalScene()
    editor = RemoteScene(config, scene)
    await editor.init_grpc()
    arm = next(actor for actor in json.loads(layout.read_text())["actors"] if actor["name"] == "robot0_base")
    wrist = next(actor for actor in arm["children"] if actor["name"] == "robot0_eye_in_hand")
    root = ActorPath("/robot0_eye_in_hand")
    mounted = ActorPath(wrist["path"])
    if undo:
        await editor.move_actor_batch([mounted], [ActorPath("/")], [None])
    else:
        robot = ActorPath("/robot0_base")
        scene.add_actor(AssetActor("robot0_base", arm["asset_path"]), ActorPath("/"))
        scene.set_entity_root(robot, entity_tree(json.loads(hierarchy.read_text())))
        target = EntityPath([NameWithIndex(**segment) for segment in wrist["mount_entity_path"]])
        await editor.move_actor_batch([root], [ActorPath("/robot0_base")], [target])
        pose = wrist["transform"]
        await editor.set_actor_transform_batch(
            [mounted], [Transform(np.array(pose["position"]), np.array(pose["rotation"]), 1.0)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("hierarchy", type=Path)
    parser.add_argument("--undo", action="store_true")
    args = parser.parse_args()
    asyncio.run(run(args.workspace.resolve(), args.layout.resolve(), args.hierarchy.resolve(), args.undo))
