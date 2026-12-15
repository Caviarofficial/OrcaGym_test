"""Import local USD candidates through the OrcaLab editor's runtime asset service."""

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path

import orcalab
from orcalab.cli_options import CliOptions
from orcalab.config_service import ConfigService
from orcalab.local_scene import LocalScene
from orcalab.remote_scene import RemoteScene
from orcalab.runtime_asset.import_service import RuntimeAssetImportService
from orcalab.runtime_asset.metadata_service import RuntimeAssetMetadataService


async def run(workspace, files, namespace, output):
    config = ConfigService()
    config.init_config(Path(orcalab.__file__).parent, workspace, CliOptions())
    remote = RemoteScene(config, LocalScene())
    await remote.init_grpc()
    service = RuntimeAssetImportService(remote, RuntimeAssetMetadataService())
    output.mkdir(parents=True, exist_ok=True)
    failures = []
    for source in files:
        result = await service.import_usd(str(source.resolve(strict=True)),
                                          name_space=f"{namespace}_{source.stem}",
                                          filter_guide_purpose=True)
        listed = await remote.get_actor_assets()
        payload = dataclasses.asdict(result)
        payload["engine_registered_paths"] = [
            path for path in listed if f"/{namespace}_{source.stem}/" in path
        ]
        (output / f"{source.stem}.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
        print(source.name, result.state, len(result.entries), flush=True)
        if result.state.name != "SUCCEEDED":
            failures.append(source.name)
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--namespace", default="libero_stage3")
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    failed = asyncio.run(run(args.workspace.resolve(), args.files, args.namespace, args.output.resolve()))
    if failed:
        raise SystemExit("Import failed: " + ", ".join(failed))
