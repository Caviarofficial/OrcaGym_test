"""Collect MuJoCo evidence from the active interpreter and explicitly listed services."""

from importlib.metadata import distribution, distributions, PackageNotFoundError
import os
from pathlib import Path
import sys


def audit_runtime(service_pids=()):
    try:
        orca_requires = distribution("orca-gym").requires or []
    except PackageNotFoundError:
        orca_requires = []
    packages = sorted({d.metadata["Name"] for d in distributions()
                       if "mujoco" in (d.metadata["Name"] or "").lower()})
    processes = []
    for pid in dict.fromkeys((os.getpid(), *service_pids)):
        try:
            lines = (Path("/proc") / str(pid) / "maps").read_text().splitlines()
        except OSError as exc:
            processes.append(dict(pid=pid, error=str(exc)))
            continue
        paths = {line.split(maxsplit=5)[-1] for line in lines if len(line.split(maxsplit=5)) == 6}
        processes.append(dict(pid=pid, mapped_mujoco=sorted(
            path for path in paths if path.startswith("/") and "mujoco" in path.lower()
        )))
    loaded = sorted(name for name in sys.modules if name == "mujoco" or name.startswith("mujoco."))
    return dict(
        executable=sys.executable, installed_mujoco_distributions=packages,
        orca_requirements_with_mujoco=[requirement for requirement in orca_requires
                                      if "mujoco" in requirement.lower()],
        imported_mujoco_modules=loaded, process_maps=processes,
        scope="current interpreter and explicitly listed local PIDs",
        all_process_maps_readable=all("error" not in process for process in processes),
        mujoco_observed=bool(packages or loaded or any(p.get("mapped_mujoco") for p in processes)),
    )


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", action="append", type=int, default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-clean", action="store_true")
    args = parser.parse_args()
    if any(pid <= 0 for pid in args.pid):
        parser.error("Process IDs must be positive")
    result = audit_runtime(args.pid)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if args.require_clean and (result["mujoco_observed"] or not result["all_process_maps_readable"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
