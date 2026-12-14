"""Verify a handoff against its per-file SHA-256 inventory using only Python."""
import hashlib
import json
from pathlib import Path


def verify(root):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["files"].items():
        path = (root / name).resolve(strict=True)
        if not path.is_relative_to(root) or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"Size or path mismatch: {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
    print(f'Verified {len(manifest["files"])} files.', flush=True)


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
