#!/usr/bin/env python3
"""Verify the publication inventory without modifying historical records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "manifests/release_files.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def inventory(root=ROOT):
    """Return validated publication paths and their expected bytes."""
    root = Path(root).resolve()
    return _inventory(root, (root / MANIFEST).read_bytes())


def _inventory(root, manifest_bytes):
    data = json.loads(manifest_bytes.decode("utf-8"))
    require(data.get("schema_version") == 1, "Unsupported release inventory schema")
    require(isinstance(data.get("files"), list) and data["files"], "Empty release inventory")
    entries = {}
    for entry in data["files"]:
        require(isinstance(entry, dict), "Invalid release entry")
        name = entry.get("path")
        require(isinstance(name, str) and name, "Missing publication path")
        relative = PurePosixPath(name)
        require(not relative.is_absolute() and relative.as_posix() == name,
                "Publication paths must be normalized relative POSIX paths: " + name)
        require(all(part not in ("", ".", "..", ".git") for part in relative.parts)
                and "\\" not in name and ":" not in name,
                "Invalid publication path: " + name)
        require(name != MANIFEST and name not in entries, "Duplicate or self-referential publication entry: " + name)
        require(isinstance(entry.get("size_bytes"), int) and not isinstance(entry["size_bytes"], bool)
                and entry["size_bytes"] >= 0, "Invalid publication size: " + name)
        require(isinstance(entry.get("sha256"), str)
                and re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is not None,
                "Invalid publication digest: " + name)
        path = root / name
        require(path.resolve().is_relative_to(root) and not path.is_symlink(),
                "Publication entry escapes the checkout or is a symbolic link: " + name)
        entries[name] = entry
    return entries


def snapshot(root=ROOT):
    root = Path(root).resolve()
    names = [*inventory(root), MANIFEST]
    return {name: {"size_bytes": (root / name).stat().st_size,
                   "sha256": sha256(root / name)} for name in sorted(names)}


def verify(root=ROOT):
    root = Path(root).resolve()
    return verify_and_snapshot(root)[0]


def verify_and_snapshot(root=ROOT):
    root = Path(root).resolve()
    manifest_bytes = (root / MANIFEST).read_bytes()
    entries = _inventory(root, manifest_bytes)
    measured = {MANIFEST: {"size_bytes": len(manifest_bytes),
                           "sha256": hashlib.sha256(manifest_bytes).hexdigest()}}
    failures = []
    total_bytes = 0
    for name, entry in entries.items():
        path = root / name
        if not path.is_file():
            failures.append("missing: " + name)
            continue
        size = path.stat().st_size
        total_bytes += size
        digest = sha256(path) if size == entry["size_bytes"] else None
        measured[name] = {"size_bytes": size, "sha256": digest}
        if size != entry["size_bytes"] or digest != entry["sha256"]:
            failures.append("changed: " + name)
    require(not failures, "Publication inventory mismatch:\n" + "\n".join(failures))

    # Git checkouts must describe every tracked file. A source archive has no
    # Git metadata and can still verify every file declared by the inventory.
    checked_tracked_inventory = False
    if (root / ".git").exists():
        result = subprocess.run(["git", "-C", str(root), "ls-files", "-z"],
                                check=True, capture_output=True)
        tracked = set(result.stdout.decode("utf-8").split("\0")) - {""}
        if tracked:
            declared = set(entries) | {MANIFEST}
            require(tracked == declared,
                    "Tracked inventory differs; undeclared=" + repr(sorted(tracked - declared))
                    + "; untracked=" + repr(sorted(declared - tracked)))
            checked_tracked_inventory = True
    return {"passed": True, "schema_version": 1, "files_verified": len(entries),
            "size_bytes_verified": total_bytes, "manifest_sha256": measured[MANIFEST]["sha256"],
            "tracked_inventory_verified": checked_tracked_inventory,
            "scope": "Current publication bytes; original scientific locks are not rewritten"}, measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.root), indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(json.dumps({"passed": False, "error": str(error)}, indent=2), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
