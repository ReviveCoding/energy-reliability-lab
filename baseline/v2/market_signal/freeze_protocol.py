#!/usr/bin/env python3
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
record = {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
          for name in ("PROTOCOL.md", "config.json")}
target = root / "protocol_lock.json"
if target.exists() and json.loads(target.read_text()) != record:
    raise SystemExit("Existing protocol lock differs; do not silently replace it.")
target.write_text(json.dumps(record, indent=2) + "\n")
print(json.dumps(record, indent=2))
