"""Verify published Phase 10 evidence without changing the original freeze."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess


def verify(root, hashes):
    for name, expected in hashes.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Hash mismatch: {name}")
    print(f"Verified {len(hashes)} files in {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()
    record = json.loads(Path("phase10_dmy_transfer/FROZEN.json").read_text())
    subprocess.run(["git", "merge-base", "--is-ancestor", record["base"], "HEAD"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--diff-filter=DMT", record["base"], "--"], check=True)
    verify(Path("."), record["files"])
    if args.private:
        root = Path(".runtime/phase10_dmy_transfer")
        verify(root, {"final_manifest.json": record["private_hash"]})
        verify(root, json.loads((root / "final_manifest.json").read_text()))
