#!/usr/bin/env python3
"""Scan GGUF shards, optionally publish or verify a source-bound OXE2 image."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]


def build():
    result = subprocess.run(
        ["cargo", "build", "--release", "--locked", "-p", "oxe2",
         "--bin", "oxe2", "--message-format=json-render-diagnostics"],
        cwd=ROOT, stdout=subprocess.PIPE, text=True, check=True,
    )
    for line in result.stdout.splitlines():
        event = json.loads(line)
        if event.get("executable") and event["target"]["name"] == "oxe2":
            return event["executable"]
    raise RuntimeError("Cargo did not report an oxe2 executable")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", nargs="+", type=Path, help="all shards in split.no order")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("-o", "--output", type=Path, help="new image path (never overwrites)")
    action.add_argument("--verify", type=Path, help="check existing image against source")
    options = parser.parse_args()
    binary = build()

    def run(mode, path):
        start = time.monotonic()
        subprocess.run([binary, mode, path, *options.gguf], check=True)
        print(f"{mode}_seconds={time.monotonic() - start:.3f}", flush=True)

    if options.verify:
        run("verify", options.verify)
    elif options.output:
        dest = options.output
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".oxe2-") as tmp:
            image = Path(tmp) / "image"
            run("compile", image)
            run("verify", image)
            # Atomic no-clobber publication on the same filesystem.
            os.link(image, dest)
        fd = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    else:
        run("scan", "-")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"oxe2: {error}")
