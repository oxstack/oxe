#!/usr/bin/env python3
"""Classify changed repository paths for GitHub Actions job gating.

Outputs shell-friendly key=value lines for GITHUB_OUTPUT:
  code=true|false       - whether Rust/C/shader/script builds & tests need to run
  macos=true|false      - whether the macOS (darwin-aarch64) job needs to run
  memlat=true|false     - whether the Linux memlat differential job needs to run
  qwen4exp=true|false   - whether macOS PR checks should run the 15-min qwen4exp test suite
  full_macos=true|false - whether macOS should run full LTO + full workspace tests
"""

from __future__ import annotations

import argparse
import sys
from pathlib import PurePosixPath
from typing import Iterable

LINUX_ONLY_PREFIXES = (
    "npu/",
    "crates/memlat/",
    "tools/lab/snapdragon/",
    "tools/lab/linux/",
)

MEMLAT_EXACT = {
    "Cargo.toml",
    "Cargo.lock",
    ".github/workflows/ci.yml",
}

MEMLAT_PREFIXES = (
    "crates/memlat/",
    "tools/ci/",
)

FULL_MACOS_EXACT = {
    "tools/ci/build_ggml_prod.sh",
    "tools/sync_ggml_prod.sh",
}

FULL_MACOS_PREFIXES = ("patches/",)


def normalize_path(raw: str) -> str:
    path = raw.strip()
    while path.startswith("./"):
        path = path[2:]
    return path.lstrip("/")


def is_docs_only_path(raw: str) -> bool:
    path = normalize_path(raw)
    if not path:
        return True
    # docs/ENVIRONMENT.md is validated by Rust unit/doc tests, so keep Linux code CI on for it.
    if path == "docs/ENVIRONMENT.md":
        return False
    if path.startswith("docs/"):
        return True
    if path.startswith(".github/ISSUE_TEMPLATE/"):
        return True
    if path.startswith(".github/PULL_REQUEST_TEMPLATE"):
        return True
    name = PurePosixPath(path).name
    if name.endswith(".md"):
        return True
    if name.startswith("LICENSE") or name == ".gitignore":
        return True
    return False


def is_linux_only_path(raw: str) -> bool:
    path = normalize_path(raw)
    if not path:
        return True
    if is_docs_only_path(path):
        return True
    if path == "docs/ENVIRONMENT.md":
        return True
    return any(path.startswith(prefix) for prefix in LINUX_ONLY_PREFIXES)


def needs_memlat(raw: str) -> bool:
    path = normalize_path(raw)
    if not path:
        return False
    if path in MEMLAT_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in MEMLAT_PREFIXES)


def needs_full_macos(raw: str) -> bool:
    path = normalize_path(raw)
    if not path:
        return False
    if path in FULL_MACOS_EXACT:
        return True
    return any(path.startswith(prefix) for prefix in FULL_MACOS_PREFIXES)


def needs_qwen4exp(raw: str) -> bool:
    path = normalize_path(raw)
    if not path:
        return False
    if path.startswith("crates/qwen4exp/"):
        return True
    return needs_full_macos(path)


def classify(event_name: str, paths: Iterable[str]) -> dict[str, bool]:
    """Check the Arcade workspace and its shared path dependencies.

    >>> [classify("pull_request", [f"crates/{name}/src/lib.rs"])["arcade"]
    ...  for name in ("oxe-control", "fitq", "sched", "scheduler")]
    [True, True, True, False]
    """
    # Non-PR events (push to main, merge_group, workflow_dispatch) always run full CI.
    if event_name != "pull_request":
        return {
            "arcade": True,
            "code": True,
            "macos": True,
            "memlat": True,
            "qwen4exp": True,
            "full_macos": True,
        }

    cleaned = [normalize_path(p) for p in paths if normalize_path(p)]
    # Fail-safe: if diff is empty/unavailable, run PR checks rather than silently skipping.
    if not cleaned:
        return {
            "arcade": True,
            "code": True,
            "macos": True,
            "memlat": True,
            "qwen4exp": True,
            "full_macos": False,
        }

    code = any(not is_docs_only_path(p) for p in cleaned)
    macos = any(not is_linux_only_path(p) for p in cleaned)
    memlat = any(needs_memlat(p) for p in cleaned)
    qwen4exp = macos and any(needs_qwen4exp(p) for p in cleaned)
    full_macos = macos and any(needs_full_macos(p) for p in cleaned)
    return {
        "arcade": any(
            p.startswith(("apps/oxe-arcade/", "crates/oxe-control/", "crates/fitq/", "crates/sched/"))
            or p in {
                "Cargo.toml",
                "crates/oxe-cli/src/preferences.rs",
                "crates/oxe-cli/src/update_path.rs",
                "tools/ci/sign_notarize_macos_dmg.sh",
                ".github/workflows/release.yml",
            }
            for p in cleaned
        ),
        "code": code,
        "macos": macos,
        "memlat": memlat,
        "qwen4exp": qwen4exp,
        "full_macos": full_macos,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", required=True, help="GitHub event name")
    parser.add_argument(
        "paths",
        nargs="*",
        help="Changed file paths (if omitted, reads newline-separated paths from stdin)",
    )
    args = parser.parse_args(argv)
    paths = args.paths if args.paths else sys.stdin.read().splitlines()
    result = classify(args.event, paths)
    for key in ("arcade", "code", "macos", "memlat", "qwen4exp", "full_macos"):
        print(f"{key}={'true' if result[key] else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
