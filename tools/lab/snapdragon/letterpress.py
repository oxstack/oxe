"""Run the Ideogram embedding cache A/B with one binary and a warm weight cache."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import subprocess


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(binary, manifest, flags):
    env = dict(os.environ, **flags)
    # No timeout. Let FastRPC close its session before starting the next job.
    result = subprocess.run(
        [binary, manifest, "5", "5", "5"], env=env, stdout=subprocess.PIPE,
        text=True, check=True, stderr=subprocess.PIPE,
    )
    if "fallback" in result.stderr.lower():
        raise RuntimeError(result.stderr)
    rows = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
    images = [row for row in rows if "steps" in row]
    if [row["pass"] for row in images] != [0, 1, 2]:
        raise RuntimeError("incomplete image results")
    for row in images:
        row["png_sha256"] = sha(Path(f"target/letterpress-{row['pass']}.png"))
    return dict(flags=flags, rows=rows, median=median(row["seconds"] for row in images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::")[-1].lstrip("/")
    if (group / "memory.swap.max").read_text().strip() != "0":
        parser.error("run with MemorySwapMax=0")
    binary = Path("target/release/examples/letterpress")
    dsp = Path("target/v73").resolve()
    cache = Path("target/w4cache").resolve()
    if not cache.is_dir():
        parser.error("prepare the warm weight cache first")
    os.environ.update(
        DSP_LIBRARY_PATH=f"{dsp};/usr/share/qcom/hexagon/v73",
        FASTRPC_LIB="/usr/lib/libcdsprpc.so",
        OXN_ATTENDED="1",
        OXE_IDEOGRAM_CACHE=str(cache),
    )
    spec = json.loads(args.manifest.read_text())
    spec["hmx"] = "w4a8"
    manifest = Path("target/letterpress-manifest.json")
    manifest.write_text(json.dumps(spec))
    data = dict(binary_sha256=sha(binary), skeleton_sha256=sha(dsp / "liboxn_skel_v73.so"), runs=[])
    hashes = set()
    for embeddings in ("0", "1"):
        flags = dict(OXE_IDEOGRAM_EMBEDDINGS=embeddings)
        run = measure(binary, manifest, flags)
        hashes.update(r["png_sha256"] for r in run["rows"] if "steps" in r)
        data["runs"].append(run)
        data.update(peak_bytes=int((group / "memory.peak").read_text()),
                    swap_bytes=int((group / "memory.swap.current").read_text()))
        args.receipt.write_text(json.dumps(data, indent=2) + "\n")
        print(flags, run["median"], flush=True)
    if len(hashes) != 1:
        raise SystemExit("PNG parity failed")


if __name__ == "__main__":
    main()
