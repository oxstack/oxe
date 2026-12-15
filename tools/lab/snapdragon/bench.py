"""Replay the Snapdragon X Elite tier benchmark from the repository root."""

import argparse
import hashlib
import json
import os
import subprocess as sp
import sys
import threading
import time
import urllib.request
from pathlib import Path
from statistics import median

sys.path.insert(0, "tools/lab/macos")
import tiers
from models import resolve


def sha(x):
    return hashlib.sha256(x).hexdigest()


def canon(x):
    return json.dumps(
        x, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("source", type=Path, help="workspace_sam.rs from v0.5.18")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dsp", type=Path, required=True)
    parser.add_argument(
        "--server", type=Path, default=Path("target/release/oxe-server")
    )
    parser.add_argument("--model", choices=["qwen", "mini"])
    parser.add_argument(
        "--quick", action="store_true", help="one plain/strict edit pair"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("enable Python assertions for verification")
    group = Path("/sys/fs/cgroup") / Path(
        "/proc/self/cgroup"
    ).read_text().strip().split("::")[-1].lstrip("/")
    if (group / "memory.swap.max").read_text().strip() != "0":
        parser.error("run under MemorySwapMax=0")
    src = args.source.read_text()
    base = json.loads(Path("docs/lab-notes/V070-X-ELITE-SHOWCASE.json").read_text())
    for k, p in base["prompts"].items():
        p["slice_chars"] = base["slices"].get(k, 0)
        assert (
            sha(p["template"].replace("{slice}", src[: p["slice_chars"]]).encode())
            == p["sha256"]
        ), k
    failures = []
    args.output.mkdir()
    for m in [args.model] if args.model else ["qwen", "mini"]:
        plain = runs(args, base, src, m, False)
        spec = runs(args, base, src, m, True)
        for p, s in zip(plain, (r for r in spec if r["mode"] == "strict"), strict=True):
            for key in (
                "case",
                "iteration",
                "request_sha256",
                "content_sha256",
                "message_sha256",
                "usage",
                "finish",
            ):
                assert p[key] == s[key], (m, p["case"], key)

        if m == "qwen" and not args.quick:
            failures.extend(check_rates(plain + spec))
    if failures:
        raise SystemExit("\n".join(failures))


def check_rates(rows):
    for mode, case, floor in (
        ("plain", "edit_warm", 30),
        ("strict", "edit_cold", 124),
        ("strict", "edit_warm", 139),
    ):
        rates = [
            row["timings"]["predicted_per_second"]
            for row in rows
            if row["mode"] == mode and row["case"] == case
        ]
        if len(rates) != 3:
            raise ValueError(f"Incomplete Qwen4 {mode} {case}")
        rate = median(rates)
        if rate < floor:
            yield f"Qwen4 {mode} {case} median {rate:.2f} below {floor} tok/s"


def runs(args, base, src, m, spec):
    d, models, dsp, server = args.output, args.models, args.dsp, args.server
    q = m == "qwen"
    label = m + ("-spec" if spec else "-plain")
    log = d / (label + ".log")
    files = resolve(models, m, base["models_bytes"], spec)
    target = files[0]
    draft = files[-1]
    print(server, [f.name for f in files], flush=True)
    cmd = [
        server,
        "--port",
        "19871",
        "--host",
        "127.0.0.1",
        "--alias",
        "lab",
        "--ctx-size",
        "16384",
        "--ubatch-size",
        "2048" if q else "4096",
        "--no-idle-reprefill",
        "--oxe-npu-prefill",
        "device",
        "--model",
        target,
    ]
    if q:
        cmd += ["--engine", "qwen4"]
    if spec:
        cmd += [
            "--fast-alias",
            "lab:fast",
            "--turbo-alias",
            "lab:turbo",
            "--spec-type",
            "draft-dflash2" if q else "draft-dspark",
            "--draft-model",
            draft,
            "--spec-draft-n-max",
            "7",
        ]
    else:
        cmd += ["--spec-type", "none"]
    env = dict(
        os.environ,
        FASTRPC_LIB="/usr/lib/libcdsprpc.so",
        OXN_ATTENDED="1",
        OXE_NPU_STRICT="1",
        OXE_BATCH_MAX_SEQS="1",
        DSP_LIBRARY_PATH=str(dsp) + ";/usr/share/qcom/hexagon/v73",
    )
    if q:
        env["OXE_PREWARM"] = "1"
    print("starting", label, flush=True)
    with log.open("w") as out:
        proc = sp.Popen(cmd, env=env, stdout=out, stderr=out)
    peak = {"VmHWM": 0, "VmSwap": 0}

    def monitor():
        while proc.poll() is None:
            try:
                for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                    key = line.split(":")[0]
                    if key in peak:
                        peak[key] = max(peak[key], int(line.split()[1]))
            except OSError:
                break
            time.sleep(0.1)

    thread = threading.Thread(target=monitor)
    thread.start()
    rows = []
    try:
        for _ in range(2400):
            assert proc.poll() is None, log.read_text()[-900:]
            if "oxe-server listening on" in log.read_text() and (
                not q or "qwen4-prewarm: complete" in log.read_text()
            ):
                break
            time.sleep(0.1)
        else:
            raise TimeoutError()
        if q:
            assert "40/40 layers all_warm, quota=256/256" in log.read_text(), (
                log.read_text()[-800:]
            )
        startup = log.read_text()
        npu = "enabled device prefill" if q else "npu-prefill ready"
        drafter = "qwen4-dflash2: enabled" if q else "DSpark speculative decoding on"
        assert npu in startup and (drafter in startup) == spec, startup[-900:]
        # Bind evidence to the running process, including the plain control.
        argv = Path(f"/proc/{proc.pid}/cmdline").read_bytes().decode().split("\x00")
        assert argv[argv.index("--model") + 1] == str(target)
        if spec:
            assert argv[argv.index("--draft-model") + 1] == str(draft)
        else:
            assert "--draft-model" not in argv
        modes = ["strict", "fast", "turbo"] if spec else ["plain"]
        if args.quick:
            modes = modes[:1]
        for i in range(1 if args.quick else 3):
            for mode in modes[i:] + modes[:i] if spec else modes:
                for ref in base["runs"][m + "-plain"]["rows"]:
                    case = ref["task"]
                    if (
                        (args.quick and not case.startswith("edit"))
                        or case.startswith("turn2")
                        or case == "prefill4k"
                    ):
                        continue
                    body = tiers.request_body(
                        base["prompts"],
                        src,
                        case,
                        "strict" if mode == "plain" else mode,
                    )
                    assert (
                        sha(canon(json.loads(body)["messages"]))
                        == ref["messages_sha256"]
                    )
                    req = urllib.request.Request(
                        "http://127.0.0.1:19871/v1/chat/completions",
                        body,
                        {
                            "Content-Type": "application/json",
                            "X-Oxe-Session": mode + "-" + case.split("_")[0],
                        },
                    )
                    start = time.monotonic()
                    with urllib.request.urlopen(req, timeout=600) as res:
                        r = json.load(res)
                    wall = round((time.monotonic() - start) * 1000, 3)
                    t = r["timings"]
                    u = r["usage"]
                    c = r["choices"][0]
                    msg = c["message"]
                    assert (
                        msg["content"]
                        and t["mode"] == ("strict" if mode == "plain" else mode)
                        and u["prompt_tokens"] == ref["usage"]["prompt_tokens"]
                        and t["cache_n"] == ref["timings"]["cache_n"]
                    ), (t, u)
                    row = {
                        "case": case,
                        "mode": mode,
                        "iteration": i + 1,
                        "request_sha256": sha(body),
                        "content_sha256": sha(msg["content"].encode()),
                        "message_sha256": sha(canon(msg)),
                        "finish": c["finish_reason"],
                        "usage": u,
                        "timings": t,
                        "wall_ms": wall,
                    }
                    rows.append(row)
                    print(
                        label,
                        i + 1,
                        mode,
                        case,
                        round(t["predicted_per_second"], 1),
                        row["content_sha256"][:8],
                        peak,
                        flush=True,
                    )
                    assert not peak["VmSwap"]
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()
        thread.join()
        print("exit", proc.returncode, peak, flush=True)
    assert peak["VmHWM"] and not peak["VmSwap"]
    assert proc.returncode in (0, -15)
    (d / (label + ".json")).write_text(
        json.dumps(
            {
                "target": target.name,
                "draft": draft.name if spec else None,
                "models_bytes": {f.name: f.stat().st_size for f in files},
                "peak_kib": peak,
                "rows": rows,
                "exit": proc.returncode,
            }
        )
    )
    return rows


if __name__ == "__main__":
    main()
