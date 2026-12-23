"""Check M3 schedules against one all-off binary. Pass an isolated local model clone."""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

import live

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import bench_agent_ttft as agent


def cases(arm):
    standard = live.prepare()
    ids = agent.prompts(live.URL, 16384)[2]
    assert len(ids) == 16456
    if arm in ("off", "both"):
        for name in ("4k", "prose", "code", "edit", "warm"):
            yield name, *standard[name], name in ("edit", "warm")
    if arm in ("off", "segment"):
        yield "20480", ids[:4024] + ids, 16, False
    yield "16456", ids, 16, True
    if arm != "segment":
        for pos in (12200, 15000):
            ids = ids.copy()
            ids[pos] = 16 if ids[pos] != 16 else 17
            yield str(pos), ids, 16, True


def measure(name, ids, limit, cache, sampled, tools=None):
    payload = dict(prompt=ids, n_predict=limit, cache_prompt=cache, return_tokens=True,
                   temperature=0.6 if sampled else 0, seed=42, repeat_penalty=1, stream=True,
                   exactness=not sampled)
    if tools:
        payload["tools"] = tools
    start = time.monotonic()
    tokens, first, final = [], None, None
    with urllib.request.urlopen(agent.request(live.URL + "/completion", payload), timeout=900) as res:
        for line in res:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            frame = json.loads(line[5:])
            if "error" in frame:
                raise ValueError(frame["error"])
            if first is None and frame.get("content"):
                first = time.monotonic()
            tokens.extend(frame.get("tokens", []))
            if frame.get("stop"):
                final = frame
    assert final and first and not final.get("truncated")
    t = final["timings"]
    assert t["mode"] == "strict" and len(tokens) == t["predicted_n"] > 0
    assert final["tokens_evaluated"] == len(ids)
    keys = ("prompt_ms", "prompt_n", "prompt_per_second", "cache_n", "predicted_n",
            "predicted_per_second", "exactness_sha256")
    return dict(case=name, n=len(ids), input_sha256=live.digest(ids), tokens=tokens,
                ttft_ms=round((first-start)*1000, 2), **{k: t.get(k) for k in keys})


def run(args, arm, sampled, replay=None, *, flags=None, prepare=cases, measure_case=measure, extra_args=()):
    label = arm + ("-sample" if sampled else "-greedy")
    if replay:
        label += "-cold-" + replay
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    live.URL = f"http://127.0.0.1:{port}"
    command = [str(args.binary.resolve()), "--host", "127.0.0.1", "--port", str(port),
               "--alias", "lab", "--model", str(args.model.resolve()), "--ctx-size", "21504",
               "--no-idle-reprefill", "--reasoning", "off", "--engine", "qwen4", *extra_args]
    rows = []
    with tempfile.TemporaryDirectory(dir=args.out) as home, (args.out / (label+".log")).open("w") as log:
        env = dict(os.environ, HOME=home, XDG_CACHE_HOME=home,
                   OXE_METAL_LONG_CHAIN_SEGMENT=str(int(arm in ("segment", "both"))),
                   OXE_TURN_STATE_LADDER=str(int(arm in ("ladder", "both", "default"))),
                   OXE_TURN_STATE_LADDER_MB="256" if arm == "default" else "768")
        if flags is not None:
            env = {k: v for k, v in env.items() if not k.startswith(("OXE_", "OXN_", "OXF_"))}
            env.update(flags)
        child = subprocess.Popen(command, env=env, stderr=log, stdout=log)
        try:
            for _ in range(1800):
                if child.poll() is not None:
                    raise RuntimeError(label+" startup failed")
                try:
                    with urllib.request.urlopen(live.URL+"/health", timeout=2) as res:
                        if res.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.1)
            else:
                raise TimeoutError(label)
            prompts = list(prepare(arm))
            if replay:
                prompts = [case for case in prompts if case[0] == replay]
                assert len(prompts) == 1
            time.sleep(6)
            for case in prompts:
                row = measure_case(*case, sampled)
                rows.append(row)
                print(label, row["case"], row["cache_n"], row["ttft_ms"], row["tokens"][:6], flush=True)
        finally:
            if child.poll() is None:
                child.terminate()
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
        assert child.returncode == 0
    return dict(arm=arm, sampled=sampled, peak_rss_bytes=usage.ru_maxrss, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--arms", nargs="+", default=["off", "segment", "ladder", "both", "default"])
    parser.add_argument("--replay", action="store_true",
                        help="compare each both-on edit with fresh same-schedule evaluation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    failures = []
    for sampled in (False, True):
        if args.replay:
            warm = json.loads((args.out / f"both-{sampled}.json").read_text())
            for pos in ("12200", "15000"):
                cold = run(args, "both", sampled, pos)
                (args.out / f"replay-{pos}-{sampled}.json").write_text(json.dumps(cold))
                row = cold["rows"][0]
                assert row["cache_n"] == 0
                for arm in ("both", "ladder"):
                    source = warm if arm == "both" else json.loads(
                        (args.out / f"ladder-{sampled}.json").read_text())
                    ref = next(r for r in source["rows"] if r["case"] == pos)
                    assert ref["input_sha256"] == row["input_sha256"]
                    if row["tokens"] != ref["tokens"]:
                        failures.append((arm, sampled, pos))
            continue
        for arm in args.arms:
            result = run(args, arm, sampled)
            (args.out / f"{arm}-{sampled}.json").write_text(json.dumps(result))
            reference = json.loads((args.out / f"off-{sampled}.json").read_text())
            baseline = {r["case"]: r for r in reference["rows"]}
            for row in result["rows"]:
                ref = baseline[row["case"]]
                assert ref["input_sha256"] == row["input_sha256"]
                if ref["tokens"] != row["tokens"]:
                    failures.append((arm, sampled, row["case"]))
                    print("ID mismatch", failures[-1], flush=True)
    if failures:
        raise SystemExit(f"Failed parity checks {failures}")
