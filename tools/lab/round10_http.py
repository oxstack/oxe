"""Round 10 Apple M4 Pro HTTP harness: one fresh oxe-server per arm, archived v0.9.9 workloads.

usage: round10_http.py --bin BIN --model mini|qwen|nano --arms plain,strict,fast,turbo
       [--passes 3] [--out out.json] [--only prose,code,...]
"""
import argparse, hashlib, json, os, shutil, signal, statistics, subprocess, sys, tempfile, time
import urllib.request

HOME_MODELS = os.path.expanduser("~/models")
SRC = os.environ.get("R10_SRC", "/tmp/oxe-r10/fix/workspace_sam.rs")
PORT = int(os.environ.get("R10_PORT", "18410"))

PROMPTS = {
    "prose": "Write a clear technical explanation of how suffix automata accelerate lossless speculative decoding in modern LLM engines.",
    "code": "Write a clean, idiomatic Rust implementation of a bounded LRU cache with O(1) get and put using an arena vector and a HashMap.",
    "edit": "Refactor the following Rust code by renaming `WorkspaceSam` to `ScopedSam` everywhere while keeping all logic, comments, and formatting verbatim:\n\n```rust\n{slice}\n```",
}
SLICE = {"edit": 3200}
NPRED = {"prose": 128, "code": 160, "edit": 192, "warm": 192, "p4k": 64, "p16k": 64}


def api(route, body=None, timeout=900):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/{route}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def server_cmd(binp, model, arm):
    m = lambda f: os.path.join(HOME_MODELS, f)
    base = [binp, "--host", "127.0.0.1", "--port", str(PORT), "--no-idle-reprefill", "--reasoning", "off"]
    env = {"OXE_METAL": "on", "OXE_FORBID_FALLBACK": "1", "OXE_BATCH_MAX_SEQS": "1"}
    if model == "mini":
        base += ["--model", m("MiniCPM5-15B-A2.5B-Q4_K_M.gguf"), "--alias", "mini", "--fast-alias", "mini:fast",
                 "--turbo-alias", "mini:turbo", "--ctx-size", "8192", "--cache-type-k", "f16", "--cache-type-v", "f16"]
        if arm == "plain":
            base += ["--spec-type", "none"]
        else:
            base += ["--spec-type", "draft-dspark", "--draft-model", m("MiniCPM5-15B-A2.5B-DSpark.gguf"), "--spec-draft-n-max", "7"]
            env["OXE_DSPARK_LOG"] = os.environ.get("R10_DSPARK_LOG", "")
        alias = "mini"
    elif model == "qwen":
        base += ["--model", m("Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"), "--engine", "qwen4", "--alias", "qwen",
                 "--fast-alias", "qwen:fast", "--turbo-alias", "qwen:turbo", "--ctx-size", "21504"]
        base += ["--spec-type", "none"] if arm == "plain" else ["--spec-type", "mtp", "--spec-draft-n-max", os.environ.get("R10_MTP_N", "3")]
        alias = "qwen"
    else:
        base += ["--model", m("Nanbeige4.3-3B-Q6_K.gguf"), "--alias", "nano", "--fast-alias", "nano:fast",
                 "--turbo-alias", "nano:turbo", "--ctx-size", "8192"]
        base += ["--spec-type", "none"] if arm == "plain" else ["--spec-type", "draft-dflash2", "--draft-model", m("Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"), "--spec-draft-n-max", "7"]
        alias = "nano"
    env = {k: v for k, v in env.items() if v != ""}
    for kv in filter(None, os.environ.get("R10_EXTRA_ENV", "").split(",")):
        k, v = kv.split("=", 1); env[k] = v
    return base, env, alias


def tokens_for(text):
    r = api("apply-template", {"messages": [{"role": "user", "content": text}], "return_tokens": True,
                                "chat_template_kwargs": {"enable_thinking": False}})
    return r["tokens"]


def build_prompts():
    src = open(SRC).read()
    assert hashlib.sha256(src.encode()).hexdigest() == "83b5a3b26d08c0aecbe7cc98547f9d5e9d155fa1449b1334614cc1692534cfbb"
    out = {}
    for k, t in PROMPTS.items():
        out[k] = tokens_for(t.replace("{slice}", src[:SLICE[k]]) if k in SLICE else t)
    out["warm"] = out["edit"]
    base = "Analyze this Rust code carefully:\n\n```rust\n{s}\n```\n\nSummarize the data structures."
    def fill(n):
        big = src * (n // 400 + 2)
        lo, hi = 100, len(big)
        while lo < hi:
            mid = (lo + hi) // 2
            if len(tokens_for(base.replace("{s}", big[:mid]))) < n: lo = mid + 1
            else: hi = mid
        return tokens_for(base.replace("{s}", big[:lo]))[:n]
    out["p4k"] = fill(4096)
    if os.environ.get("R10_P16K"): out["p16k"] = fill(16384)  # skipped per model when the context is 8192
    return out


def complete(alias_mode, ids, npred, exact, cache):
    body = {"model": alias_mode, "prompt": ids, "n_predict": npred, "temperature": 0, "seed": 42, "repeat_penalty": 1,
            "stream": True, "return_tokens": True, "cache_prompt": cache, "exactness": exact}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
    toks, last = [], {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            j = json.loads(line[5:])
            toks += j.get("tokens") or []
            if j.get("timings"): last = j
    t = last.get("timings", {})
    return {"pps": t.get("prompt_per_second"), "dps": t.get("predicted_per_second"), "mode": t.get("mode"),
            "n": t.get("predicted_n"), "cache_n": t.get("cache_n"),
            "sha": hashlib.sha256((",".join(map(str, toks))).encode()).hexdigest(), "ntok": len(toks)}


def run_arm(args, model, arm, tmp_root):
    home = tempfile.mkdtemp(prefix="arm-", dir=tmp_root)
    cmd, env, alias = server_cmd(args.bin, model, arm)
    e = dict(os.environ, HOME=home, XDG_RUNTIME_DIR=home, XDG_CACHE_HOME=home + "/c", **env)
    # reuse packed weights through APFS copy-on-write clones (0 extra bytes until written)
    os.makedirs(home + "/c", exist_ok=True)
    subprocess.run(["cp", "-cR", os.path.expanduser("~/.cache/local-ai"), home + "/c/local-ai"], check=True)
    log = open(os.path.join(tmp_root, f"{model}-{arm}.log"), "w")
    p = subprocess.Popen(cmd, env=e, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(1800):
            try:
                if api("health", None, 5).get("status") in ("ok", "ready"): break
            except Exception: pass
            if p.poll() is not None: raise RuntimeError("server died: " + open(log.name).read()[-2000:])
            time.sleep(1)
        prompts = build_prompts()
        time.sleep(6)
        a = alias if arm in ("plain", "strict") else f"{alias}:{arm}"
        exact = arm in ("plain", "strict")
        res = {}
        order = [w for w in ("p4k", "p16k", "prose", "code", "edit", "warm") if w != "p16k" or (os.environ.get("R10_P16K") and model != "mini")]
        order = [w for w in order if not args.only or w in args.only]
        gap = float(os.environ.get("R10_GAP", "0"))
        if os.environ.get("R10_PRIME"): complete(a, prompts["prose"], 16, exact, False)
        for w in order:
            if gap: time.sleep(gap)
            if w == "warm": complete(a, prompts["edit"], 1, exact, True)  # prime KV without timing
            res[w] = complete(a, prompts[w], NPRED[w], exact, w == "warm")
            print(f"  {model}/{arm}/{w}: pps={res[w]['pps']} dps={res[w]['dps']} mode={res[w]['mode']} sha={res[w]['sha'][:10]}", flush=True)
        return res
    finally:
        p.send_signal(signal.SIGTERM)
        try: p.wait(30)
        except Exception: p.kill()
        shutil.rmtree(home, ignore_errors=True)


ROT = [["strict", "fast", "turbo"], ["fast", "turbo", "strict"], ["turbo", "strict", "fast"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--arms", default=None); ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--out", default=None); ap.add_argument("--only", default="")
    args = ap.parse_args(); args.only = [x for x in args.only.split(",") if x]
    tmp_root = tempfile.mkdtemp(prefix="r10-", dir="/tmp/oxe-r10")
    runs = []
    for ps in range(args.passes):
        arms = args.arms.split(",") if args.arms else ROT[ps % 3]
        for arm in arms:
            print(f"pass {ps+1} arm {arm}", flush=True)
            runs.append({"pass": ps + 1, "arm": arm, "res": run_arm(args, args.model, arm, tmp_root)})
    if args.out: json.dump(runs, open(args.out, "w"), indent=1)
    if not os.environ.get('R10_KEEP_LOG'): shutil.rmtree(tmp_root, ignore_errors=True)
    else: print('logs in', tmp_root)
    # summary
    for arm in sorted({r["arm"] for r in runs}):
        row = {}
        for w in ("p4k", "p16k", "prose", "code", "edit", "warm"):
            key = "pps" if w in ("p4k", "p16k") else "dps"
            v = [r["res"][w][key] for r in runs if r["arm"] == arm and w in r["res"] and r["res"][w][key]]
            if v: row[w] = round(statistics.median(v), 2)
        print(arm, row)


main()
