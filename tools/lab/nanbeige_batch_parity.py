"""Replay the v0.7.0 Nanbeige strict device-prefill HTTP parity check.

Extract the original X Elite reference once with
    git show ad756515e92ccf1b32330082879778ae24c05a98:docs/lab-notes/V070-X-ELITE-SHOWCASE.json > /tmp/showcase.json

Use --recorded to check the two archived B=8 runs (expected exit 1).
Otherwise point --port at a fresh server with the nano-b8 or nano-b32
configuration from the reference. Run once per process. Each stdout line
is one JSON record. Retain actual text on failure for differential replay.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import threading
import urllib.request


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request(prose, case, slot):
    messages = []
    if case == "shared":
        messages.append({"role": "system", "content": " test" * 900})
    messages.append({"role": "user", "content": f"Example {slot}. {prose}"})
    return encode(dict(model="lab", cache_prompt=True, temperature=0.0, stream=False,
                       chat_template_kwargs={"enable_thinking": False},
                       max_tokens=64, messages=messages))


def replay(port, case, bodies):
    barrier = threading.Barrier(len(bodies))

    def post(slot):
        body = bodies[slot]
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", body,
            {"Content-Type": "application/json", "X-Oxe-Session": case})
        barrier.wait(timeout=30)
        with urllib.request.urlopen(req, timeout=900) as response:
            result = json.load(response)
        choice = result["choices"][0]
        text = choice["message"]["content"]
        return dict(slot=slot, case=case, request_sha256=sha(body),
                    content_sha256=sha(text.encode()), text=text, finish=choice["finish_reason"],
                    timings=result["timings"], usage=result["usage"])

    with ThreadPoolExecutor(len(bodies)) as pool:
        return list(pool.map(post, range(len(bodies))))


def check(reference, size, port):
    runs = reference["runs"]
    prose = reference["prompts"]["prose"]["template"]
    plain = {(r["case"], r["slot"]): r for r in runs["nano-b0"]["rows"]}
    archived = runs[f"nano-b{size}"]["rows"]
    failures = 0
    for case in ("short", "shared"):
        bodies = [request(prose, case, i) for i in range(size)]
        hashes = [sha(body) for body in bodies]
        recorded = {r["slot"]: r for r in archived if r["case"] == case}
        for i, body in enumerate(bodies):
            if (hashes[i] != recorded[i]["request_sha256"]
                    or sha(encode(json.loads(body)["messages"])) != plain[case, i]["messages_sha256"]):
                raise ValueError(f"reference prompt or request differs at {case} slot {i}")
        if port is None:
            groups = {"original": archived, "recheck": reference["nanbeige_recheck"]["nano-b8"]["rows"]}
        else:
            groups = {"live": replay(port, case, bodies)}
        for name, rows in groups.items():
            batch = sorted((r for r in rows if r["case"] == case), key=lambda r: r["slot"])
            if [r["slot"] for r in batch] != list(range(size)):
                raise ValueError(f"incomplete {name} {case} batch")
            for i, row in enumerate(batch):
                control = plain[case, i]
                ok = (row["request_sha256"] == hashes[i]
                      and row["timings"]["mode"] == "strict"
                      and row["usage"]["prompt_tokens"] == control["usage"]["prompt_tokens"]
                      and row["usage"]["completion_tokens"] == 64
                      and row["finish"] == control["finish"]
                      and row["content_sha256"] == control["content_sha256"])
                failures += int(not ok)
                record = dict(run=name, case=case, slot=i, match=ok,
                              request=hashes[i], plain=control["content_sha256"],
                              actual=row["content_sha256"])
                if not ok:
                    record["response"] = row
                print(json.dumps(record), flush=True)
    return int(failures != 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--recorded", action="store_true")
    source.add_argument("--port", type=int)
    parser.add_argument("--size", choices=[8, 32], type=int, default=8)
    args = parser.parse_args()
    if args.recorded and args.size != 8:
        parser.error("the recorded recheck only covers B=8")
    raise SystemExit(check(json.loads(args.reference.read_bytes()), args.size, args.port))
