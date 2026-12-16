"""Run once per fresh, dedicated Qwen4 server. Keep first-pass and replay rates separate."""

import argparse
import hashlib
import json
import time
import urllib.request

PROSE = "Write a detailed explanation of how ocean currents regulate climate.\n"
CODE = "Write Python code for a stable merge sort with tests.\n\n```python\n"
EDIT = (
    "Rename every function from foo to bar and return only code.\n"
    + "".join(f"def foo{i}(x): return x + {i}\n" for i in range(64))
    + "\nAnswer:\n"
)


def digest(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def benchmark(call, passes, short, rotate=False):
    def run(index, case, prompt, n=96, temp=0, cache=False):
        start = time.monotonic()
        result = call(
            "completion",
            session=f"w2-{index}" if rotate and index else "w2",
            prompt=prompt,
            n_predict=n,
            temperature=temp,
            seed=42,
            top_k=32,
            top_p=0.9,
            return_tokens=True,
            cache_prompt=cache,
            ignore_eos=True,
        )
        wall = time.monotonic() - start
        t = result["timings"]
        ids = result["tokens"]
        if t["mode"] != "strict" or len(ids) != n or t["predicted_n"] != n:
            raise ValueError(f"invalid strict completion for {case}")
        if t["cache_n"] != (828 if case == "warm" else 0):
            raise ValueError(f"unexpected KV reuse for {case}")
        return dict(
            iteration=index,
            history="rotated" if rotate else "shared",
            suite="short" if short else "full",
            case=case,
            wall=wall,
            prompt_sha=digest(prompt),
            tokens_sha=digest(ids),
            utf8_sha=hashlib.sha256(result["content"].encode()).hexdigest(),
            drafted=t.get("draft_n"),
            accepted=t.get("draft_n_accepted"),
            **{k: t[k] for k in (
                "mode", "prompt_n", "cache_n", "predicted_n",
                "prompt_per_second", "predicted_per_second",
            )},
        )

    yield run(0, "prime", "Describe the sky in five words.", 8)
    base = call(
        "tokenize",
        content="The observatory recorded the temperature at sunrise. ",
        add_special=False,
    )["tokens"]
    for i in range(1, passes + 1):
        if not short:
            for size in (4096, 16384):
                yield run(i, str(size), (base * size)[:size], 8)
        yield run(i, "prose", PROSE)
        yield run(i, "code", CODE)
        yield run(i, "cold", EDIT, cache=True)
        yield run(i, "warm", EDIT, cache=True)
        yield run(i, "sample", PROSE, temp=0.6)


def check_replay(rows):
    """Fail if a greedy or fixed-seed case changes as session history grows."""
    first = {}
    for row in rows:
        case = row["case"]
        signature = (row["prompt_sha"], row["tokens_sha"], row["utf8_sha"])
        if first.setdefault(case, signature) != signature:
            raise ValueError(f"{case} changed on pass {row['iteration']}")
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--short", action="store_true", help="omit both prefill cases")
    parser.add_argument(
        "--rotate", action="store_true", help="use a new session for each pass"
    )
    parser.add_argument("--passes", type=int, choices=(1, 3, 4), default=3)
    parser.add_argument(
        "--check-replay", action="store_true", help="require identical tokens on repeats"
    )
    args = parser.parse_args()
    if args.check_replay and args.passes == 1:
        parser.error("--check-replay needs repeated passes")

    def call(path, session="w2", **body):
        req = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/{path}",
            json.dumps(body).encode(),
            {"Content-Type": "application/json", "X-Oxe-Session": session},
        )
        with urllib.request.urlopen(req, timeout=900) as response:
            return json.load(response)

    rows = benchmark(call, args.passes, args.short, args.rotate)
    for row in check_replay(rows) if args.check_replay else rows:
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
