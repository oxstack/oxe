"""Replay the Wave 5 chat workload against one running oxe-server. Python 3.10+."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import time
import urllib.request

NOTES = Path(__file__).resolve().parents[3] / "docs" / "lab-notes"
MODES = ("strict", "fast", "turbo")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def request_body(prompts, source, case, mode):
    key = case.split("_")[0]
    template = prompts["prefill2k" if key == "prefill4k" else key]
    length = 14000 if key == "prefill4k" else template["slice_chars"]
    prompt = template["template"].replace("{slice}", source[:length])
    body = dict(
        model="lab" if mode == "strict" else f"lab:{mode}",
        messages=[dict(role="user", content=prompt)],
        temperature=0.0,
        max_tokens=template["max_tokens"],
        cache_prompt=case == "edit_warm",
        stream=False,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def measure(body, mode, case):
    req = urllib.request.Request(
        "http://127.0.0.1:19871/v1/chat/completions",
        body,
        {"Content-Type": "application/json", "X-Oxe-Session": mode + "-" + case.split("_")[0]},
    )
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    wall_ms = (time.monotonic() - start) * 1000
    choice = result["choices"][0]
    text = choice["message"]["content"]
    t = result["timings"]
    expected_cache = result["usage"]["prompt_tokens"] if case == "edit_warm" else 0
    if not text or t["mode"] != mode or t["cache_n"] != expected_cache:
        raise ValueError(f"Unexpected mode, cache state or empty output for {mode} {case}")
    return dict(
        case=case, mode=mode, request_sha256=sha(body), sha256=sha(text.encode()),
        finish=choice["finish_reason"], usage=result["usage"], timings=t,
        wall_ms=round(wall_ms, 3), text=text,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("mini", "qwen", "nano"))
    parser.add_argument("--first", choices=MODES, default="strict",
                        help="rotate tier order to balance repeated runs")
    parser.add_argument("--medians", nargs=3, type=Path, help="report three saved passes offline")
    parser.add_argument("source", nargs="?", type=Path, help="workspace_sam.rs from v0.5.18")
    parser.add_argument("output", nargs="?", type=Path, help="new JSON file for measurements and responses")
    args = parser.parse_args()
    base = json.loads((NOTES / "V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json").read_text())
    refs = base["runs"]["plain"][args.model]["rows"]
    if args.medians:
        if args.source or args.output:
            parser.error("--medians takes only three pass files after the model")
        return report(refs, [json.loads(path.read_text()) for path in args.medians])
    if not args.source or not args.output:
        parser.error("measurement requires source and output")
    source = args.source.read_bytes()
    if sha(source) != base["source_sha256"]:
        parser.error("source SHA-256 differs from the Wave 5 input")
    prompts = json.loads((NOTES / base["manifest"]).read_text())["prompts"]
    rows = []
    with args.output.open("x") as out:
        start = MODES.index(args.first)
        for mode in MODES[start:] + MODES[:start]:
            for ref in refs:
                case = ref["case"]
                body = request_body(prompts, source.decode(), case, mode)
                if mode == "strict" and sha(body) != ref["request_sha256"]:
                    raise ValueError(f"Request hash mismatch for {case}")
                rows.append(measure(body, mode, case))
        # Store in canonical order while retaining actual run order.
        for index, row in enumerate(rows):
            row["sequence"] = index
        rows.sort(key=lambda row: MODES.index(row["mode"]))
        json.dump(rows, out, indent=2)
        out.write("\n")

    report(refs, [rows])


def report(refs, passes):
    passed = ordered = within_noise = 0
    if any(len(rows) != len(refs) * len(MODES) for rows in passes):
        raise ValueError("Incomplete tier pass")
    for i, ref in enumerate(refs):
        triples = [rows[i::len(refs)] for rows in passes]
        for triple in triples:
            for mode, row in zip(MODES, triple):
                if row["mode"] != mode or row["case"] != ref["case"]:
                    raise ValueError("Unexpected tier or case order")
        samples = [[r["timings"]["predicted_per_second"] for r in group]
                   for group in zip(*triples)]
        rates = [median(group) for group in samples]
        same = all(triple[0][k] == ref[k] for triple in triples
                   for k in ("request_sha256", "sha256", "finish", "usage"))
        passed += same
        ordered += rates[0] <= rates[1] <= rates[2]
        within_noise += all(
            a <= b or (b >= 0.97 * a and min(left) <= max(right))
            for a, b, left, right in zip(rates, rates[1:], samples, samples[1:])
        )
        print(ref["case"], *(f"{v:.1f}" for v in rates), "match" if same else "MISMATCH")
    print(f"Strict matches {passed}/{len(refs)}, ordered decode rates {ordered}/{len(refs)}")
    if len(passes) > 1:
        print(f"Ordered or within 3% with overlapping ranges: {within_noise}/{len(refs)}")
    if passed != len(refs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
