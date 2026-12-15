"""Replay the Wave 5 chat workload against one running oxe-server. Python 3.10+."""

import argparse
import hashlib
import json
from pathlib import Path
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
    parser.add_argument("source", type=Path, help="workspace_sam.rs from v0.5.18")
    parser.add_argument("output", type=Path, help="new JSON file for measurements and responses")
    args = parser.parse_args()
    source = args.source.read_bytes()
    base = json.loads((NOTES / "V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json").read_text())
    if sha(source) != base["source_sha256"]:
        parser.error("source SHA-256 differs from the Wave 5 input")
    prompts = json.loads((NOTES / base["manifest"]).read_text())["prompts"]
    refs = base["runs"]["plain"][args.model]["rows"]
    rows = []
    with args.output.open("x") as out:
        for mode in MODES:
            for ref in refs:
                case = ref["case"]
                body = request_body(prompts, source.decode(), case, mode)
                if mode == "strict" and sha(body) != ref["request_sha256"]:
                    raise ValueError(f"Request hash mismatch for {case}")
                rows.append(measure(body, mode, case))
        json.dump(rows, out, indent=2)
        out.write("\n")

    passed = ordered = 0
    for i, ref in enumerate(refs):
        triple = rows[i::len(refs)]
        rates = [r["timings"]["predicted_per_second"] for r in triple]
        same = all(triple[0][k] == ref[k] for k in ("sha256", "finish", "usage"))
        passed += same
        ordered += rates[0] <= rates[1] <= rates[2]
        print(ref["case"], *(f"{v:.1f}" for v in rates), "match" if same else "MISMATCH")
    print(f"Strict matches {passed}/{len(refs)}, ordered decode rates {ordered}/{len(refs)}")
    if passed != len(refs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
