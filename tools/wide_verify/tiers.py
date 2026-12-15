"""Replay the 16 CPU tier smoke cases against a dedicated local server."""

import argparse
import hashlib
import json
import time
import urllib.request


def cases(qwen):
    source = "".join(f"pub const INDEX_{i:02}: usize = {i};\n" for i in range(22))
    edit = "Copy the Rust file exactly, changing only INDEX_06 to LAST.\n"
    edit += source + "\nEdited Rust file:\n"
    yield "cold", edit, 144, []
    yield "warm", edit, 144, []
    yield "prose", "A good explanation of why the ocean appears blue starts with", 64, []
    yield "rust", (
        "Complete the Rust function with the expression a + b.\n"
        "pub fn add(a:i32,b:i32)->i32 {\n    a"
    ), 16, ["}"]
    yield "json", (
        'Return JSON only for the weather tool with city Oslo.\n'
        '{"name":"weather","arguments":{"city":'
    ), 24, ["}}"]
    if qwen:
        yield "code", "Write a Python function for binary search.\ndef binary_search(items, target):\n", 80, []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=18847)
    parser.add_argument("--plain", action="store_true")
    parser.add_argument("--qwen", action="store_true")
    args = parser.parse_args()

    def query(**body):
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/completion",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=200) as response:
            return json.load(response)

    query(prompt="A single word for the color of grass is", n_predict=8,
          temperature=0, cache_prompt=False)
    if args.qwen:
        time.sleep(12)
    modes = ["strict"] if args.plain else ["strict", "fast", "turbo"]
    for rotation in range(len(modes)):
        for tier in modes[rotation:] + modes[:rotation]:
            for name, prompt, limit, stop in cases(args.qwen):
                start = time.monotonic()
                result = query(
                    model="lab" if tier == "strict" else "lab:" + tier,
                    prompt=prompt, n_predict=limit, temperature=0,
                    cache_prompt=name in ("cold", "warm"), stop=stop,
                )
                wall = time.monotonic() - start
                if result["timings"]["mode"] != tier:
                    raise ValueError("server did not select requested tier")
                content = result["content"]
                print(json.dumps({
                    "tier": tier, "case": name, "rotation": rotation,
                    "wall_ms": round(wall * 1000, 3),
                    "sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "content": content, "timings": result["timings"],
                }), flush=True)


if __name__ == "__main__":
    main()
