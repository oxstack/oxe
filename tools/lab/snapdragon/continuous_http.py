"""Check a dedicated Qwen4 server using greedy SSE, wall time and exact token IDs."""

import argparse
import concurrent.futures
import hashlib
import http.client
import json
from pathlib import Path
import threading
import time

PREFIX = (
    "Review this repository as a systems engineer. Give a patch and a test.\n"
    "pub fn take(queue: &mut Vec<u32>) -> Option<u32> { queue.pop() }\n"
    "pub fn push(queue: &mut Vec<u32>, n: u32) { queue.push(n) }\n"
)
SHARED = [PREFIX + "Focus on " + topic + ".\n" for topic in (
    "fairness", "capacity", "FIFO order", "cancellation",
    "empty reads", "metrics", "overflow", "backpressure",
)]
UNRELATED = [
    "Describe how plate tectonics affects the distribution of volcanic islands in the Pacific. Include a detailed sequence of observations a geologist could make during a research cruise.\n",
    "Write a Python program to sort a stream of timestamped events using a bounded heap. Explain its complexity and include tests for duplicates and empty iterators.\n",
    "Plan a vegetable garden in a cold climate. Explain how to select plants, prepare the soil and keep seedlings warm through late spring frosts. Give a weekly schedule.\n",
    "A museum is arranging paintings into three exhibitions. Give a detailed lighting design for a room of watercolors, taking into account the effect of daylight and shadows.\n",
    "Explain the effect of humidity on a loaf of bread while it bakes. Compare steam injection and a covered pot, and give a step by step recipe for each approach.\n",
    "Design a timetable for a railway with three terminal stations, one crossing loop and an hourly service. Calculate an example and explain where departures might be delayed.\n",
    "Show how to prove by induction that the sum of the first n odd positive integers equals the square of n. Give two geometric illustrations using small square tiles.\n",
    "What instruments do astronomers use to detect exoplanets? Compare radial velocity and transit measurements for a small planet orbiting a nearby star. Include a worked example.\n",
]


def run(port, prompts, lengths, cancel=None):
    barrier = threading.Barrier(len(prompts))

    def request(i):
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        payload = json.dumps(dict(
            model="qwen4:strict", oxe_mode="strict", prompt=prompts[i], n_predict=lengths[i],
            temperature=0, repeat_penalty=1, cache_prompt=False, speculative=False,
            return_tokens=True, stream=True, ignore_eos=True,
        ))
        barrier.wait()
        start = time.monotonic()
        frames = []
        try:
            conn.request("POST", "/completion", payload, {"Content-Type": "application/json"})
            with conn.getresponse() as response:
                if response.status != 200:
                    raise RuntimeError(f"HTTP {response.status}")
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    frame = json.loads(line[6:])
                    if "error" in frame:
                        raise RuntimeError("SSE generation failed")
                    if frame["stop"]:
                        t = frame["timings"]
                        ids = frame["tokens"]
                        if t["mode"] != "strict" or t["cache_n"] or len(ids) != lengths[i]:
                            raise ValueError("unexpected mode, cache hit or completion length")
                        return start, time.monotonic(), frames, ids, t["prompt_n"]
                    frames.append((time.monotonic(), frame["tokens_predicted"]))
                    if i == cancel and len(frames) == 3:
                        return start, time.monotonic(), frames, None, None
                raise RuntimeError("incomplete SSE response")
        finally:
            conn.close()

    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(request, range(len(prompts))))


def report(name, rows, reference):
    start = min(r[0] for r in rows)
    wall = max(r[1] for r in rows) - start
    tokens = 0
    for i, ((_, _, _, ids, _), expected) in enumerate(zip(rows, reference, strict=True)):
        if ids is not None:
            if ids != expected[:len(ids)]:
                index = next(j for j, token in enumerate(ids) if j >= len(expected) or token != expected[j])
                raise ValueError(f"{name} B={len(rows)} client {i} differs from solo at token {index}")
            tokens += len(ids)
    # Count only tokens received while every client is decoding. The
    # end-to-end result above includes queueing, every prefill and the tail.
    begin = max(r[2][0][0] for r in rows)
    end = min(r[2][-1][0] for r in rows)
    overlap = 0
    if end > begin:
        for _, _, frames, _, _ in rows:
            a = max(n for t, n in frames if t <= begin)
            b = max(n for t, n in frames if t <= end)
            overlap += b - a
    if not overlap and "-" not in name:
        raise ValueError("clients did not decode concurrently")
    print(json.dumps(dict(
        case=name, clients=len(rows), wall_s=round(wall, 3),
        aggregate_tps=round(tokens / wall, 3), output_tokens=tokens,
        lengths=[len(r[3]) if r[3] is not None else None for r in rows],
        latency_s=[round(r[1] - r[0], 3) for r in rows],
        ttft_s=[round(r[2][0][0] - r[0], 3) for r in rows],
        concurrent_decode_tps=round(overlap / (end - begin), 3) if overlap else None,
        concurrent_tokens=overlap,
        prompt_tokens=[r[4] for r in rows],
        digest=hashlib.sha256(json.dumps([r[3] for r in rows]).encode()).hexdigest(),
    )), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("port", type=int)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--max-batch", type=int, choices=(2, 4, 8), default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--solo", action="store_true")
    modes.add_argument("--references", type=Path,
                        help="write solo token IDs from an independent server")
    modes.add_argument("--check", type=Path,
                        help="compare against saved solo token IDs")
    args = parser.parse_args()
    if args.port == 8090 or not 1024 <= args.port <= 65535 or args.tokens < 8:
        parser.error("use a dedicated test port and at least eight output tokens")
    n = args.tokens
    expected = json.loads(args.check.read_text()) if args.check else {}
    saved = {}
    run(args.port, ["Warm up the decoder.\n"], [4])
    for name, prompts in [("shared", SHARED), ("unrelated", UNRELATED)]:
        count = 1 if args.solo or args.check else len(prompts)
        solo = [run(args.port, [p], [n])[0] for p in prompts[:count]]
        saved[name] = [r[3] for r in solo]
        reference = expected[name] if args.check else saved[name]
        report(name, solo[:1], reference[:1])
        if args.solo or args.references:
            continue
        widths = [width for width in (2, 4, 8) if width <= args.max_batch]
        for width in widths:
            rows = run(args.port, prompts[:width], [n] * width)
            report(name, rows, reference[:width])
            conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=10)
            try:
                conn.request("GET", "/status")
                if json.load(conn.getresponse()).get("batch_peak_active", 0) < width:
                    raise ValueError(f"server did not pack {width} active requests")
            finally:
                conn.close()

        # A disconnect at B=1 must not poison the next request. At B=2
        # test uneven lengths separately so one long survivor always runs.
        for width in [1, *widths]:
            lengths = [n] * width
            if width >= 4:
                lengths[2] = 5
            cancel = min(1, width - 1)
            rows = run(args.port, prompts[:width], lengths, cancel=cancel)
            if rows[cancel][3] is not None:
                raise ValueError("disconnect was not injected")
            report(name + "-cancel", rows, reference[:width])
            if width == 2:
                rows = run(args.port, prompts[:2], [n, 5])
                report(name + "-uneven", rows, reference[:2])
    if args.references:
        args.references.write_text(json.dumps(saved))


if __name__ == "__main__":
    main()
