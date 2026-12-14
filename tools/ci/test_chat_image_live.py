"""Attended test. Run in an exclusive MemorySwapMax=0 scope with port 8090 free.

Pass a dedicated oxe serve config, chat ID, generation ID and output PNG path.
Use a clean cache directory. The caller manages the installed service.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import threading
import time


def request(route, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", 8090, timeout=1800)
    start = time.monotonic()
    try:
        conn.request("GET" if body is None else "POST", "/v1/" + route,
                     None if body is None else json.dumps(body),
                     {"Content-Type": "application/json", "X-Oxe-Session": "astra-test"})
        response = conn.getresponse()
        raw = response.read()
        assert response.status == 200, (response.status, raw[:300])
        print(route, round(time.monotonic() - start, 4), "s", flush=True)
        return json.loads(raw)
    finally:
        conn.close()


def memory(group):
    assert (group / "memory.swap.max").read_text().strip() == "0"
    assert int((group / "memory.swap.current").read_text()) == 0
    peak = group / "memory.swap.peak"
    if peak.exists():
        assert int(peak.read_text()) == 0
    result = {}
    for pid in (group / "cgroup.procs").read_text().split():
        proc = Path("/proc") / pid
        try:
            if (proc / "comm").read_text().strip() != "oxe-server":
                continue
            status = (proc / "status").read_text()
            if "VmRSS:" not in status:  # An exiting worker can still be listed.
                continue
            assert re.search(r"^VmSwap:\s+0 kB", status, re.M)
            result[pid] = int(re.search(r"^VmRSS:\s+(\d+)", status, re.M)[1])
        except (FileNotFoundError, ProcessLookupError):
            continue
    cma = int(re.search(r"CmaFree:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    return result, cma


def cma_pages():
    # Unlike CmaFree, these counters track explicit CMA allocations even
    # when movable page cache occupies otherwise available pool pages.
    root = Path("/sys/kernel/mm/cma/reserved")
    keys = ("available_pages", "alloc_pages_success", "release_pages_success")
    try:
        return {key: int((root / key).read_text()) for key in keys}
    except (FileNotFoundError, PermissionError):
        return {}


def cpu_ticks(pid):
    fields = (Path("/proc") / pid / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[11]) + int(fields[12])


def owns_cdsp(pid):
    try:
        for fd in (Path("/proc") / pid / "fd").iterdir():
            try:
                if fd.readlink().name in {"fastrpc-cdsp", "fastrpc-cdsp-secure"}:
                    return True
            except FileNotFoundError:
                continue
    except FileNotFoundError:
        pass
    return False


def exercise(args, group, log):
    messages = [dict(role="user", content="Remember the project name Astra. Reply only with the single word Astra.")]

    def chat():
        result = request("chat/completions", dict(model=args.chat, messages=messages,
                         temperature=0, max_tokens=64, chat_template_kwargs={"enable_thinking": False}))
        messages.append(result["choices"][0]["message"])
        print(result["timings"], flush=True)
        return result["timings"]

    first = chat()
    print("turn one KiB", memory(group), cma_pages(), flush=True)
    time.sleep(args.warmup)  # Let background expert loading settle.
    before, cma = memory(group)
    pid, = before
    assert owns_cdsp(pid), "Qwen4 did not acquire CDSP"
    print("before KiB", before, cma, cma_pages(), flush=True)
    samples = []
    handed_off = threading.Event()
    done = threading.Event()

    def observe():
        while not done.wait(0.05):
            rss, avail = memory(group)
            if pid in rss and len(rss) == 2:
                other, = set(rss) - {pid}
                assert not owns_cdsp(pid), "chat retained the device during image execution"
                if not samples:
                    print("image start KiB", rss, avail, cma_pages(), flush=True)
                if owns_cdsp(other):
                    handed_off.set()
                samples.append((rss[pid], avail, rss[other], cma_pages().get("available_pages")))

    pool = ThreadPoolExecutor(max_workers=1)
    monitor = pool.submit(observe)
    try:
        image = request("images/generations", dict(model=args.image, size=f"{args.size}x{args.size}",
                        prompt="A red fox in snowy pine trees, watercolor", steps=args.steps, seed=7))
    finally:
        done.set()
        pool.shutdown()
        monitor.result()
    png = base64.b64decode(image["data"][0]["b64_json"], validate=True)
    assert png.startswith(b"\x89PNG\r\n\x1a\n") and struct.unpack(">II", png[16:24]) == (args.size, args.size)
    args.output.write_bytes(png)
    print("PNG SHA-256", hashlib.sha256(png).hexdigest())
    for _ in range(100):
        asleep, free = memory(group)
        if set(asleep) == {pid}:
            break
        time.sleep(0.05)
    assert set(asleep) == {pid} and not owns_cdsp(pid)
    print("image exited KiB", asleep, free, cma_pages(), flush=True)
    if args.idle:
        ticks = cpu_ticks(pid)
        start = time.monotonic()
        time.sleep(args.idle)
        delta = cpu_ticks(pid) - ticks
        cpu = delta / os.sysconf("SC_CLK_TCK") / (time.monotonic() - start)
        print(f"sleep CPU {cpu:.3%} ({delta} ticks)", memory(group), cma_pages(), flush=True)
    messages.append(dict(role="user", content="What is the project name? Reply with one word."))
    second = chat()
    after, free = memory(group)
    print("after KiB", after, free, cma_pages())
    assert set(after) == {pid}
    assert handed_off.is_set() and owns_cdsp(pid), "missing device handoff or wake"
    assert samples and max(row[0] for row in samples) < before[pid]
    print("sleep RSS KiB", min(row[0] for row in samples),
          "peak free CMA KiB", max(row[1] for row in samples),
          "peak image RSS KiB", max(row[2] for row in samples),
          "min available CMA pages", min((row[3] for row in samples if row[3] is not None), default=None))
    log.seek(0)
    match = re.search(r"hibernate pid=(\d+) rss_bytes=(\d+)->(\d+) cache_n=(\d+) elapsed_ms=([\d.]+)", log.read())
    assert match and match[1] == pid and int(match[2]) > int(match[3])
    print(match[0])
    assert second["resume_src"] == "live"
    assert second["cache_n"] == int(match[4]) >= first["prompt_n"] > 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, choices=(256, 512), default=256)
    parser.add_argument("--idle", type=float, default=0, help="seconds to sample sleeping chat CPU")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=12)
    parser.add_argument("config")
    parser.add_argument("chat")
    parser.add_argument("image")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("::/")[1]
    print("baseline KiB", memory(group), cma_pages(), flush=True)
    with tempfile.TemporaryFile(mode="w+") as log:
        host = subprocess.Popen(["target/release/oxe", "serve", "--config", args.config], stderr=log)
        try:
            for _ in range(100):
                assert host.poll() is None
                try:
                    request("models")
                    break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            exercise(args, group, log)
        finally:
            if host.poll() is None:
                host.terminate()
            host.wait(timeout=60)
            print("shutdown KiB", memory(group), cma_pages())
            log.seek(0)
            print(log.read())


if __name__ == "__main__":
    main()
