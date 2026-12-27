#!/usr/bin/env python3
"""Run one arm per server process by default. Emit one JSON record per response."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import threading
import urllib.request


def temperature():
    return max(int(p.read_text()) for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"))


def admit_process(capped):
    group = Path("/proc/self/cgroup").read_text().strip().removeprefix("0::/")
    scope = Path("/sys/fs/cgroup") / group

    def limit(name):
        try:
            return (scope / name).read_text().split()
        except OSError:
            return []

    if limit("memory.swap.max") != ["0"]:
        raise RuntimeError("expected MemorySwapMax=0")
    if capped and limit("cpu.max") != ["640000", "100000"]:
        raise RuntimeError("expected CPUQuota=640% with a 100 ms period")
    deadline = time.monotonic() + 180
    while temperature() > 58500:
        if time.monotonic() > deadline:
            raise TimeoutError("process cooldown")
        time.sleep(0.5)


def guard_temperature(server, shutdown):
    # Independent of request timing. Discard the whole arm if the server
    # needed help cooling, even if it eventually returned a valid response.
    peak = 0
    paused = False
    try:
        while server.poll() is None:
            current = temperature()
            peak = max(peak, current)
            if not paused and current >= 88500:
                server.send_signal(signal.SIGSTOP)
                paused = True
            elif paused and current <= 67500:
                server.send_signal(signal.SIGCONT)
                paused = False
            if shutdown.wait(0.1):
                break
    except (OSError, ValueError):
        server.terminate()
        raise
    finally:
        if paused:
            server.send_signal(signal.SIGCONT)
    print("PROCESS PEAK", peak, file=sys.stderr, flush=True)
    if peak >= 88500:
        raise RuntimeError("external cooling required, discard this arm")


def sensor_paths():
    paths = {}
    for label in Path("/sys/class/hwmon").glob("hwmon*/power*_label"):
        name = label.read_text().strip()
        for key, prefix in (("system_uW", "Total System Power"),
                            ("p_uW", "P-cluster "), ("e_uW", "E-cluster ")):
            if name.startswith(prefix):
                paths[key] = label.with_name(label.name.replace("_label", "_input"))
    for cpu, key in ((4, "p_kHz"), (0, "e_kHz")):
        paths[key] = Path(f"/sys/devices/system/cpu/cpufreq/policy{cpu}/scaling_cur_freq")
    return paths


def cache_snapshot(pid, caches):
    # fincore measures the page cache for the entire repacked file, including
    # pages the current mapping has not touched. Report storage reads separately.
    resident = size = 0
    for path in caches:
        fields = subprocess.check_output(
            ["fincore", "--noheadings", "--bytes", "--output", "RES,SIZE", path])
        r, s = map(int, fields.split())
        resident += r
        size += s
    io = dict(line.split() for line in Path(f"/proc/{pid}/io").read_text().splitlines())
    return dict(resident=resident, size=size, read_bytes=int(io["read_bytes:"]))


def swap_snapshot():
    data = {}
    for path, fields in (("/proc/meminfo", ("SwapTotal", "SwapFree", "MemAvailable")),
                         ("/proc/vmstat", ("pswpin", "pswpout", "oom_kill"))):
        for line in Path(path).read_text().splitlines():
            key, value, *_ = line.split()
            if key.rstrip(":") in fields:
                data[key.rstrip(":")] = int(value)
    if data["SwapTotal"] != 0:
        raise RuntimeError("qualification requires no configured swap")
    return data


def warm_file(path):
    # Stream into the reclaimable page cache, never pin weights in anonymous RAM.
    with open(path, "rb") as file:
        buf = bytearray(4 << 20)
        while file.readinto(buf):
            pass


def run(args, arm, resident_arms=None):
    launch = swap_snapshot()
    sensors = sensor_paths() if args.sensors else {}
    session = "wave7"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    prefill_cpus = ",".join(map(str, [4, 5, 6, 7] + list(range(args.prefill_e))))
    cmd = [
        args.server, "--host", "127.0.0.1", "--port", str(port),
        "--alias", "lab", "--fast-alias", "lab:fast", "--turbo-alias", "lab:turbo",
        "--engine", "oxe", "--model", args.target, "--ctx-size", str(args.context),
        "--no-idle-reprefill",
    ]
    if not args.auto_pools:
        cmd.extend(["--oxe-cpus", "4,5,6,7", "--oxe-prefill-cpus", prefill_cpus])
    if args.ubatch:
        cmd.extend(["--ubatch-size", str(args.ubatch)])
    auto_mini = (args.model == "mini" and args.long and not args.dspark
                 and Path(args.target).parent == Path(args.draft).parent)
    if arm == "plain":
        cmd.extend(["--spec-type", "none"])
    # SAM-15 uses automatic companion selection under memory pressure.
    # An explicit draft path or depth would suppress that policy.
    elif not (args.sam or auto_mini):
        spec = "draft-dflash2" if args.model == "nano" else "draft-dspark"
        cmd.extend(["--draft-model", args.draft, "--spec-type", spec, "--spec-draft-n-max", "7"])
    env = dict(os.environ, OXE_FORGE_DISPATCH="off", OXE_WEIGHTS="file", OXE_THERMAL_PACE="auto",
               OXE_FORBID_FALLBACK="1", OXE_BATCH_MAX_SEQS="1")
    env.pop("OXE_FORGE_PROFILE", None)
    if args.shadow:
        env["OXE_SHADOW_STRICT"] = "on"

    def metrics():
        with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
            return {line.split()[0].decode()[4:-6]: int(line.split()[1]) for line in response
                    if line.startswith((b"oxe_thermal_", b"oxe_prefill_"))
                    and line.split()[0].endswith(b"_total")}

    def check_fallbacks():
        with urllib.request.urlopen(url + "/props", timeout=10) as response:
            props = json.load(response)
        if props["speculative"]["fallback"] or props["fitq_scalar_fallbacks"]:
            raise RuntimeError("backend fallback reported")

    def request(case, prompt, *, cool=True, completion=False):
        long_prompt = case == "4K" or case.startswith("screen-")
        alias = "lab" if case == "prime" or arm in ("plain", "strict") else "lab:" + arm
        body = dict(messages=[dict(role="user", content=prompt)], model=alias,
                    cache_prompt=case == "warm", max_tokens=96, temperature=0.,
                    stream=False, chat_template_kwargs=dict(enable_thinking=False))
        endpoint = "/completion" if completion else "/v1/chat/completions"
        if completion:
            body = dict(prompt, model=alias)
        req = urllib.request.Request(url + endpoint, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Oxe-Session": session})
        before = metrics()
        start_vm = swap_snapshot()
        # Use the same sample for the launch gate and the recorded
        # temperature. Preparing the request can cross a sensor update.
        deadline = time.monotonic() + 180
        peak = start_mc = temperature()
        while cool and start_mc > (args.launch_mc if long_prompt else args.decode_mc):
            if time.monotonic() > deadline:
                raise TimeoutError("cooldown")
            time.sleep(0.1)
            peak = start_mc = temperature()
        done = threading.Event()

        # Record busy efficiency CPUs from per-thread execution time. Ignore
        # tiny scheduling bursts and threads which exit during the sample.
        efficiency_samples = [0] * 5
        samples = {key: [0, 0] for key in sensors}

        def sample():
            nonlocal peak
            previous = {}
            while not done.wait(0.25):
                peak = max(peak, temperature())
                for key, path in sensors.items():
                    try:
                        samples[key][0] += int(path.read_text())
                        samples[key][1] += 1
                    except (ValueError, OSError):
                        continue
                if args.prefill_e:
                    active = set()
                    for stat in Path(f"/proc/{server.pid}/task").glob("*/stat"):
                        try:
                            fields = stat.read_text().rsplit(")", 1)[1].split()
                        except FileNotFoundError:
                            continue
                        cpu = int(fields[36])
                        ticks = int(fields[11]) + int(fields[12])
                        if cpu < 4 and ticks - previous.get(stat, ticks) >= os.sysconf("SC_CLK_TCK") / 10:
                            active.add(cpu)
                        previous[stat] = ticks
                    efficiency_samples[len(active)] += 1

        def major_faults():
            # Field 12 follows the parenthesized comm, which may contain spaces.
            stat = Path(f"/proc/{server.pid}/stat").read_text()
            return int(stat.rsplit(")", 1)[1].split()[9])

        if args.residency:
            cache_before = cache_snapshot(server.pid, caches)
        initial_faults = major_faults()
        monitor = threading.Thread(target=sample)
        monitor.start()
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=1200) as response:
                result = json.load(response)
        finally:
            elapsed = time.monotonic() - start
            done.set()
            monitor.join()
        peak = max(peak, temperature())
        faults = major_faults() - initial_faults
        if args.residency:
            cache_after = cache_snapshot(server.pid, caches)
        end_vm = swap_snapshot()
        if any(end_vm[key] != launch[key] for key in ("pswpin", "pswpout", "oom_kill")):
            raise RuntimeError("swap traffic or OOM during run")
        status = Path(f"/proc/{server.pid}/status").read_text().splitlines()
        memory = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in status
                  if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:", "RssAnon:", "RssFile:"))}
        with urllib.request.urlopen(url + "/status", timeout=10) as response:
            shadow = json.load(response)["shadow_strict"]
        after = metrics()
        check_fallbacks()
        delta = {k: v - before[k] for k, v in after.items()}
        choice = result if completion else result["choices"][0]
        answer = choice["content"] if completion else choice["message"]["content"]
        if completion and len(result["tokens"]) != body["n_predict"]:
            raise RuntimeError("unexpected completion length")
        if memory.get("VmSwap") != 0 or result["timings"]["mode"] != (
                "strict" if alias == "lab" else arm):
            raise RuntimeError("swap or wrong alias")
        if long_prompt:
            timing = result["timings"]
            if timing["cache_n"] or timing["prefill_team_width"] != 4 + args.prefill_e:
                raise RuntimeError("unexpected prefill reuse or team")
            if completion and timing["prompt_n"] != args.rows:
                raise RuntimeError("unexpected prefill length")
            if not completion and answer.strip().lower().rstrip(".") != "compass":
                raise RuntimeError("wrong inventory result")
        if shadow["fallbacks"]:
            raise RuntimeError("shadow fallback")
        digest = hashlib.sha256(answer.encode()).hexdigest()
        record = dict(conditioning=conditioning, server_ubatch=server_ubatch,
                      file_warmup=not args.no_warm, server_warm_bytes=server_warm_bytes,
                      thermal_pauses=after["thermal_pauses"], major_faults=faults,
                      counters=delta, start_mC=start_mc, vm_start=start_vm, vm_end=end_vm,
                      forbid_fallback=True, auto_pools=args.auto_pools,
                      ev_depth=env.get("OXE_EV_DEPTH"), replay_k14=env.get("OXE_M2_REPLAY_K14"),
                      ctx=args.context, ubatch=args.ubatch, pi_c=env.get("OXE_THERMAL_PI_TARGET_C"),
                      drafter=("none" if arm == "plain" else "SAM-15" if sam else
                               "DSpark-7" if args.model == "mini" else "DFlash2-7"),
                      fixture="archive" if completion else "chat",
                      prefill_cpus=prefill_cpus, efficiency_samples=efficiency_samples, memory_bytes=memory, peak_mC=peak, wall_s=elapsed, shadow=shadow,
                      model=args.model, arm=arm, case=case, answer=answer,
                      finish=choice.get("finish_reason", choice.get("stop_type")), sha256=digest)
        if completion:
            record["tokens"] = result["tokens"]
        if args.residency:
            record.update(cache_before=cache_before, cache_after=cache_after)
        if sensors:
            record["sensors"] = {k: dict(mean=total / count, samples=count)
                                 for k, (total, count) in samples.items() if count}
        for key in ("prefill_pause_ns", "prefill_chunks", "prefill_team_width",
                    "wall_prefill_tps", "compute_prefill_tps", "prompt_ms", "predicted_ms", "prompt_n", "cache_n", "predicted_n", "prompt_per_second",
                    "predicted_per_second", "draft_n", "draft_n_accepted"):
            record[key] = result["timings"].get(key)
        print(json.dumps(record), flush=True)
        if args.shadow and not shadow["rows"]:
            raise RuntimeError("empty shadow probe")
        return record

    def conversation():
        # Keep generated IDs verbatim. Retokenizing decoded text can silently
        # change the prefix at a turn boundary. Prepare all suffixes up front.
        suffixes = []
        for question in (
            "How does a seed start growing?",
            "What role does water play?",
            "How do the first leaves help?",
            "How can I tell when to transplant the seedling?",
        ):
            content = ("\n\n" if suffixes else "") + f"Question: {question}\nAnswer:"
            body = json.dumps(dict(content=content, add_special=not suffixes)).encode()
            req = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as response:
                suffixes.append(json.load(response)["tokens"])
        history = []
        for turn, suffix in enumerate(suffixes, 1):
            history.extend(suffix)
            body = dict(prompt=history, temperature=0, n_predict=32, ignore_eos=True,
                        cache_prompt=turn > 1, return_tokens=True)
            row = request(f"turn-{turn}", body, cool=turn == 1, completion=True)
            if (row["cache_n"] > 0) != (turn > 1):
                raise RuntimeError("unexpected multi-turn prefix reuse")
            history.extend(row["tokens"])

    if args.thermal_guard:
        admit_process(args.model == "nano" and not args.short)
    log = tempfile.TemporaryFile()
    server = subprocess.Popen(cmd, env=env, stderr=log)
    guard = None
    try:
        if args.thermal_guard:
            shutdown = threading.Event()
            pool = ThreadPoolExecutor(max_workers=1)
            guard = pool.submit(guard_temperature, server, shutdown)
        deadline = time.monotonic() + 180
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/health", timeout=3):
                    break
            except OSError:
                time.sleep(0.3)
        else:
            raise RuntimeError("server unavailable")
        # /props currently classifies depths above eight as inactive.
        # Verify the actual driver and depth before collecting any samples.
        startup = os.pread(log.fileno(), 1 << 20, 0).decode(errors="replace")
        order = ", ".join(prefill_cpus.split(","))
        if f"decode 4 threads [4, 5, 6, 7], prefill {4 + args.prefill_e} threads [{order}]" not in startup:
            raise RuntimeError("unexpected CPU pools")
        batch = re.search(r"ubatch (\d+)", startup)
        server_ubatch = int(batch[1]) if batch else args.ubatch
        if args.ubatch and server_ubatch != args.ubatch:
            raise RuntimeError("microbatch override ignored")
        warmed = re.search(r"warmed (\d+) bytes of mapped weights", startup)
        server_warm_bytes = int(warmed[1]) if warmed else 0
        sam = args.sam or (auto_mini and "SAM lossless speculation on" in startup)
        if arm == "plain":
            expected = "mtp depth=0 "
        elif sam:
            expected = "SAM lossless speculation on (sam=true, sam_max 15,"
        else:
            expected = "head_cache=" + ("dflash2:" if args.model == "nano" else "dspark:")
            if "mtp depth=7 " not in startup:
                raise RuntimeError("unexpected speculative depth")
        if expected not in startup or "OXE_FORBID_FALLBACK=1" not in startup:
            raise RuntimeError("unexpected draft driver or missing guard")
        check_fallbacks()
        if args.residency or not args.no_warm:
            # Warm only the repacked weight caches actually mapped by this
            # process. The source GGUF can be larger than the remaining RAM.
            caches = set()
            for line in Path(f"/proc/{server.pid}/maps").read_text().splitlines():
                fields = line.split(maxsplit=5)
                if len(fields) == 6 and fields[5].endswith(".bin") and "-w1-" in fields[5]:
                    caches.add(fields[5])
            if not caches:
                raise RuntimeError("no mapped weight cache")
        if not args.no_warm:
            if arm != "plain" and not sam:
                warm_file(args.draft)
            for cache in sorted(caches):
                warm_file(cache)
        conditioning = False
        if args.shadow:
            # An ordinary strict prime would leave a nonempty cache and skip the probe.
            request("shadow", "Return only the word Ready.")
            return
        arms = resident_arms or [arm]
        # Distinct relaxed routes can touch different experts. Warm each
        # short arm once and retain the labelled responses in the receipt.
        warm = list(dict.fromkeys(arms)) if args.short else arms[:1]
        warm *= args.condition if args.short or args.archive else 0
        for index, arm in enumerate([*warm, *arms]):
            conditioning = index < len(warm)
            # Independent workspace SAM history per arm on one resident engine.
            if resident_arms or args.condition:
                session = f"resident-{index}"
            request("prime", "Return only the word Ready.")
            if args.archive:
                fixtures = Path(__file__).resolve().parents[3] / "docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.json"
                inputs = json.loads(fixtures.read_text())["inputs"]
                if not args.short:
                    prefill = inputs["prefill"]
                    prefill["prompt"] = prefill["prompt"][:args.rows]
                    case = "4K" if args.rows == 4096 else f"screen-{args.rows}"
                    request(case, prefill, completion=True)
                if not args.long:
                    for case in ("prose", "code", "cold", "warm"):
                        request(case, inputs[case], completion=True)
                    if args.turns:
                        conversation()
                continue
            if not (args.long or args.sweep or args.sustained):
                request("prose", "Explain in one short sentence why ice is slippery.")
                request("code", "Write a Rust function double that doubles an i32. Return only the function, no markdown.")
                edit = "Rename inc to add_one. Output only the updated Rust function.\nfn inc(x: i32) -> i32 { x + 1 }"
                request("cold", edit)
                request("warm", edit)
                if args.summary:
                    request("summary", "Summarize in one sentence. The bridge closed on Monday for "
                            "maintenance. Buses used the north road for two days. The bridge "
                            "reopened on Wednesday and buses resumed their usual route.")
        if not args.short and not args.archive:
            # Keep complete inventory records and leave room for the chat template.
            items = ["cups", "bowls", "plates", "forks", "spoons", "bottles", "mugs"]
            records = [f"Box {i} contains {i * 17 % 89 + 1} {items[i % len(items)]} on shelf {i % 41}."
                       for i in range(1, 513)]
            def inventory(count):
                return ("Read this inventory.\n" + "\n".join(records[:count]) +
                        "\nThe final box contains a compass.\n\n"
                        "What is inside the final box? Answer with one word only.")
            lo, hi = 0, len(records)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                body = json.dumps({"content": inventory(mid)}).encode()
                req = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as response:
                    size = len(json.load(response)["tokens"])
                if size <= (4120 if args.sustained else 4080):
                    lo = mid
                else:
                    hi = mid
            if args.sweep or args.sustained:
                # No cooldown or cache reuse within or between passes. Record
                # actual token counts including model-specific chat templates.
                lengths = (4096,) if args.sustained else (128, 512, 1024, 2048, 4096)
                for cycle in range(2):
                    for length in lengths:
                        request(f"sweep-{cycle}-{length}", inventory(lo * length // 4096), cool=False)
            else:
                for i in range(args.condition):
                    conditioning = True
                    request("4K", inventory(lo))
                    session = f"inventory-{i}"
                    request("prime", "Return only the word Ready.")
                conditioning = False
                request("4K", inventory(lo))
    finally:
        if server.poll() is None:
            server.terminate()
        if guard is not None:
            # Release a suspended child before waiting for clean shutdown.
            shutdown.set()
            pool.shutdown()
        status = server.wait()
        log.seek(0)
        while chunk := log.read(65536):
            sys.stderr.buffer.write(chunk)
        log.close()
        if guard is not None:
            guard.result()
        if status not in (0, -15):
            raise RuntimeError(f"server exited with status {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["nano", "mini"])
    parser.add_argument("target")
    parser.add_argument("draft")
    parser.add_argument("--server", default="target/release/oxe-server")
    parser.add_argument("--ubatch", type=int, choices=(64, 128, 256, 512, 1024),
                        help="omit to use the server default")
    parser.add_argument("--auto-pools", action="store_true",
                        help="exercise automatic server CPU selection and check peak width")
    parser.add_argument("--launch-mc", type=int, default=55000)
    parser.add_argument("--decode-mc", type=int, default=68500)
    parser.add_argument("--thermal-guard", action="store_true",
                        help="verify W4.3 scope limits, gate startup and reject externally cooled runs")
    draft = parser.add_mutually_exclusive_group()
    draft.add_argument("--sam", action="store_true",
                       help="require memory-pressure SAM-15 with a discoverable companion")
    draft.add_argument("--dspark", action="store_true",
                       help="force DSpark-7 even for long MiniCPM5 prompts")
    parser.add_argument("--condition", action="count", default=0,
                        help="label a warmup per short alias or one long prompt per occurrence")
    parser.add_argument("--residency", action="store_true",
                        help="record full weight file residency via fincore and server storage reads")
    parser.add_argument("--no-warm", action="store_true", help="skip file-cache warmup")
    parser.add_argument("--sensors", action="store_true",
                        help="sample system and cluster power and frequencies across each HTTP request")
    parser.add_argument("--archive", action="store_true", help="replay v0.9.9 completion bodies")
    parser.add_argument("--turns", action="store_true",
                        help="append four back-to-back 32-token turns to --short --archive")
    parser.add_argument("--rows", type=int, choices=(512, 1024, 2048, 4096), default=4096,
                        help="truncate the archived prefill for screening")
    parser.add_argument("--prefill-e", type=int, choices=(0, 2, 4), default=4,
                        help="add efficiency cores to the four performance cores during prefill")
    parser.add_argument("--resident", action="store_true",
                        help="share a draft process across arms with separate sessions")
    parser.add_argument("--context", type=int, choices=(512, 4352, 16384), default=4352,
                        help="use a smaller KV allocation for short requests")
    parser.add_argument("--summary", action="store_true",
                        help="append a short summary to each set of decode requests")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sustained", action="store_true",
                       help="two consecutive uncached inventory requests above 4096 tokens")
    group.add_argument("--short", action="store_true")
    group.add_argument("--long", action="store_true")
    group.add_argument("--shadow", action="store_true",
                       help="probe relaxed aliases on empty caches and require shadow rows")
    group.add_argument("--sweep", action="store_true",
                       help="two uninterrupted variable-length inventory passes per arm")
    parser.add_argument("--arms", nargs="+", choices=["plain", "strict", "fast", "turbo"],
                        default=None)
    options = parser.parse_args()
    if options.auto_pools and options.prefill_e != 4:
        parser.error("--auto-pools expects all four efficiency cores")
    if (options.sam or options.dspark) and options.model != "mini":
        parser.error("--sam and --dspark require mini")
    if options.archive and (options.shadow or options.summary or options.sustained or options.sweep):
        parser.error("--archive requires standard, short or long requests")
    if options.turns and not (options.short and options.archive):
        parser.error("--turns requires --short --archive")
    if options.rows != 4096 and not (options.archive and options.long):
        parser.error("--rows requires --archive --long")
    if options.context == 512 and not options.short:
        parser.error("the smaller context requires --short")
    if options.arms is None:
        options.arms = ("fast turbo turbo fast" if options.shadow else
                        "plain strict fast turbo turbo fast strict").split()
    if options.shadow and any(arm in ("plain", "strict") for arm in options.arms):
        parser.error("--shadow requires relaxed arms")
    if options.condition and not (options.short or options.archive or options.long):
        parser.error("--condition requires --short, --archive or --long")
    if options.resident:
        if not (options.short or options.archive) or "plain" in options.arms[1:]:
            parser.error("--resident requires --short or --archive and allows plain first only")
        if options.arms[0] == "plain":
            run(options, "plain")
        arms = [mode for mode in options.arms if mode != "plain"]
        if arms:
            run(options, arms[0], arms)
    else:
        for mode in options.arms:
            run(options, mode)
