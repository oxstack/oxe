"""Paired elapsed-time gate. Commands use shell-like quoting, without a shell."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import shlex
import signal
import statistics
import subprocess
import time


def fields(raw, keys):
    values = {}
    for line in raw.splitlines():
        name, _, value = line.partition(':')
        if name in keys:
            values[name] = int(value.split()[0])
    return values


def sensors(root, pattern):
    result = {}
    for path in sorted(root.glob(pattern)):
        try:
            result[int(''.join(filter(str.isdigit, path.relative_to(root).parts[0])))] = int(path.read_text())
        except (OSError, ValueError):
            continue
    return result


def snapshot():
    return dict(thermal_mC=sensors(Path('/sys/class/thermal'), 'thermal_zone*/temp'),
                cpu_kHz=sensors(Path('/sys/devices/system/cpu'), 'cpu*/cpufreq/scaling_cur_freq'),
                memory_KiB=fields(Path('/proc/meminfo').read_text(),
                                  ('MemAvailable', 'SwapFree', 'CmaFree')))


def start(command):
    argv = shlex.split(command)
    if not argv:
        raise ValueError('empty command')
    return subprocess.Popen(argv, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=True)


def live_group_member(pgid, proc_root=Path('/proc')):
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text()
            rest = stat[stat.rfind(')') + 2:].split()
            state, pgrp = rest[0], int(rest[2])
        except (OSError, ValueError, IndexError):
            continue
        if pgrp == pgid and state not in ('Z', 'X'):
            return True
    return False


def group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    proc_root = Path('/proc')
    return live_group_member(pgid, proc_root) if proc_root.is_dir() else True


def drain(proc, grace):
    deadline = time.monotonic() + grace
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        code = proc.wait(timeout=max(0.0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        return None
    while group_alive(proc.pid):
        if time.monotonic() >= deadline:
            return None
        time.sleep(.01)
    return code


def measure(command, timeout, grace):
    before = snapshot()
    begin = time.monotonic()
    status, code = 'launch_error', None
    try:
        proc = start(command)
        try:
            # Avoid wait(timeout)'s exponential polling bias on short commands.
            while proc.poll() is None:
                if time.monotonic() - begin >= timeout:
                    raise subprocess.TimeoutExpired('benchmark', timeout)
                time.sleep(.001)
            code = proc.returncode
            if group_alive(proc.pid):
                drain(proc, grace)
                status = 'undrained'
            else:
                status = 'ok' if code == 0 else 'failed'
        except subprocess.TimeoutExpired:
            code = drain(proc, grace)
            status = 'timeout' if code is not None else 'undrained'
        except BaseException:
            drain(proc, grace)
            raise
    except (OSError, ValueError):
        pass
    return dict(pre=before, seconds=time.monotonic()-begin, post=snapshot(),
                code=code, status=status)


def bootstrap(ratios, seed=2562, draws=5000):
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(ratios, k=len(ratios)))
                   for _ in range(draws))
    return [means[int(draws*.025)], means[math.ceil(draws*.975)-1]]


def matched(pair, limit):
    if limit is None:
        return True
    a, b = (pair[k]['pre']['thermal_mC'] for k in 'AB')
    return bool(a) and a.keys() == b.keys() and all(abs(a[k]-b[k]) <= limit for k in a)


def valid_arm(arm):
    seconds = arm.get('seconds')
    return (arm.get('status') == 'ok'
            and isinstance(seconds, (int, float))
            and not isinstance(seconds, bool)
            and math.isfinite(seconds)
            and seconds > 0)


def gate(pairs, limit=None):
    valid = [p for p in pairs if set(p) == {'A', 'B'}
             and all(valid_arm(x) for x in p.values()) and matched(p, limit)]
    result = dict(planned=len(pairs), valid=len(valid), rejected=len(pairs)-len(valid),
                  promote=False)
    if valid:
        log_ratios = [math.log(p['A']['seconds']/p['B']['seconds']) for p in valid]
        ci = [math.exp(x) for x in bootstrap(log_ratios)]
        a, b = [sorted(p[k]['seconds'] for p in valid)[math.ceil(.95*len(valid))-1]
                for k in 'AB']
        result.update(mean_ratio=math.exp(statistics.fmean(log_ratios)), ci95=ci,
                      p95_seconds=[a, b],
                      promote=len(valid) == len(pairs) >= 2 and ci[0] > 1 and b <= a)
    return result


def publish(prefix, summary, pairs):
    # Only numeric telemetry, fixed enums and A/B labels enter either serializer.
    Path(prefix+'.json').write_text(json.dumps(dict(summary=summary, pairs=pairs),
                                               indent=2, allow_nan=False)+'\n')
    rows = ['# Paired elapsed times', '', *[f'- {k}: {v}' for k, v in summary.items()],
            '', '|Pair|Arm|Seconds|Status|Exit|', '|---|---|---|---|---|']
    for i, pair in enumerate(pairs, 1):
        rows.extend(f"|{i}|{k}|{x['seconds']:.6f}|{x['status']}|{x['code']}|"
                    for k, x in pair.items())
    Path(prefix+'.md').write_text('\n'.join(rows)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline')
    p.add_argument('candidate')
    p.add_argument('--max-delta-mc', type=int)
    p.add_argument('--out', default='abba')
    p.add_argument('--pairs', type=int, default=10)
    p.add_argument('--seed', type=int, default=2562)
    p.add_argument('--cooldown', type=float, default=1)
    p.add_argument('--timeout', type=float, default=60)
    p.add_argument('--grace', type=float, default=15)
    args = p.parse_args()
    if (not 2 <= args.pairs <= 1000
            or not (math.isfinite(args.cooldown) and args.cooldown >= 0
                    and math.isfinite(args.timeout) and args.timeout > 0
                    and math.isfinite(args.grace) and args.grace > 0)
            or (args.max_delta_mc is not None and args.max_delta_mc < 0)):
        p.error('invalid limits')
    rng = random.Random(args.seed)
    pairs = [{} for _ in range(args.pairs)]
    for i, pair in enumerate(pairs):
        if i % 2 == 0:
            order = rng.choice(('AB', 'BA'))
        else:
            order = order[::-1]
        for arm in order:
            time.sleep(args.cooldown)
            pair[arm] = measure(args.baseline if arm == 'A' else args.candidate,
                                args.timeout, args.grace)
            if pair[arm]['status'] == 'undrained':
                break
        else:
            continue
        break
    summary = dict(gate(pairs, args.max_delta_mc), max_delta_mC=args.max_delta_mc, seed=args.seed, cooldown=args.cooldown)
    publish(args.out, summary, pairs)
    print(json.dumps(summary))
    return int(not summary['promote'])


if __name__ == '__main__':
    raise SystemExit(main())
