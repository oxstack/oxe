"""Sample a foreground workload through repeated SIGTERM drains."""
import argparse
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from abba_hil import start, drain, fields, group_alive


def sample(pid):
    root = Path('/proc') / str(pid)
    data = fields((root/'status').read_text(), ('VmRSS', 'VmSwap'))
    links = []
    for fd in (root/'fd').iterdir():
        try:
            links.append(os.readlink(fd))
        except FileNotFoundError:
            continue
    return dict(rss=data['VmRSS'], swap=data['VmSwap'], fds=len(links),
                dma=sum('dmabuf' in link or 'dma_buf' in link or 'dma_heap' in link
                        for link in links))


def bounded_growth(rows, key, limit):
    low = rows[0][key]
    for row in rows[1:]:
        if row[key] - low > limit:
            return False
        if row[key] < low:
            low = row[key]
    return True


def clean(rows, tolerance=0):
    return (len(rows) >= 2 and all(r['code'] == 0 and r['active'] and r['swap'] == 0
                                   for r in rows)
            and all(bounded_growth(rows, k, limit)
                    for k, limit in [('rss', tolerance), ('fds', 0), ('dma', 0),
                                     ('parent_fds', 0)]))


def cycle(command, duration, grace):
    row = dict(active=False, rss=0, swap=0, fds=0, dma=0, code=None)
    try:
        proc = start(command)
    except (OSError, ValueError):
        return row
    try:
        time.sleep(.1)
        end = time.monotonic()+duration
        while time.monotonic() < end and proc.poll() is None:
            for key, value in sample(proc.pid).items():
                row[key] = max(row[key], value)
            time.sleep(.01)
        row['active'] = proc.poll() is None and row['rss'] > 0
    except (OSError, KeyError):
        row['active'] = False
    finally:
        row['code'] = drain(proc, grace)
    if row['code'] is None or group_alive(proc.pid):
        row['active'] = False  # surviving descendants
        row['code'] = None
    row['parent_fds'] = len(list(Path('/proc/self/fd').iterdir()))
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command')
    p.add_argument('--scope', metavar='MEMORY_MAX')
    p.add_argument('--cycles', type=int, default=10)
    p.add_argument('--seed', type=int, default=2562)
    p.add_argument('--min-load', type=float, default=.3)
    p.add_argument('--max-load', type=float, default=.8)
    p.add_argument('--grace', type=float, default=15)
    p.add_argument('--rss-tolerance-kib', type=int, default=0)
    args = p.parse_args()
    if not (2 <= args.cycles <= 10000
            and math.isfinite(args.min_load) and math.isfinite(args.max_load)
            and 0 < args.min_load <= args.max_load
            and math.isfinite(args.grace) and args.grace > 0
            and args.rss_tolerance_kib >= 0):
        p.error('invalid limits')
    if args.scope:
        return subprocess.call(['systemd-run', '--user', '--scope', '-p', 'MemorySwapMax=0',
                                '-p', 'MemoryMax='+args.scope, sys.executable, __file__,
                                args.command, '--cycles', str(args.cycles), '--seed', str(args.seed),
                                '--min-load', str(args.min_load), '--max-load', str(args.max_load),
                                '--grace', str(args.grace), '--rss-tolerance-kib',
                                str(args.rss_tolerance_kib)])
    rng = random.Random(args.seed)
    rows = []
    for _ in range(args.cycles):
        rows.append(cycle(args.command, rng.uniform(args.min_load, args.max_load), args.grace))
        if rows[-1]['code'] is None:
            break
    passed = len(rows) == args.cycles and clean(rows, args.rss_tolerance_kib)
    print(json.dumps(dict(passed=passed, cycles=rows)))
    return int(not passed)


if __name__ == '__main__':
    raise SystemExit(main())
