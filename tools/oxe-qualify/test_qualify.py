import getpass
import json
import math
from pathlib import Path
import shlex
import socket
import sys
import tempfile
import unittest

import abba_hil as a
import chaos_soak as c


def pair(x, y):
    return {k: dict(status='ok', seconds=t) for k, t in zip('AB', (x, y))}


class Qualification(unittest.TestCase):
    def test_bootstrap(self):
        self.assertEqual(a.bootstrap([2]*5), [2, 2])
        self.assertEqual(a.bootstrap([1, 3]), [1, 3])
        self.assertEqual(a.bootstrap(range(10)), a.bootstrap(range(10)))

    def test_gates(self):
        good = [pair(2, 1)]*10
        self.assertTrue(a.gate(good)['promote'])
        for rows in ([pair(1, 1)]*10, [pair(1, 2)]*10, good+[pair(2, 3)], good+[{}]):
            self.assertFalse(a.gate(rows)['promote'])
        # Geometric mean avoids Jensen upward bias on symmetric paired noise.
        symmetric = [pair(2, 1), pair(1, 2)]*5
        res = a.gate(symmetric)
        self.assertAlmostEqual(res['mean_ratio'], 1.0)
        self.assertFalse(res['promote'])
        # Non-positive or non-finite timings must be rejected without crashing.
        for bad_pair in (pair(2.0, 0.0), pair(math.inf, 1.0), pair(math.nan, 1.0),
                         pair(2.0, -1.0), pair(-2.0, -1.0)):
            out = a.gate([bad_pair, pair(2.0, 1.0)])
            self.assertEqual(out['rejected'], 1)
            self.assertFalse(out['promote'])
        bad = pair(2, 1)
        bad['B']['status'] = 'timeout'
        self.assertEqual(a.gate(good+[bad])['rejected'], 1)
        self.assertFalse(a.gate(good+[bad])['promote'])

    def test_thermal_gate(self):
        row = pair(2, 1)
        for k, temp in zip('AB', [42000, 45000]):
            row[k]['pre'] = dict(thermal_mC={0: temp})
        self.assertFalse(a.gate([row]*2, 2000)['promote'])
        self.assertTrue(a.gate([row]*2, 3000)['promote'])

    def test_sensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            zone = Path(tmp)/'thermal_zone12'
            zone.mkdir()
            (zone/'temp').write_text('45000\n')
            self.assertEqual(a.sensors(Path(tmp), 'thermal_zone*/temp'), {12: 45000})
        self.assertEqual(a.fields('SwapFree: 20 kB\nCmaFree: 0 kB', ['CmaFree']), {'CmaFree': 0})

    def test_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = tmp+'/report'
            secrets = ['/'+'home'+'/', '/'+'Users'+'/', socket.gethostname(),
                       getpass.getuser(), 'private-prompt']
            command = 'echo '+shlex.quote(' '.join(secrets))
            pairs = [dict(A=a.measure(command, 2, 1), B=a.measure('false', 2, 1))]
            a.publish(prefix, a.gate(pairs), pairs)
            for ext in ('.md', '.json'):
                report = Path(prefix+ext).read_text()
                for secret in secrets:
                    self.assertNotIn(secret, report)
            self.assertEqual(json.loads(report)['summary']['rejected'], 1)
        self.assertEqual(a.measure('sleep 2', .02, 1)['status'], 'timeout')
        self.assertEqual(a.measure('   ', 1, 1)['status'], 'launch_error')

    def test_process_group_drain(self):
        # Parent exits quickly while child survives; measure must flag undrained and clean up.
        py = shlex.quote(sys.executable)
        leak_cmd = f"{py} -c 'import subprocess, sys; subprocess.Popen([sys.executable, \"-c\", \"import time; time.sleep(5)\"])'"
        res = a.measure(leak_cmd, 2, 1)
        self.assertEqual(res['status'], 'undrained')
        # Foreground parent exits immediately on SIGTERM while child takes 120ms to drain.
        child_script = (
            'import signal, sys, time; '
            'signal.signal(signal.SIGTERM, lambda *_: (time.sleep(0.12), sys.exit(0))); '
            'time.sleep(5)'
        )
        parent_script = (
            'import signal, subprocess, sys, time; '
            f'subprocess.Popen([sys.executable, "-c", {child_script!r}]); '
            'signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); '
            'time.sleep(5)'
        )
        cmd = f'{py} -c {shlex.quote(parent_script)}'
        row = c.cycle(cmd, .15, 2)
        self.assertEqual(row['code'], 0)
        self.assertTrue(row['active'])
        # Zombie descendants in /proc must not be treated as live group members.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            z = root / '4242'
            z.mkdir()
            (z / 'stat').write_text('4242 (worker ) child) Z 1 777 777 0 -1\n')
            self.assertFalse(a.live_group_member(777, root))
            live = root / '4243'
            live.mkdir()
            (live / 'stat').write_text('4243 (worker) S 1 777 777 0 -1\n')
            self.assertTrue(a.live_group_member(777, root))

    def test_leaks(self):
        row = dict(active=True, code=0, rss=50, swap=0, fds=3, dma=0, parent_fds=4)
        self.assertTrue(c.clean([row, row]))
        # Cold spike followed by steady flat RSS is clean, but a post-spike leak must fail.
        spike = dict(row, rss=100)
        self.assertTrue(c.clean([spike, row, row]))
        self.assertFalse(c.clean([spike, dict(row, rss=15), dict(row, rss=20), dict(row, rss=55)]))
        for key in row:
            changed = dict(row)
            changed[key] = row[key]+1 if key != 'active' else False
            self.assertFalse(c.clean([row, changed]))
