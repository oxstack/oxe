# SPDX-License-Identifier: MIT
import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import audit


def sample(body, extra=""):
    return audit(f"""build/oxe-v0.9.9/v31/file: file format elf32-hexagon
0010 <oxn_skel_handle_invoke>:
  10: 00 00 00 00 00000000 {body}
{extra}""".splitlines(), complete=False)


class AuditTests(unittest.TestCase):
    def test_metadata(self):
        sample("r0 = #1 // vmem(v31)", "v0/v31: file format elf")

    def test_direct(self):
        with self.assertRaisesRegex(SystemExit, "unsafe T0"):
            sample("v0 = vadd(v1,v2)")

    def test_reachable_clone(self):
        with self.assertRaisesRegex(SystemExit, "unsafe T0"):
            sample("call 0x20 <helper>", """0020 <helper>:
  20: 00 00 00 00 00000000 jump 0x30
0030 <roof_worker.constprop.1>:
  30: 00 00 00 00 00000000 vmem(r0) = v0""")

    def test_driver_clone(self):
        with self.assertRaisesRegex(SystemExit, "unsafe T0"):
            sample("jumpr r31", """0020 <op_stream.llvm.42>:
  20: 00 00 00 00 00000000 v31 = vmem(r1)""")

    def test_worker(self):
        sample("jumpr r31", """0020 <roof_worker>:
  20: 00 00 00 00 00000000 v0 = vadd(v1,v2)""")


if __name__ == "__main__":
    unittest.main()
