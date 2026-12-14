# SPDX-License-Identifier: MIT
"""Lower only complete HMX packets after Clang allocates registers."""
from pathlib import Path
import re
import sys

reg = r"r([12]?\d|3[01])"
mem = rf"mxmem\({reg},\s*{reg}\)"
pair = rf"\{{\s*activation\.ub = {mem}:deep\s+weight\.b = {mem}\s*\}}"
asm = Path(sys.argv[1]).read_text()
asm = re.sub(pair, r"oxn_dot \1, \2, \3, \4", asm)
asm = re.sub(r"(?m)^[ \t]*mxclracc[ \t]*$", "\toxn_clear", asm)
for flag, keep in [("", 0), (":retain", 1)]:
    asm = re.sub(rf"{mem}:after{flag}\.ub = acc\b", rf"oxn_after_ub \1, \2, {keep}", asm)
asm = re.sub(rf"{mem}:after\.uh = acc:2x1\b", r"oxn_after_uh \1, \2", asm)
asm = re.sub(rf"{mem}:after\.hf = acc\b", r"oxn_after_hf \1, \2", asm)
if re.search(r"activation\.ub|weight\.b|:after(:retain)?\.(?:u[bh]|hf)|mxclracc(?!\.hf)", asm):
    sys.exit("unhandled HMX packet in " + sys.argv[1])
print(Path(__file__).with_name("hmx_open.h").read_text())
print(asm)
