"""Emit a temporal Wave 14 variant on stdout. Input is the stock .S."""

import sys

q6_only = sys.argv[1] == "q6-64"
stride = 64 if q6_only else int(sys.argv[1])
assert stride in (0, 64, 128)
src = sys.stdin.read()
if q6_only:
    begin = src.index(".macro sixpair")
    end = src.index("sixkernel oxe_w14_q6")
    src = src[:begin] + src[begin:end].replace("ldnp ", "ldp ") + src[end:]
else:
    src = src.replace("ldnp ", "ldp ")
if stride == 128:
    # Q4/6 already have independent chains. For Q8 split its two integer
    # accumulators over even/odd stripes. Rejoin before the float conversion.
    start = src.index("    .irp off,0,32,64,96", src.index("start oxe_w14_q80,"))
    end = src.index("    .endr", start) + len("    .endr")
    src = (
        src[:start]
        + r"""    movi v26.4s,#0
    movi v27.4s,#0
    .irp off,0,64
    ldp q0,q1,[x2,#\off]
    ldp q3,q4,[x2,#(\off+32)]
    ld1r {v2.2d},[x5],#8
    ld1r {v5.2d},[x5],#8
    sdot v24.4s,v0.16b,v2.16b
    sdot v25.4s,v1.16b,v2.16b
    sdot v26.4s,v3.16b,v5.16b
    sdot v27.4s,v4.16b,v5.16b
    .endr
    add v24.4s,v24.4s,v26.4s
    add v25.4s,v25.4s,v27.4s"""
        + src[end:]
    )

for line in src.splitlines():
    print(line)
    if not stride:
        continue
    # One record ahead. Q4/5 share a macro, so keep hints to the Q4 span.
    for marker, span in [
        ("2:  ldr q17,[x2]", 1152),
        ("2:  add x6,x2,#144", 1680),
        ("2:  ldr d16,[x2],#8", 136),
        ("3:  ldr d16,[x2],#8", 136),
    ]:
        if marker in line and (not q6_only or span == 1680):
            for offset in range(0, span - 7, stride):
                print(f"    prfm pldl1strm,[x2,#{span + offset}]")
