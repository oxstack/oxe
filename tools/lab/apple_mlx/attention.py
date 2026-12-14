"""Inspect embedded SPIR-V. With a scratch source tree, instrument parity tests."""

import pathlib
import re
import struct
import subprocess
import sys

path = pathlib.Path("crates/model/src/vk_attn.rs")
src = path.read_text()
for name in ("VK_ATTN_F16_SPV", "VK_ATTN_F16_GQA6_SPV", "VK_ATTN_F16_GQA16_SPV"):
    data = src.split("const " + name + ":")[1].split("= &[")[1].split("];")[0]
    words = [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", data)]
    asm = subprocess.check_output(
        ["spirv-dis", "-"], input=struct.pack(f"<{len(words)}I", *words)
    ).decode()
    print(name)
    for line in sorted(
        set(
            re.findall(
                r"(?:OpFAdd|OpFMul|OpFSub|OpFDiv|OpDot|OpExtInst|OpVectorTimesScalar|OpGroupNonUniformFAdd) %\w+",
                asm,
            )
        )
    ):
        print(line)
    print("Float16 arithmetic capability", "OpCapability Float16" in asm)
if sys.argv[1:] == ["--instrument-scratch"]:
    assert not pathlib.Path(".git").exists()
    for label in ("f16", "pfg"):
        needle = f"let (max_abs_{label}, cos_{label}) = compare_f32(&cpu_out, &vk_out);"
        assert needle in src
        src = src.replace(
            needle,
            needle
            + """
            eprintln!("bit mismatches {}/{}", cpu_out.iter().zip(&vk_out)
                .filter(|(a,b)| a.to_bits()!=b.to_bits()).count(), cpu_out.len());""",
        )
    path.write_text(src)
