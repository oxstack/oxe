"""Generate Markdown tables from run.sh CSV. Times are modeled kernel sums."""
import csv
import sys
from collections import defaultdict
from statistics import median

samples = defaultdict(list)
for row in csv.DictReader(sys.stdin):
    key = row["device"], row["op"], int(row["size"])
    samples[key].append((float(row["ms"]), float(row["gops_or_GBs"])))


def value(device, op, size, field=1):
    runs = samples[device, op, size]
    assert len(runs) == 3, (device, op, size)
    return median(r[field] for r in runs)


def decoder_ops(side):
    # Count both multiply and add. Include 1x1 shortcuts, attention
    # projections, post-quant, and the convolution after each upsample.
    pixels = (side // 8) ** 2
    mac = pixels * (32**2 + 9 * 32 * 512 + 4 * 9 * 512**2 + 4 * 512**2)
    channels = 512
    for stage, out in enumerate((512, 512, 256, 128)):
        if stage:
            pixels *= 4
            mac += pixels * 9 * channels**2
        if channels != out:
            mac += pixels * channels * out
        mac += pixels * 9 * (channels * out + 5 * out**2)
        channels = out
    return 2 * (mac + pixels * 9 * channels * 3), 4 * 512 * (side // 8) ** 4


def project(side, mode):
    m = (side // 16) ** 2
    length = m + 128
    width = 4608
    blocks = 34 * 12
    text = 2 * 8e9 * 128
    dense = blocks * 2 * length * (4 * width**2 + 3 * width * 12288)
    attention = blocks * 4 * length**2 * width
    conv, mid = decoder_ops(side)
    encode_rate = value("cpu8", "q4k", 128)
    device = "gpu" if mode == "Borealis" or mode.startswith("X ") else "cpu8"
    decoder = "cpu8" if mode in ("Q4_K", "ASM") else "gpu"
    attn_rate = value(device, "flash256" if device == "cpu8" else "sub256", m)
    conv_rate = value(decoder, "conv_asm" if decoder == "cpu8" else "conv", side)
    mid_rate = value(decoder, "flash256" if decoder == "cpu8" else "sub256", m)
    dense_op = {"Q4_K": "q4k_dit", "ASM": "smmla_dit", "Borealis": "dit16",
                "Hybrid": "smmla_dit", "Hybrid i8g": "i8g_dit"}
    if mode.startswith("X "):
        # Deliberately separate assumed utilization from measured HMX tile rate.
        encode_rate = dense_rate = conv_rate = 10947.7 * 0.5
        mid_rate = attn_rate = 193.2 if mode == "X high" else 36.6
    else:
        dense_rate = value(device, dense_op[mode], m)
    # Four modulated RMS passes and two Q/K passes per block.
    mod = blocks * (4 * value(device, "ada", m, 0) + 2 * value(device, "rope3", m, 0))
    mod *= width * length / (3072 * m) / 1000
    parts = [text / encode_rate / 1e9, dense / dense_rate / 1e9,
             attention / attn_rate / 1e9, mod, (conv / conv_rate + mid / mid_rate) / 1e9]
    return parts + [sum(parts)]


def show(label, numbers, digits=2):
    print("|", label, "|", " | ".join(f"{n:.{digits}f}" for n in numbers), "|")


if __name__ == "__main__":
    print("| Kernel | 4P 1K | 8c 1K | 4P 4K | 8c 4K |")
    print("|---|---:|---:|---:|---:|")
    for suffix in ("", "_wide", "_dit"):
        for name in ("q4k", "q6k", "q80", "smmla", "bfmmla", "i8g", "sdot", "fp16", "fp32"):
            if ("cpu4", name + suffix, 1024) in samples:
                show(name + suffix, [value(d, name + suffix, m) / 1000
                                     for m in (1024, 4096) for d in ("cpu4", "cpu8")], 3)
    print("\n| GPU | 1K | 4K |\n|---|---:|---:|")
    for op in ("fp16", "fp32", "dit16", "dit32"):
        show(op, [value("gpu", op, m) / 1000 for m in (1024, 4096)], 3)
    print("\n| Operation | 8c 1K | GPU 1K | 8c 4K | GPU 4K |\n|---|---:|---:|---:|---:|")
    for cpu, gpu in (("flash", "sub"), ("flash256", "sub256"), ("attn", "attn"),
                     ("ada", "ada"), ("norm", "norm"), ("qkrope", "qkrope"),
                     ("rope3", "rope3"), ("conv", "conv"), ("conv_asm", "conv")):
        sizes = (512, 1024) if cpu.startswith("conv") else (1024, 4096)
        show(cpu, [value(d, op, m, 0) for m in sizes for d, op in (("cpu8", cpu), ("gpu", gpu))], 3)
    print("\n| Side and path | Encode | Linear | Attention | Mod + QK | VAE | Total |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for side in (512, 1024):
        for mode in ("Q4_K", "ASM", "Borealis", "Hybrid", "Hybrid i8g", "X high", "X low"):
            show(f"{side} {mode}", project(side, mode), 1)
