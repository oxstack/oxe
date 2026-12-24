# V011-MESH-AND-FORGE-BURST-1

## ARM64 projection experiment

The build specializes the pinned NEON GEMV source in the target compiler,
then assembles its output and the unrolled OXE2 panel source. A change to
the pinned block boundaries must pass the generator assertions. The
activation stride, group order, FP32 accumulator order and explicit FMAs
follow the reference. K is fixed in each leaf. N selects an admitted shape
and controls the outer panel count. The same leaves serve shared shapes.

| Model | K | N |
|---|---:|---|
| MiniCPM5 | 2048 | 1024, 2048, 4096, 8192 |
| Qwen4 | 2048 | 512, 2048, 4096 |
| Nanbeige4.3 | 2560 | 10240 |

The GGUF path processes activation pairs and a single odd row. Compact
OXE2 tiles process up to four rows, twice for eight. The expanded Q6 panel
has its own decode leaf. Oryon uses 512 and 2048 byte L1 and L2 lookahead.
The Apple profile uses 256 and 1024 bytes. These are initial tuning values.
No physical speedup or change of default is claimed.

For ABBA measurements use identical weights, worker affinity, cache state
and prompt in four fresh processes with `OXE_FORGE_KERNELS` set to
`off`, `on`, `on`, `off`. Snapshot `kernels_sys::forge::counters()` around
the timed region. Require the expected row counts and zero unsupported
rows. A scheduler that cuts N into smaller ranges may never reach an
admitted projection. The seventh counter records attempted rows outside
the shape table, including retries. Exclude those runs from the comparison. Existing
unrelated paths, including other quantizations, remain available.

Run from the repository root with the AArch64 cross tools available.

```sh
bash crates/oxe-forge/tests/production/verify.sh
bash crates/oxe-forge/tests/production/verify.sh apple
OXE_FORGE_KERNELS=on cargo test --target aarch64-unknown-linux-gnu -p kernels-sys --test forge_dispatch -- --ignored
```

QEMU checked 648 full output rows per native harness run, including paired
outputs, signed extrema, shifted addresses, affine Q4 minima and the
compact and expanded dense layouts. The separate Rust dispatch test called
all 144 combinations of six shapes, three GGUF formats and M from one to
eight. It counted 216 rows per format with zero unsupported rows. The
Apple profile uses ELF symbols in this harness. Hardware cache behavior,
Mach-O linking and end-to-end model throughput require physical validation.

## Native commands

A `Team` starts one to sixteen lanes, counting the caller. Create it before
decoding and drop it promptly after decoding because idle helpers spin.
`Team::run` validates the arena and then enters C once for 1 to 64 plan
repetitions. Offsets count FP32 words. A command can consume prior outputs
but cannot alias its destination. RoPE takes adjacent cosine and sine
pairs. RMSNorm uses epsilon 1e-5. Argmax preserves the first maximum.
Each repetition publishes exactly one token. The plan supplies the model
operations and recurrent state. This interface does not install a model
graph or alter KV reuse.

Enable the ABI crate's `forge` feature and call `bind_q8` for the packed
Q8_0x4 projection. An unbound forged command fails validation. FP32 GEMV
has a separate opcode. The ring is single generation and cancellation is
sticky. Drain it concurrently to avoid blocking on full capacity.

```sh
bash crates/oxe-silicon-abi/tests/verify.sh
cargo test --target aarch64-unknown-linux-gnu -p oxe-silicon-abi --features forge
```

The C-only five-lane test crosses cursor wrap, streams 65,536 tokens and
cancels against a full ring during the final burst. The four-lane Rust
test compares every intermediate buffer against scalar Rust across
102,400 commands before cancellation. QEMU also exercised two packed
64-step projections against analytically known outputs.

## Mesh loopback

See [environment settings](../ENV.md) for listener, verifier and CFG
commands. Only verified target winners are returned. A failed or stale
draft leaves a single local greedy step. The full prefix is sent on each
request and the worker rewinds its own model. The worker services one
ordered connection at a time. The current integration is explicit through
the CLI and server dispatch API. Existing HTTP generation is unchanged.

The HMAC-authenticated OXF1 link uses a fresh connection key, monotone
sequence and echoed prefix digest. Keep the shared secret outside command
arguments. Use an encrypted tunnel on untrusted networks. Both peers must
agree on semantic model and conditioning identities. A failed negative
pass reuses the local positive result and recomputes only the negative
branch. CFG runs in FP32 after decoding both predictions at the selected
wire precision.

`cargo test -p oxe-mesh --test peer -- --nocapture` measured the following
warm TCP loopback timings with TCP_NODELAY, a deterministic test worker
and the optimized test profile. The CFG timing includes local thread
creation, slab conversion and guidance arithmetic.

| Operation | Samples | Median | p95 |
|---|---:|---:|---:|
| 32 prefix IDs, four proposals | 1000 | 24.5 µs | 57.9 µs |
| 1024 FP16 elements | 100 | 136.7 µs | 230.0 µs |
| 1024 BF16 elements | 100 | 95.4 µs | 187.6 µs |

These measurements exclude model execution and network transit between
physical hosts. No release benchmark or website claim follows from them.
