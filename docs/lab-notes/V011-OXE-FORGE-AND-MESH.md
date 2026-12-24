# V011-OXE-FORGE-AND-MESH-1

This phase defines three boundaries for native inference. Forge emits a kernel
for a fixed shape. A chip engine owns the entire burst and publishes verified
tokens to a consumer. A fleet peer may propose token paths or compute one CFG
branch. Only the target engine commits tokens. Production dispatch, model
defaults and persisted state are unchanged.

## Burst ABI v1

The C contract lives in `crates/oxe-silicon-abi/include/oxe_silicon_abi.h`.
The future Apple, Snapdragon and Apple M2 assembly engines each supply
`oxe_silicon_step_burst`. The separate C99 reference symbol takes caps as
context and emits deterministic position markers to exercise the ABI.
It has no model or Rust callbacks. The caller supplies 16–64 steps, an
exclusive context and a live ring. Keep stats private until return. Treat
nonzero silent fallbacks as a failed run. A real engine must reject unsupported
execution before publication since streamed tokens cannot be recalled.

Allocate one zeroed 4480-byte ring at 128-byte alignment per generation.
GCC/Clang C99 atomic builtins and Rust atomics share coherent memory. The
producer and consumer own separate 32-bit counters at offsets 0 and 128.
Stop and error share the next line. Slots begin at byte 384. The producer
publishes a completed 16-byte token with a release store. The reader acquires
that cursor, copies the token and releases its own cursor before reuse.
Unsigned subtraction stays unambiguous because at most 256 slots are live.
The reference producer yields on backpressure. Cancellation also works when
full. Dropping the consumer requests cancellation. Join before freeing or
resetting. Discard pending outputs on disconnect.

Backend, KV layout and arithmetic are three exact 64-bit identifiers.
Assign distinct values for resident and CPU paths, reduction schedules and
precision policies. Bind model and prompt identity separately. A mismatch
permits zero reuse. Strict reuse and persistence end at the smaller of the
available length and first tainted position. All-ones denotes clean state.
The reference lowers this boundary on the first relaxed publication and
rejects strict starts past it. A native engine must retain its own watermark,
clamp any caller hint, truncate stale KV and replay the missing strict prefix.
Prefill stays strict.

## Forge lowering

The phase-one search space uses activation-stationary panels. Select
`emit_arm` or `emit_metal` with a `KernelSpec`. Both return source plus a
schedule containing the reduction proof inputs. Unsupported shapes fail
before lowering. Bias precedes the optional ReLU.

* ARM uses M from 1 through 8, even N and whole 32-element groups. A leaf
  computes two columns at once, reusing each activation load across the pair.
  Apple M2 prefers SDOT from the supplied 202.3 versus 172.3 GMAC/s prior.
  Snapdragon X Elite and Snapdragon X Plus use the SMMLA preference. These
  are scheduling inputs. The search chooses the largest dividing unroll
  within the target and code size bounds. Prefetch leads by two or four
  weight groups. The emitter audits actual vector names, excludes preserved
  registers and rejects stack use. The caller checks feature availability.
* Compile generated assembly with dot product or I8MM enabled. Call
  `oxe_tile(X, W, Y, bias)` with distinct buffers. Use `pack_activations`
  on M Q8_0 rows and `pack_weights` on N GGUF rows. Q4_K requires whole
  256-value blocks for packing. Budget 40 bytes per activation group and
  48 or 80 bytes per weight pair group for Q4_K or Q8_0. Y is M by N FP32
  in row order. Bias contains N FP32 values when enabled.
* Apple M4 Pro uses one 32-thread SIMD group per N tile, M from 1 through
  16, row-major half X, N block-padded weight rows, FP32 Y and optional
  bias at buffer indices 0 through 3. Choose the column tile minimizing
  total staged elements including tails. Dispatch ceil(N / Nr) groups.
  Each ordered K step stages eight elements per row and column, masks
  tails, loads half fragments and updates FP32 accumulators. BF16, Q8_0,
  Q4_K and Q6_K use separate decode expressions. Compile without fast math.
* The register budgets are 32 NEON, 128 Metal and 32 HVX. The latter two
  are static estimates. Hexagon v73 has scheduling metadata only. Physical
  Metal allocation and spill counts require native compiler inspection.

The verifier normalizes unrolling by checking that offsets are exactly
0 through width minus one and width divides the group count. Starting from
positive zero, each iteration thus consumes the next ordered groups exactly
once. It compares stride, count, shape, rounded body and suffix structurally.
An ARM dot fits signed 32 bits even at 32 × 128 × 128. Convert to FP32,
multiply by weight scale, subtract the separately rounded minimum times
signed activation sum for Q4_K, multiply by activation scale and add to
the prior result. Metal preserves the ordered sequence of MMA8 operations.
The proof treats the internal hardware MMA rounding as opaque and applies
to the IR. Differential execution checks the emitter separately.

## Fleet protocol OXF1

Use one ordered, authenticated stream per session and rollback epoch.
`Fleet::new` takes an asynchronous duplex stream. `Fleet::tcp` requests
TCP_NODELAY best effort. Raw TCP is for trusted testing. Production needs
authenticated transport and prior agreement on model, tokenizer, target
identity, tensor shape and conditioning handles. The existing mesh wire
protocol is unchanged.

Every frame has a 57-byte little-endian header. The four magic bytes OXF1
are followed by kind (u8), body length (u32), then six u64 fields in order
of session, epoch, target backend, KV layout, arithmetic and taint position.
Check the tag and per-kind size before body allocation. One deadline covers
each whole frame. Partial I/O, cancelled futures, invalid transitions and
disconnects retire the stream. Rollback requires a fresh epoch.

| Kind | Body in wire order |
| --- | --- |
| 1 draft | u64 position, u32 budget, 1–4096 verified suffix token IDs |
| 2 tree | Up to 256 pairs of u32 parent and token. Parent zero is root |
| 3 feedback | u32 last accepted node or zero, u32 verified target token |
| 4 split | u32 step, u8 branch, u64 conditioning handle, FP32 latent bytes |
| 5 latent | u32 step, u8 branch, FP32 prediction bytes |
| 6 cancel | Empty, terminal in either direction |

One request is outstanding per stream. Tree parents must precede children.
Use proposals only for greedy verification. Sampling requires a future
version carrying draft probabilities and exact rejection/residual sampling.
Run CFG branches 0 (conditional) and 1 (unconditional) concurrently on
separate streams. Match step, branch and byte count before combining.
The current latent bound is 1 MiB minus 16 bytes. No speedup claim follows
from framing alone.

## Reproduction and remaining gates

Run from the repository root with Clang, C++20 with half support, rust-lld
and qemu-aarch64-static installed.

```sh
cargo fmt --check
cargo clippy --locked --all-targets -p oxe-silicon-abi -p oxe-forge -p oxe-mesh -- -D warnings
cargo test --locked -p oxe-silicon-abi -p oxe-forge -p oxe-mesh -- --include-ignored --nocapture
cargo test --locked -p gguf --test env_documented
python3 -I tools/ci/scan_tree.py
```

Local checks exercised 2,097,152 C-to-Rust publications across counter
wrap, full-ring stop, disconnect, identity and taint rejection. Clang and
rust-lld assembled and linked 32 freestanding kernels. QEMU matched every
FP32 result bit against scalar Rust at K=256 and N=6 across both instruction
paths, both formats and every supported M. The Metal tests cover 64 shapes
and formats with K=259 and N=5 or 19. A C++ host harness serializes lane
loops and evaluates the generated source against a scalar oracle. It cannot
validate Apple compilation, synchronization or hardware numerics.

Local TCP tests cover a median below 1 ms over 101 three-frame exchanges,
two concurrent 512 KiB CFG payloads, byte integrity, stale tags, malformed
sizes, invalid trees and interrupted I/O. This measures local framing only.

Next, validate native code generation, register use, memory budgets and
throughput on each target before dispatch. For strict Metal, compare finite
full-vocabulary logits and KL against independent FP32 and llama.cpp Metal
references. Test speculation against plain decoding on the same backend,
layout and prompt schedule with replay, system anchors, disk isolation and
relaxed-to-strict transitions. Gate remote drafting on verified token parity
and measure wall time including rollback. Gate parallel CFG on single-node
prediction parity and end-to-end denoising time including both transfers.
