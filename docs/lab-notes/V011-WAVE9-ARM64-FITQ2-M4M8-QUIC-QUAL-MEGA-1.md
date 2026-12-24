# Wave 9 · ARM64 verification, GGUF overlays, OXF2 and release qualification

Preview work based on Wave 8 `1bf61a51` and main `261fa0b4`. The functional
tests use deterministic synthetic inputs. The writer and LRU publication
fixes follow the later Wave 8 audit at `d949dea0`. Physical throughput, whole-model
quality and thermal behavior still require four device runs. Keep FITQ2
discovery off by default.

## ARM64 Fq3p5

The existing strip decoder already shared the unpack across tokens. The new
SDOT leaves specialize its accumulation schedule. M4 holds four activation
vectors and updates two output banks together. M8 retains eight activation
vectors through both banks. Successive groups share the decoded vectors
through M16. The tail uses the single-row SDOT leaf. The existing automatic
i8mm crossover still requires runtime feature detection.

The scalar test decodes every tile independently, subtracts the Fq3p5 centre
and sums 128 products per block before FP32 scaling. It compares output bits
for every M from 1 through 16 and checks zero scalar fallbacks. The inputs
use deterministic signed bytes, block scales of 0.125 and unit row scales.

| N | K |
|---|---|
| 512, 1024, 2048, 4096, 8192 | 2048 |
| 2048 | 512, 8192 |
| 10240 | 2560 |
| 2560 | 10240 |
| 10752 | 3072 |
| 3072 | 10752 |

These include the MiniCPM5, Qwen4 and Nanbeige projection sizes in the
[production shape table](V011-MESH-AND-FORGE-BURST-1.md). QEMU validates
execution and numerical parity. No device speedup is inferred.

## Immutable GGUF overlay

```sh
oxe pack-fitq2 MODEL.gguf --out MODEL.fitq2 --sqnr-db 22
OXE_FITQ2=on oxe-server --model MODEL.gguf
```

Use a new sibling directory with the `.fitq2` suffix. Other directory names
retain the Wave 8 export behavior. Optional `--hessian H.oxh` precedes
`--out`. Curvature applies to supported MiniCPM5 routed gate and up tensors.
The gate uses raw SQNR, default 22 dB. Quality metadata records the mean
KL across 16-row stripes on rotated one-hot inputs. Skipped matrices have
null metrics. A failed gate leaves the source quantization in the GGUF.

The writer visits one matrix or expert at a time, releases consumed mapped
pages and limits decoded matrices to 2^26 elements. Each FP32 staging copy
is at most 256 MiB. Rotation scratch is limited to 32 MiB. Shards rotate
at 512 MiB before the next matrix. The writer verifies each shard separately
before renaming the staging directory. The overlay has a 65,536-record
quality limit and the v2 manifest has a 64 MiB limit.

`auto` tolerates a missing sidecar. `on` requires one. Both reject an invalid
manifest, shard, tensor or source digest. Keep all files immutable for the
server lifetime. Checksums detect corruption and do not authenticate a
publisher. The GGUF CPU engine uses approved dense FFN up matrices during
relaxed decode. Strict, fixed-target replay and prompt prefill keep the
source weights. Other engines reject attachment. The existing standalone
FITQ engine is separate. Inspect `fitq2_attached` and
`fitq_scalar_fallbacks` on `/props`.

## OXF2 layer streaming

Use `oxe mesh-worker` or `oxe-server` with `--layers START..END --listen ADDR`.
The coordinator uses `oxe mesh-pipeline --bounds START,END --tokens IDS`.
All participants need the same model, session, epoch, taint boundary,
backend, KV layout, arithmetic ID and mesh secret. Choose `--precision a8`.
Chunk size is 1–16. This lossy schedule is advisory only.

TCP is the default. Use `--transport quic` or `OXE_MESH_TRANSPORT=quic`
on both ends for direct UDP. The CLI flag wins. Each endpoint reads its
own private 32-byte identity from `--key FILE`. Pin the coordinator with
`--pin ID` on the worker and use `--peers ID@ADDR` on the coordinator.
Use `--bind ADDR` to select a coordinator interface. Peer IDs are public
endpoint IDs. No relay is configured.

The loopbacks compare all logits for each of eight chunks of 16 tokens against
a local decoder using the same A8 boundaries. In a single-hop test the
32,768-byte FP32 workload used 10,512 framed bytes over TCP and 10,384
over QUIC. These counts exclude underlying transport overhead. QUIC runs
the client and server on separate runtimes. The disk test touches entries
1 then 2 after inserting 1, 2 and 3. Fresh processes reopen the server
fixture with room for two entries and then one. They must retain 1 and 2,
then only 2.

## Four-device qualification

```sh
python3 tools/bench/v011_qual.py --chip 'Snapdragon X Elite' --ram 32 \
  --family MiniCPM5 --model MODEL.gguf --out receipts \
  --server-args --spec-type draft-dspark --draft-model DRAFT.gguf
```

Use Python 3.11 or later. Select Apple M4 Pro, Apple M2, Snapdragon X Elite
or Snapdragon X Plus and the installed RAM in GiB. Use the corresponding
model family and supported speculative arguments. Run inside a Linux
cgroup with effective swap maximum zero. On macOS or when Linux thermal
zones are unavailable, pass `--sensor PROGRAM` before `--server-args`.
The program must print one Celsius value per invocation.

The suite runs plain against strict, strict against fast and fast against
turbo in ABBA order. Each arm starts a new server with private state and
prompt reuse disabled. The JSON task checks arithmetic, ordering and
explanation coherence. It is a small regression check. Token receipts hash
little-endian u32 IDs. Qualification requires strict draft activity, exact
plain parity, zero reported fallbacks and a thermal sample. Receipts contain
preview chart data and individual observations. They omit raw prompt,
completion, paths and server logs. No results are published automatically. A 12-process fixture exercised both
receipt formats with simulated HTTP responses, temperature and swap policy.
Those synthetic values are excluded from the benchmark evidence.

## Verification on the build host

| Check | Observation |
|---|---|
| GNU ARM64 QEMU, Clang assembler | 30 passed, 0 failed, 2 ignored |
| GNU ARM64 QEMU, GCC assembler driver | 30 passed, 0 failed, 2 ignored |
| Mach-O | Clang assembled all four FITQ sources for macOS ARM64 |
| Fq3p5 | 11 shapes × 16 widths, bitwise parity, 0 scalar fallbacks |
| ARM64 GGUF overlay | 2 passed, including server engine attachment |
| OXF2 | 4 native and 4 ARM64 passes, including TCP and QUIC parity |
| CLI selection | 5 passed, including GGUF calibration, overlay and environment scrubbing |
| Python qualification | 7 passed |
| Server | 4 passed, including three-process prefix eviction order, state restart and key uniqueness |
| Startup environment | Unique runtime keys, scrubbing and both documentation checks passed |
| Formatting and scoped Clippy | Passed with warnings denied for Clippy |
| Repository scan | 2,530 tracked files, 0 findings |

The toolchain used QEMU 11.1.3, Clang 23.1.5 and GCC 12.2.0.
The two ignored tests need physical cycle counters. Both cross builds used
the GNU Rust target, QEMU CPU max and the same linker. The host process
running the two-layer overlay test peaked at 12,516 KiB RSS. That fixture
exercises two Q4_K matrices of 16 × 256. It does not establish peak RAM for
a full production checkpoint.

The ARM64 engine fixture packs four synthetic layers and lowers the SQNR
gate to exercise the overlay. It checks finite logits, repeatable fast
decode, strict bit parity after a mode switch and the fallback counter.
A separate round trip forces original-weight retention and rejects a source
mismatch, altered shard and malformed manifest. Artificial thresholds in
tests are solely for routing coverage.

### Reproduction

Configure the target compiler, linker and QEMU runner for ARM64 first.

```sh
cargo test --locked --release --target aarch64-unknown-linux-gnu -p fitq --lib
cargo test --locked --target aarch64-unknown-linux-gnu -p oxe-cli --bin oxe gguf_overlay
cargo test --locked -p oxe-cli --bin oxe -- gguf_overlay gguf_oxh documented_runtime_environment_survives_scrubbing mesh_cmd
cargo test --locked -p server --features flash --lib -- known_environment_keys_are_unique logical_lru
cargo test --locked -p gguf --test env_documented
cargo test --locked -p oxe-mesh --lib peer::prefill
python3 -m unittest tools.bench.test_v011_qual
cargo fmt --all -- --check
cargo clippy --locked -p server --features flash -p fitq -p oxe-mesh -p oxe-forge -- -D warnings
python3 -I tools/ci/scan_tree.py
```
