# Wave 5 · Forge, live calibration, mesh and image edits

## ARM64 projections

The generated leaves cover K = 512, 2048, 2560, 3072, 4096, 6144, 8192 and 10752. Single and paired rows use Q4_K, Q6_K and Q8_0. Dense and one-to-four-row panel specializations use Q4_K and Q6_K. The generator still depends on the pinned reduction and assembly templates. Keep the reference available for differential tests.

On Linux x86_64, QEMU AArch64 with CPU max compared each generated family against the reference built with the same toolchain and contraction settings. Counts are output rows.

| ELF build | Oryon | Apple Silicon |
| --- | ---: | ---: |
| GCC | 1,296 | 1,296 |
| Clang | 1,296 | 1,296 |

All 5,184 comparisons were bitwise equal (100.00%, 0 ULP). The separate Rust dispatch test recorded 432 Q4_K, 432 Q6_K and 433 Q8_0 vectors per profile, including a split Q8_0 case, with zero misses under the fallback assertion. The freestanding suite also exercised 48 tiles. The Apple dense and panel assembly assembled to an arm64 Mach-O object. These checks cover arithmetic and assembly compatibility. They provide no device throughput or macOS execution result.

With CC and CXX set to matching AArch64 cross drivers, QEMU set to the emulator and Cargo configured with a target runner, repeat for each compiler.

```sh
for profile in oryon apple
do
  bash crates/oxe-forge/tests/production/verify.sh "$profile"
  OXE_FORGE_PROFILE="$profile" OXE_FORGE_KERNELS=on OXE_FORBID_FALLBACK=1 \
    cargo test --locked --target aarch64-unknown-linux-gnu -p kernels-sys --test forge_dispatch -- --ignored
done
```

## Advisory decode and quality contract

Set `OXE_OXS2_SPECULATOR=target.oxs2` for a sidecar bound to the GGUF SHA256 and vocabulary. The exclusive layer 8 and 10 taps feed a four-row window. Predictions can hint routed expert pages on Linux. They have no authority to accept tokens. A synthetic 12-layer GGUF replay test compared tapped and plain decoding under QEMU.

Set `OXE_HYDRA_CALIBRATE=1` to collect per-layer cost versus width during decode. HYDRA blends the fitted marginal cost into estimates for widths without timed observations after every layer has eight samples and a defined slope. The ordinary path skips the timing instrumentation. Both options default off.

```sh
cargo run --release -p oxe-cli --bin oxe-qual -- MODEL.gguf all 8192
```

Use a GGUF supported by OxeEngine. Replace `all` with `strict`, `fast` or `turbo` to narrow the run. Strict always supplies the baseline. The last argument sets context capacity. Check the model's context limit and available KV memory first.

The CLI prints one JSON record per mode and exits unsuccessfully on a failed contract. It compares full logit bits on strict replay, checks warm reuse against the taint boundary and compares warm strict tokens with cold replay. Teacher forcing aligns the histories for FP64 KL(strict || mode). Both the mean and nearest-rank p99 must stay within 0.05 for fast or 0.22 for turbo. Either winner having a hard lock or a fixture key token requires equality.

Free-running probes require a JSON object, a tagged tool call, one exact edit hunk and three six-digit retrievals near 10%, 50% and 90% of the filler. Check `quest_indexed_probes` alongside `niah_recall`. Only a count of three exercises the Quest index on all three probes. Short contexts, incompatible KV types and the index memory ceiling can leave dense attention active. These prompts test instruction following as well as decoding. No pretrained model quality score was measured here.

## Three-hop handoff and scheduling

Use a shared OXE_MESH_SECRET on a trusted network. Mutual HMAC authenticates frames without encrypting them. Configure the same model, session, epoch, strict prefix limit and backend identity on all participants. The operator supplies identity values. The coordinator owns both ends of the model. For an eight-layer example, start workers with ranges 1..3, 3..5 and 5..7 on separate endpoints.

```sh
identity="--session 1 --epoch 1 --taint 512 --backend 1 --kv-layout 1 --arithmetic 1 --precision bf16"
oxe mesh-worker --model MODEL --layers 1..3 --listen 127.0.0.1:9011 $identity
oxe mesh-worker --model MODEL --layers 3..5 --listen 127.0.0.1:9012 $identity
oxe mesh-worker --model MODEL --layers 5..7 --listen 127.0.0.1:9013 $identity
oxe mesh-pipeline --model MODEL --bounds 1,3,5,7 --peers 127.0.0.1:9011,127.0.0.1:9012,127.0.0.1:9013 --tokens 1,2,3 $identity
```

Each worker serves one connection at a time. A fault or cancellation closes all links. The library fallback receives the original activation and full interior range. The CLI fails closed when there is no local replica. Restart the prompt on a fresh target. FP16 and BF16 handoffs matched local stages with identical boundary rounding on a five-layer fixture. This experiment is separate from ordinary strict decoding.

An optimized Linux x86_64 loopback run measured a **890.314 µs mean** over 100 authenticated three-hop calls including initial handshakes. Each call sent one 4,096-word BF16 activation through three synthetic two-layer workers that each incremented one word. A separate **79 ns mean** covered 10,000 session reservations with depth lookup and release on four synthetic nodes under two existing leases. FleetRouter accounts for queue depth, RAM and accelerator eligibility within one process. These timings exclude real layer computation and network links between devices. Model fit and throughput for a 128 GiB fleet and 100B–235B weights remain unverified.

```sh
cargo test --locked -p oxe-mesh --lib pipeline -- --nocapture
cargo test --locked -p oxe-cli --bin oxe shard_chain_matches_local_rounding
```

## Image edits and first preview

Send a matching PNG alpha mask to `/v1/images/edits` with a fast or turbo model. Transparent pixels select the edit. The region includes a one-patch halo for computation. Unmasked turbo edits estimate motion from the first pass. The reference-conditioned graph uses compact steps with full refreshes. Final RGB restoration copies protected pixels from the aligned input. Background equality applies to the final lossless PNG.

For generations or edits use `"stream":true`. On eligible multistep requests through 1024² the default first-step preview has a longest side of at most 512 pixels. Set `partial_images` to zero to disable it. SSE delivers a partial image before completion when the intermediate decode succeeds. MCP exposes `oxe_edit_image`, `edit_image` and masked `inpaint`. Streaming clients receive `notifications/oxe/image_preview` before the final result.

Fixture checks cover region selection, protected RGB, preview scheduling and transport. A sub-250 ms first preview at 1024² remains a device measurement target.
