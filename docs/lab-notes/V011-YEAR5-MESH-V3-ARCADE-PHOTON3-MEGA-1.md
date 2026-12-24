# V011-YEAR5-MESH-V3-ARCADE-PHOTON3-MEGA-1

The [implementation under test](https://github.com/oxstack/oxe/commit/cdafac3c65667f4714d72bc8ee62f4f3c6233e92) integrates #756 at `61862f6a`, #758 at `2d72bdcc` and #761 at `51d42b51`. The #756 squash on main at `65b6d464` has the same tree as the first merge.

## Mesh

Run `oxe mesh --help` for the worker, pipeline, verification and CFG commands. Both ends of an A8 pipeline need the new codec. The width flag rejects legacy lossy frames. Blocks of up to 128 finite values use a shared scale and signed bytes only when every reconstructed bit matches. A zero scale introduces raw FP32 words for that block. Expect dense hidden states to approach FP32 traffic. A pipeline carries one buffered chunk per boundary and runs at most one RPC per range at a time.

The local host owns the first and last ranges. Three helpers own the interior ranges in peer order. Supply `--bounds` or pass `--placement FILE` with the model's layer inventory. The following five-layer example uses illustrative byte counts.

```json
{
  "available": [20, 18, 14, 10],
  "context": 512,
  "layers": [
    {"weights": 10},
    {"weights": 10, "recurrent": 4},
    {"weights": 14},
    {"weights": 10},
    {"weights": 10}
  ]
}
```

Deduct runtime, scratch, embeddings and readout from each host budget first. Each layer charges its weights, `kv_per_token` multiplied by context, and two copies of `recurrent` for state and rollback. The planner minimizes peak relative occupancy. Start workers with matching interior cuts. The CLI currently opens 512-token single-pass stages. On a failed exchange the pipeline discards tentative state and replays the original prompt locally if the model fits. A failed local load ends the command.

Use pinned QUIC for hidden activations on shared networks. OXF1 TCP authenticates plaintext. Serving a remote draft requires `OXE_MESH_SERVE_DRAFT=1`, `OXE_MESH_DRAFTER` and `OXE_MESH_SECRET`. This sends the verified prefix, including the anchor, up to 4096 tokens. Eligible strict greedy requests use the local linear verifier and keep their KV local. A failed proposal disables the peer for the request. Sampled requests stay on their existing path.

For Ideogram 4.6 CFG pass `--ideogram-grid HxW` in latent tiles in place of Klein's `--pe`. Both sides take the same conditioning ID and sigma schedule. Supply little-endian FP32 text rows of width 53248, capped at 512 rows, and 128 latent channels per tile. The master also takes positive conditioning. The worker computes the negative pass. The master can recompute it locally. Parity compares the same FP16 or BF16 branch packing and FP32 combine.

## Image edits and Arcade

```sh
oxe image edit art:fast 'Change the sky' result.png --image canvas.png --mask alpha.png --preview preview.png --progress
```

Use an installed image route with an aligned canvas and PNG alpha mask. Transparent pixels select the edit. For masked fast and turbo Ideogram jobs the expanded tile rectangle enters every DiT layer, including the probe and final projection. Text and reference rows remain present. Rotary positions retain their full-frame indices. Alpha blending protects opaque pixels after decoding. Strict mode retains the full graph. Removing clean attention rows can change the edit inside the mask.

Streaming clients can request up to three partial PNGs. The first scheduled frame follows step one. A single-step job returns only the final result. Arcade keeps the current preview separate from saved images and clears it on completion or cancellation. Its Home and Playground panels poll status, slots and Prometheus metrics every two seconds while selected. The roofline is an estimate. A missing reading appears as a dash.

## Audit regressions

- Admission charges the capped target length even if the previous prompt was longer. The elastic snapshot now uses atomic publication for both HTTP status and metrics.
- Victim selection scans every unpinned session, skips zero-byte entries and keeps at most two batches of candidates while ranking.
- Ragged batches of 13 through 16 sequences share spare lanes at a row limit of 25 when enabled. Explicit speculation off still wins.
- RCO rejects invalid distortion before charging weights, skips nonpositive or nonfinite gains and recognizes protected names regardless of ASCII case.

## Measurements

These are development fixtures on Linux. They do not qualify a new default or a hardware benchmark.

| Workload | Observation |
| --- | --- |
| Seeded four-host TCP and QUIC, eight 16-token chunks | Final logits matched the unencoded local reference bit for bit. QUIC carried 104880 framed bytes for 98304 FP32 payload bytes. |
| TCP disconnect after two completed chunks | Injecting failure at each of three helpers cleared all session-owned synthetic recurrent and attention state. |
| TCP CFG, 8192 FP16 values, five paired trials, 20 ms simulated compute per branch | Median serial/parallel ratio 1.923×. Combined FP32 words matched on every trial. Separate FP16 and BF16 tests covered fallback. |
| Synthetic 512×512 generation, eight steps, three PNGs | Frames arrived at the image-flow callback at 98.5, 326.4 and 444.4 ms. This excludes HTTP, client display and real checkpoint loading. |
| Synthetic masked 256×256 edits, four steps | Each step omitted 247 of 256 output patches. All protected RGB bytes matched. Three repeats per mode after warmup retained the same stage-cache bytes and released cancellation handles. |
| HTTP and CLI | The HTTP fixture decoded generation and edit events. A loopback CLI test saved the latest partial and the completed image separately. |

The placement calculation does not establish checkpoint support. No 235B or 422B checkpoint, physical four-host run, dual-GPU run, whole-process memory plateau or real-model preview deadline was validated. The development figures are unsuitable for publication as end-to-end hardware results.

## Round five

The [follow-up implementation](https://github.com/oxstack/oxe/commit/b8c0fa4d90c0725376518ddbe78d6b71e6662743) includes mainline replay and Vulkan changes through `423d7479`.

- An image launch probes for an available NPU without requiring the text prefill flag. Explicit child runtime settings win. No device was exercised.
- Image failures include the inference cause in JSON and terminal SSE events. CLI, MCP and Arcade consume that message. MCP reads the first key in `OXE_API_KEY_FILE` for its local endpoint. The fleet endpoint keeps its separate credential.
- The supervisor serves individual model metadata from its public catalog and copies the child's strict shadow and elastic memory reports. Arcade retains streamed text after interruption and lets the operator revert a conflicting draft to the latest settings.
- Ephemeral requests hold the live session before switching prompt arithmetic. Restoring a held session also restores its approximate prompt identity. Only the Fq3p5 overlay probe uses the provisional thresholds of cosine ≥ 0.985 and SQNR ≥ 15 dB. The probe rejects nonfinite or zero-power rows. Other comparisons remain bitwise. This test alone cannot establish model-level quality.
- The supervisor passes the mesh secret only to opted-in draft or configured image workers. The secret stays outside the argument report. To request one fast Ideogram generation with a preconfigured mesh worker, include `"oxe_mesh_cfg":{"conditioning":17,"guidance":2.0}` in the JSON. Match the worker conditioning ID, weights, grid and step schedule. This mode sends BF16 latent data to the configured peer over authenticated plaintext. Use a trusted private link. The worker holds negative conditioning. A failed RPC ends the request because the HTTP process has no copy of that conditioning. The CLI with a local negative branch supports recomputation.

## Final verification

The [mainline integration](https://github.com/oxstack/oxe/commit/998279452e4659086da46bbceb5a0799a1448933) incorporates the Year-3 squash at `2ba3960c`. The compact model accessor comes from main. The branch retains bounded global candidate selection and atomic snapshots.

The native Linux checks use `server` for the package that builds `oxe-server`. Run the serving fixtures with private temporary storage outside version control. Their child credential policy rejects repository directories.

| Check | Outcome |
| --- | --- |
| Workspace formatting and Clippy with warnings denied | Passed |
| Environment documentation and startup registry | 2 and 25 tests passed. 485 runtime and 57 local entries with no duplicates or overlap. |
| Native CLI, Mesh and server | 230, 74 and 664 passed respectively. The suites ignored 3, 1 and 46 tests. |
| Arcade check, Clippy, formatting and tests | Passed, 78 tests |
| ARM64 emulation of image-flow | 122 library and 7 integration tests passed, 3 ignored |
| ARM64 emulation of server mesh dispatch | 2 passed |
| Combined four-package run | Blocked on x86_64 by the ARM-only i8g_quant_chunk kernel |

An exploratory wider emulated run also hit the persistent prefix deadline, clean-environment loader errors and a missing-command exit status difference in the updater. The older server runs were stopped after the source changed. Native ARM64 CI is needed for full coverage. The local image and dispatch runs preceded the final mainline merge.
