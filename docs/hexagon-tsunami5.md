# Hexagon v73 experimental prefill and drafting

Both paths default to off. Device builds need a skeleton with the corresponding capability. The host can run the format and integer tests without a DSP.

## MiniCPM5 proposals

Set `OXE_CPM5_VTCM_DRAFT` to an OXVD02 file for a 28-layer MiniCPM5 target with width 2048 and no other speculative driver. The server validates the pack without taking FastRPC. Device prefill gets the first lease even when selected by auto. Greedy decode closes that session before opening the private drafter. The next prompt closes the drafter before repacking the original prefill backend. If its identity cannot be restored, the prompt fails. A failed draft open disables drafting for the engine. See [teacher capture](minicpm5-teacher.md) for the binary stream and vocabulary map. Emulated prefill uses no FastRPC owner. When drafting is selected the server reserves five verify lanes. A private HOLD session uses the completed layer 25 residual at the input of layer 26. The leader stages 4096 bytes of FP16, submits four proposals through the stream doorbell and waits after the target head. Missing shortlist seeds, unavailable hardware and rejected proposals leave the target winner intact. Only greedy argmax uses this path. The draft ring resets before each chain. Multi-slot runs never submit a draft.

Op 26 uses flag 2 for ABI 2 LOAD and STEP, and requires checksum flag 1 on LOAD. Control commands use the resident ABI. Capability bit 28 distinguishes this format because bit 24 already advertises multi-FFN. The 128-byte little-endian header and 12800 target IDs remain on the host. The checksum covers exactly the payload.

| Region | Bytes |
| --- | ---: |
| Ten INT4 matrices with FP16 scales per 32 weights | 6,340,608 |
| Five FP32 norms | 10,240 |
| Payload | 6,350,848 |
| Resident norm padding | 2,048 |
| Two-layer FP16 sliding KV ring | 524,288 |
| Scratch including four rollback slots | 524,288 |
| Resident allocation | 7,401,472 |
| Remaining in 8 MiB | 987,136 |

The kernel reads weights from VTCM after LOAD. The input DMA, command and response still cross the device boundary. No bandwidth or latency measurement is implied. The initial implementation uses one HVX worker.

Train with teacher records aligned to the layer 25 residual and the current token. The last 30% of scheduled steps use straight-through INT4 quantization. The following smoke test needs NumPy.

```sh
python3 tools/vtcm_drafter_distill_v2.py --self-test
python3 - <<'PY'
from pathlib import Path
from tools import vtcm_drafter_distill_v2 as v
weights = v.initialize()
blob = v.export_pack(weights, range(v.V))
v.verify_pack(blob, weights)
Path("target").mkdir(exist_ok=True)
Path("target/synthetic.oxvd").write_bytes(blob)
PY
VDRAFT_TEST_PACK="$PWD/target/synthetic.oxvd" cargo test --locked -p oxn vdraft_v2_export
```


## Compact Nano prefill

Set `OXE_HMX_CERT_INT=on` with a Nano HMX runtime and compact expert inputs. Fused expert sweeps take precedence. The W1 panel must have a multiple of 64 routes and at most 64 K32 groups. Each op 29 command uses the existing activation and output mappings. The unsigned hardware dot is bounded by 32 × 255 × 128. A column bias removes the activation offset. Three-pass readout returns signed integers before any FP16 conversion. The host accumulates each group in increasing K order as `acc + (dot * weight_scale) * activation_scale`. MXFP4 has no affine minimum term. W2 stays on CPU. A rejected panel is recomputed in full by the original CPU path before any activation is emitted.

The bitwise reference is the compact integer W1 GEMM. This test does not establish parity with an unquantized model or other prefill modes.

```sh
cargo test --locked -p oxn hmx_cert
cargo test --locked -p nemoexp --features npu-prefill certified_w1
```
