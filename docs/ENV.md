# Environment settings

See the [environment registry](ENVIRONMENT.md) for the complete list.

`OXE_OXE2_SIDECAR=auto|on|off` controls [dense OXE2 serving](OXE2.md#serve-dense-weights).
The default `auto` uses a verified sibling when available. Use `on` to
require a matching v2 image or `off` to use the original GGUF alone.

## Forge and mesh experiments

Set `OXE_FORGE_KERNELS=on` before starting an ARM64 assembly build of the
engine. The default is `off`. Restart between benchmark runs. Inspect
`kernels_sys::forge::counters()` for the per-format row counts.

Set `OXE_MESH_SECRET` separately on each endpoint to the same high-entropy
secret. HMAC authenticates the frames. Use a trusted private link or encrypted
tunnel because prompt tokens and tensors travel in plaintext.

* Start `oxe mesh-worker --listen IP:PORT --model PATH` on a draft host.
  Set `OXE_MESH_DRAFTER=IP:PORT` for `oxe mesh-verify --model PATH --tokens 1,2,3 --budget 4`.
  The verifier generates up to one burst with its own target model. Supply
  compatible tokenizers and a full prefix of up to 4096 tokens.
* Set `OXE_MESH_CFG_PEER=IP:PORT` for the mesh dispatch API. Start
  `oxe mesh-worker --listen IP:PORT --cfg-model PATH --conditioning ID --text FILE --pe FILE --sigmas FILE`
  with a compatible klein GGUF. Files contain little-endian FP32 negative
  text embeddings (512 × 7680), positional encodings ((512 + image tokens) × 256)
  and a schedule of up to 1024 sigmas indexed from zero. Both peers must agree
  on the conditioning ID, model, schedule, shape and precision.

Leaving the endpoints unset keeps dispatch local. The mesh hooks are opt-in
and do not intercept existing HTTP requests.

For one coordinated step, use `oxe mesh-cfg` with the same `--cfg-model`,
`--conditioning`, `--text`, `--pe` and `--sigmas` arguments as the worker.
Add `--positive FILE --latent FILE --precision fp16 --step 0 --guidance 3.5 --output FILE`.
The positive embeddings match the negative dimensions. Latents have 128
channels per image token. Inputs and the new output file use little-endian
FP32. The selected FP16 or BF16 rounding applies to both branches even on
local retry. The command reports whether the remote prediction was used.
