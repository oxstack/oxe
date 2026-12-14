# Local image generation and edits

This branch adds experimental image workers to `oxe serve`. One loopback listener routes chat and images by model ID. A switch goes through the supervisor's existing request lease, child shutdown, memory checks and authenticated startup. Image jobs release their weights and scratch at completion. The next chat request starts the chat worker again.

The implementation has been exercised with miniature weights on x86_64. Full checkpoint parity, Snapdragon throughput, 1024² peak RAM and long idle CPU measurements are outstanding. Use the branch binaries together. The standalone chat server and a previous release do not automatically acquire these routes.

## Prepare the local model

Obtain the base [Ideogram-4.6-dev snapshot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) under its applicable terms. Keep `transformer/`, `text_encoder/`, `tokenizer/` and `vae/` together. Only use trusted local files. The preparation script executes the specified upstream Python checkout. It does not fetch weights or request access.

On Linux with Rust, Python and a CPU PyTorch installation, run the following from this checkout. Replace the snapshot path. Allow about 15 GiB of additional disk space for a BF16 text stack and VAE. The output directory must be new.

```sh
cargo build --release --locked -p oxe-cli -p server
git clone https://github.com/ideogram-oss/ideogram4.6 /tmp/ideogram46-src
git -C /tmp/ideogram46-src checkout 8d4685de
python3 -m pip install gguf==0.19.0 safetensors einops numpy
python3 tools/prepare_ideogram46.py /path/to/Ideogram-4.6-dev \
  /tmp/ideogram46-src "$HOME/.local/share/oxe/ideogram46"
```

The helper copies only Qwen language embeddings, 36 causal blocks and the BPE tokenizer to `text.gguf`. It preserves BF16, F16 or F32 tensor storage. It converts the Diffusers VAE names and imports the pinned shift and scale vectors into `manifest.json`. The transformer stays in its original directory. The reader accepts separate or fused QKV in floating-point safetensors. FP8 and NF4 packages require other loaders. The helper has been tested on synthetic tensor inventories only.

## Register and serve

Append the model section to your existing `~/.config/oxe/models.toml`. Use the absolute manifest path on your machine. The listener defaults to `127.0.0.1:8090`. Keep this service on loopback. The supervisor accepts arbitrary client bearer tokens.

```toml
[models.ideogram-46]
kind = "image"
model = "/absolute/path/to/ideogram46/manifest.json"
fast_mode = true
turbo_mode = true
```

With port 8090 free, run the following. Use a user service with `MemorySwapMax=0` for no-swap operation. Point any existing top-level `binary` setting at this build's `oxe-server`.

```sh
systemd-run --user --scope -p MemorySwapMax=0 \
  "$PWD/target/release/oxe" serve --config "$HOME/.config/oxe/models.toml"
```

For a dedicated image-only listener, use `oxe-server --engine image --model /path/to/manifest.json --alias art --fast-alias art:fast --turbo-alias art:turbo --port 8090`.

For FLUX.2 klein generation, register another image section pointing to a JSON manifest like this one. Use the Qwen3-4B encoder, compatible klein 4B GGUF, and existing oxe FLUX.2 decoder layout.

```json
{
  "architecture": "flux2-klein",
  "transformer": "/srv/oxe/klein/dit.gguf",
  "text_encoder": "/srv/oxe/klein/qwen3.gguf",
  "vae": "/srv/oxe/klein/vae.safetensors"
}
```

Klein uses the existing CPU reference sampler with four steps by default. All aliases currently use that same sampler. Klein reference edits are unsupported.

## Generate and edit

```sh
base=http://127.0.0.1:8090/v1
curl -fsS "$base/models" | jq '.data[] | select(.kind == "image")'
target/release/oxe image ideogram-46 'A letterpress card reading OXE' card.png 512x512

curl -fsS "$base/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-46","prompt":"A printed card reading OXE","n":1,"size":"512x512","quality":"auto","response_format":"b64_json","output_format":"png","seed":7,"steps":12}' \
  | jq -r '.data[0].b64_json' | base64 --decode >card.png

curl -fsS "$base/images/edits" -F model=ideogram-46:fast \
  -F 'image[]=@card.png' -F 'prompt=Change the lettering to blue' \
  | jq -r '.data[0].b64_json' | base64 --decode >edit.png
```

Codex or another local agent can send a JSON edit using only the Python standard library.

```python
import base64, json, pathlib, urllib.request

card = pathlib.Path("card.png").read_bytes()
body = dict(model="ideogram-46", image=[base64.b64encode(card).decode()],
            prompt="Use green ink and keep the text", seed=7)
req = urllib.request.Request("http://127.0.0.1:8090/v1/images/edits",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=7200) as response:
    result = json.load(response)
pathlib.Path("green.png").write_bytes(base64.b64decode(result["data"][0]["b64_json"]))
```

## Semantics and limits

- The base Ideogram ID runs 12 CFG-free Euler evaluations. It caches static conditioning projections only. The Rust fixture compares every output at zero ULP against recomputing the projections. A separate 512-value comparison against [the pinned graph](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/modeling_ideogram4_6.py) had maximum absolute error 1.32e-6 or less in the x86_64 test. A seed reproduces the local noise generator. PyTorch RNG, BF16 arithmetic and OpenCV restoration can produce different pixels.
- `:fast` and `:turbo` are experimental. They predict the deep residual using three full evaluations on nonuniform times. Block 0 verifies relative L1 drift below 0.03 or 0.09. A skip forces a refresh. The last two steps always run fully. On late accepted skips, the top 75% or 50% of output patches by velocity energy use forecasts and the remaining patches retain their previous deep features. Conditioning rows stay active. No image quality or speed guarantees. Inspect `oxe.skips`, `rejected`, `last_relative_l1` and `frozen_patches` in responses.
- For an experimental BYO-SDK build with the server's `npu-device` feature, an Ideogram manifest can set `"hmx":"fp16"` or `"hmx":"w8a8"` for relaxed aliases. Each block uses an exclusive window with 512-row panels. Only emulator dispatch has been tested. W4A8 has a planning estimate only. The dense DSP ABI lacks that format.
- Send 1–4 sequential outputs. Each uses seed + index. Explicit sizes must be multiples of 16 from 256 to 1024 per side. Generation defaults to 512². Quality values are accepted as hints. Only PNG via `b64_json` is supported. The prompt limit is 16 KiB with a further 2048 framed tokens for Ideogram. Prefer natural language. The publisher's structured caption verifier is absent.
- Edits accept 1–4 ordered PNG/JPEG references as `image` or `image[]` parts, or base64 strings in JSON. The body limit is 32 MiB with 20 MiB of reference files. Reference sides must be 256–1024 and are rounded down to multiples of 32, with at most 2048 reference tokens. Auto size restores the first reference's dimensions. Snapback defaults on for matching sizes. Set `snapback=false` to disable. A matching alpha PNG mask up to 4 MiB protects opaque pixels after restoration. Transparent pixels allow edits. This is pixel compositing.
- The worker checks available RAM and finite cgroup ancestors with reserves. Estimated process ceilings are 12 GiB on 16 GiB hosts and 26 GiB on 32 GiB hosts. Admission charges the maximum of the text file plus 3 GiB, transformer stage (6 GiB streamed Ideogram or 24 GiB expanded klein), and 4 GiB VAE stage. Base BF16 text exceeds the 16 GiB tier. A separately prepared compatible quantized language GGUF changes numerical results. These are planning bounds pending hardware qualification.

## Reproduce the checks

```sh
cargo build --locked -p server -p oxe-cli
python3 -I tools/ci/test_images.py
cargo test --locked -p image-dit -p image-flow -p image-npu --lib -- ideogram snapback_mask
cargo test --locked -p image-vae --test decoder_reference miniature_flux2
cargo test --locked -p image-vae --lib halo_uses
python3 tools/ci/ideogram_oracle.py /tmp/ideogram46-src > /tmp/velocities.json
```

The HTTP harness uses the debug-only fixture, stub chat tokenizer, and simulated supervisor memory. The child still checks real host headroom. The oracle script constructs deterministic weights and verifies upstream padding isolation. It needs only CPU PyTorch and the pinned source.
