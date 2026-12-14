# Local image generation and edits

This branch adds experimental image workers to `oxe serve`. One loopback listener routes chat and images by model ID. A switch goes through the supervisor's existing request lease, child shutdown, memory checks and authenticated startup. Image jobs release their weights and scratch at completion. The next chat request starts the chat worker again.

Choose `4k` for a square **4096×4096** image or `3840x2160` for UHD. For a first run, try 512×512. Attention still has quadratic compute cost, and a large request can take hours. The [Snapdragon X Plus lab note](lab-notes/V070-IMAGE-HYPERDRIVE-4K.md) reports measured synthetic blocks and separate projections. Full checkpoint generation, quality and peak memory at 4K remain unverified. Use matching client and server builds.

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
target/release/oxe image ideogram-46:fast 'Snowy mountains in ink' mountains.png 4k
target/release/oxe image ideogram-46:turbo 'An illustrated coastal panorama' coast.png 4096x688

curl -fsS "$base/images/generations" -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-46","prompt":"A printed card reading OXE","n":1,"size":"3840x2160","quality":"auto","response_format":"b64_json","output_format":"png","seed":7,"steps":12}' \
  | jq -r '.data[0].b64_json' | base64 --decode >uhd.png

curl -fsS "$base/images/edits" -F model=ideogram-46:fast \
  -F 'image[]=@card.png' -F 'prompt=Change the lettering to blue' \
  | jq -r '.data[0].b64_json' | base64 --decode >edit.png
```

Codex or another local agent can send a JSON edit using only the Python standard library.

```python
import base64, json, pathlib, urllib.request

card = pathlib.Path("card.png").read_bytes()
body = dict(model="ideogram-46", image=[base64.b64encode(card).decode()],
            prompt="Use green ink and keep the text", size="2k", snapback=False, seed=7)
req = urllib.request.Request("http://127.0.0.1:8090/v1/images/edits",
    data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=7200) as response:
    result = json.load(response)
pathlib.Path("green.png").write_bytes(base64.b64decode(result["data"][0]["b64_json"]))
```

## Semantics and limits

- The base Ideogram ID runs 12 CFG-free Euler evaluations. It caches static conditioning projections only. The Rust fixture compares every output at zero ULP against recomputing the projections. A separate 512-value comparison against [the pinned graph](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/modeling_ideogram4_6.py) had maximum absolute error 1.32e-6 or less in the x86_64 test. A seed reproduces the local noise generator. PyTorch RNG, BF16 arithmetic and OpenCV restoration can produce different pixels.
- The default CPU attention walks 64 queries by 64 keys at a time and rescales the softmax as it goes. This changes floating-point rounding relative to the previous implementation. Strict uses all rows, all keys and f32 projections.
- Opt into approximate Ideogram inference by selecting `:fast` or `:turbo`. Both use SMMLA int8 block projections on ARM with I8MM unless the manifest selects HMX. SpeCa tests block 0 drift against 0.03 or 0.09. TaylorSeer extrapolates deep residuals from three evaluated steps. A skip forces a refresh and the final two steps disable whole-trunk skips.
- Late region-adaptive sampling (RAS) keeps text, references and the highest-energy 75% or 50% of output patches. Patches whose energy changes by more than 15% also stay active after a prior energy measurement. On evaluated steps the remaining patches bypass QKV, attention and FFN in blocks 1–33 and reuse previous trunk features. On skipped steps they retain cached features instead of a forecast. Inspect `oxe.pruned_patches`, `frozen_patches`, `skips`, `rejected` and `last_relative_l1`.
- SpargeAttn-style pruning uses a maximum key norm per 64-key tile. A query omits that tile only when its scaled dot-product upper bound is more than 10 or 8 below the running maximum. This conservative test can skip nothing. Quality and speed vary by workload.
- On an attended v73 installation with a matching DSP library and the server's `npu-device` feature, set `"hmx":"fp16"`, `"hmx":"w8a8"` or `"hmx":"w4a8"` in the Ideogram manifest for relaxed aliases. One block occupies an exclusive window with up to 512 activation rows per publish. W4 weights expand to W8 records on this dense ABI. They have the same device storage cost as W8. See the lab note for device setup.
- Send 1–4 sequential outputs. Each uses seed + index. Generation defaults to 512². Specify `2k` (2048²), `4k` (4096²) or `WIDTHxHEIGHT` such as `1024x1024`, `2560x1440` or `3840x2160`. Each side must be 256–4096 pixels and divisible by 16. The longer side can be at most six times the shorter. Quality is a hint. Output is PNG via `b64_json`. Prompts allow 16 KiB and up to 2048 framed Ideogram tokens.
- Ideogram edits accept 1–4 ordered PNG/JPEG references as `image` or `image[]` parts, or base64 strings in JSON. The body limit is 32 MiB with 20 MiB of reference files. References have the same side and ratio limits and must be divisible by 32. Count one reference token per 32×32 patch, up to 20,480 combined. Auto size uses the first reference's dimensions. Snapback defaults on for matching sizes. A matching alpha PNG mask up to 4 MiB protects opaque pixels after restoration. Transparent pixels allow edits. Set `snapback=false` when changing size.

## Memory planning

The image worker checks available RAM and cgroup limits, with reserves and caps of 12 GiB on 16 GiB hosts and 26 GiB on 32 GiB hosts. An HTTP 503 from the worker reports required and available GiB and bytes. A large model may also fail supervisor admission before worker startup.

These are **admission estimates** for generation without references. Take the larger of the table value and the text GGUF size plus 3 GiB. Base BF16 text exceeds the 16 GiB tier. A separately prepared quantized encoder changes numerical results.

| Output | Output patches | Ideogram strict | Ideogram fast / turbo | Klein 4B |
|---|---:|---:|---:|---:|
| 512² | 1,024 | 6 GiB | 6 GiB | 24 GiB |
| 1024² | 4,096 | 6 GiB | 6 GiB | 24 GiB |
| 2048² | 16,384 | 6 GiB | 6.80 GiB | 24 GiB |
| 3840×2160 | 32,400 | 9.91 GiB | 10.10 GiB | 24 GiB |
| 4096² | 65,536 | 18 GiB | 18 GiB | 24 GiB |

Admission takes the peak of sequential stages. Each VAE stage reserves 2 GiB plus 1024 bytes per pixel of the output or largest reference. Global GroupNorm uses row-ordered statistics. Large direct f32 convolutions use halo stripes and reuse the residual plane. Ideogram reserves 3 GiB plus eight strict or twelve relaxed 4608-wide f32 planes for all output and reference rows and up to 2048 text rows, with a 6 GiB minimum. Leave additional room for other applications.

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
