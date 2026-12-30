# Local image generation and edits

One loopback listener routes chat and images by model ID. A Qwen4 conversation can stay in RAM while a short-lived worker generates or edits an image.

Choose `4k` for a square **4096×4096** image or `3840x2160` for UHD. For a first run, try 512×512. Attention still has quadratic compute cost, and a large request can take hours. The [Snapdragon X Plus lab note](lab-notes/V070-IMAGE-HYPERDRIVE-4K.md) reports measured synthetic blocks and separate projections. Full checkpoint generation, quality and peak memory at 4K remain unverified. Use matching client and server builds.

## Download FLUX.2 Klein

Choose **Models → Pull FLUX.2 Klein** or **Playground → Create → Download FLUX.2 Klein** in Arcade. From a terminal, run `oxe pull flux` (also `flux-klein` or `flux2-klein`). Preview all three files and the destination with `oxe pull flux --dry-run`. The preset needs 8.92 GB of disk space and an estimated 13 GiB of RAM. RAM-based `auto` selection stays text-only.

The CLI checks the pinned sizes and SHA-256 digests for the Q8_0 transformer, Qwen3-4B Q8_0 encoder and VAE. It validates the bundle and registers `flux2-klein` using the same checks as `oxe image add`. Cancel keeps partial files. Pull again to resume. After a terminal install, reload the catalog in Arcade or restart the listener.

## Inspect and add an image model

In **Arcade → Models → Add / Inspect Image Model**, paste a local path or Hugging Face repository and choose **Inspect Image**. Arcade runs the matching `oxe` CLI in the background. **Register** appears for local checkpoints that pass the header and manifest checks. Restart the local server to pick up changes.

```sh
oxe image inspect Tongyi-MAI/Z-Image-Turbo --json
oxe image inspect /srv/oxe/klein/dit.gguf
oxe image add /srv/oxe/klein/dit.gguf --alias art --dry-run
oxe image add /srv/oxe/klein/dit.gguf --alias art
oxe image add "$HOME/.local/share/oxe/ideogram46/manifest.json"
```

For Klein, put `qwen3.gguf` and `vae.safetensors` beside the native Q8_0 transformer, or supply an existing manifest with absolute paths. For Ideogram, prepare the manifest below first. Registration uses the same locked `models.toml` as `oxe models add`. A new Klein manifest goes under `images/<alias>/` next to the catalogue. Existing aliases are protected. A dry run prints the plan or explains what is missing without writing files.

Inspection accepts a GGUF, safetensors file, shard index, Diffusers directory, prepared manifest, public Hugging Face repository or HTTPS file URL. For multiple quantizations, point at one file. For sharded weights use the index or pipeline root. Remote inspection reads at most 8 MiB across repository metadata, JSON and header ranges. A GGUF prefix can include limited read-ahead. Servers must honor byte ranges for weights. Gated repositories may require a local copy.

- **RunnableNow** means a supported runner, verified transformer inventory and matching local companion headers. Inspection does not generate an image. Local Z-Image validation binds the Qwen3 weights and reads the decoder tensors.
- **NeedsSetup** means a supported family needs local files, compatible storage, or preparation.
- **RecognizedPending** means no runner is available. Shared tensor layouts can leave the exact variant unresolved.

The weight figure counts encoded transformer tensors. The RAM suggestion rounds that figure up to GiB and adds 8 GiB for the other stages and working space. It is a planning estimate. Streaming, image size, backend and encoder choice affect actual peak memory.

## Declarative generation preview

Use an explicit local manifest for Z-Image Turbo. Run `oxe image inspect /srv/z/manifest.json` before registration. The transformer must be one GGUF or safetensors file. The runtime checks a Qwen3-4B GGUF with its tokenizer and a 16-channel FLUX.1 decoder.

```json
{"architecture":"z-image-turbo","transformer":"/srv/z/dit.gguf","text_encoder":"/srv/z/qwen3.gguf","vae":"/srv/z/vae.safetensors"}
```

For fixed-prompt testing only, a manually configured image model can use `flux1-schnell` or `flux1-dev`. Replace `text_encoder` with `conditioning` pointing to a safetensors file of at most 32 MiB. Include the exact prompt in `__metadata__.prompt`, a `t5` tensor of shape [1–1024, 4096] and a pooled `clip` vector of length 768. Automatic registration stays disabled until a CLIP and T5 prompt runner exists.

These paths accept generations up to 4096 patches (1024×1024 square). Use `:strict` for CPU execution or `:fast` for optional FP16 HMX or Apple Silicon Metal projections with CPU fallback. Turbo mode and edits are unavailable. The Euler defaults are nine steps with shift 3 for Z-Image, four unshifted steps for Schnell and 28 steps with resolution-dependent shift and guidance 3.5 for Dev. Coverage uses miniature checkpoints. Production image quality and latency remain unverified.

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
```

`ideogram-46` and `ideogram-46:fast` select the same fast mode. Use `ideogram-46:strict` for the unpacked FP32 reference or `ideogram-46:turbo` for more aggressive approximation. The same suffixes work for FLUX.2 Klein. Fast and turbo can change pixels. Available acceleration depends on the build, hardware and manifest, including HMX, Metal, SMMLA and packed VAE kernels.

Both `fast_mode` and `turbo_mode` default to true. Set `fast_mode = false` to make the base ID strict. The Fast route remains available through the automatic `:fast` alias or a configured `fast_alias`. LLMs keep their strict default.

With port 8090 free, run the following. Use a user service with `MemorySwapMax=0` for no-swap operation. Point any existing top-level `binary` setting at this build's `oxe-server`.

```sh
systemd-run --user --scope -p MemorySwapMax=0 \
  "$PWD/target/release/oxe" serve --config "$HOME/.config/oxe/models.toml"
```

For a dedicated image-only listener, use `oxe-server --engine image --model /path/to/manifest.json --alias art --port 8090`. Add `--image-strict-default` for a strict base or `--no-image-turbo` to disable the automatic turbo alias.

For FLUX.2 klein generation, register another image section pointing to a JSON manifest like this one. Use the Qwen3-4B encoder, compatible klein 4B GGUF, and existing oxe FLUX.2 decoder layout.

```json
{
  "architecture": "flux2-klein",
  "transformer": "/srv/oxe/klein/dit.gguf",
  "text_encoder": "/srv/oxe/klein/qwen3.gguf",
  "vae": "/srv/oxe/klein/vae.safetensors"
}
```

Klein defaults to four steps in Exact and Fast and three steps in Turbo. It supports generation only. The [Q8_0 transformer](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF), [Qwen3-4B Q8_0](https://huggingface.co/unsloth/Qwen3-4B-GGUF) and [FLUX.2 VAE](https://huggingface.co/unsloth/FLUX.2-VAE) can be used directly. The decoder accepts both native and Diffusers names.

On ARM64 with I8MM, Klein `:fast` and `:turbo` use parallel Q8_0 text projections, packed SMMLA transformer blocks and packed int8 VAE convolutions. Use a Q8_0 text encoder for this path. Packing runs once per image and the worker reuses transformer weights for every denoising step. Both aliases change arithmetic. Strict keeps the reference path.

On an attended v73 device with a matching DSP library and a server built with `flash-npu-device`, add either or both optional fields to the Klein manifest.

- `"npu_encoder":true` places up to 320 MiB of W8 text projections on Hexagon. The worker releases that session before loading the transformer.
- `"npu_dit":true` places up to 768 MiB of transformer projections on Hexagon for at most 2,048 combined image and text rows. W8A8 defaults to three passes on supported firmware. Set `OXN_W8A8=off` to use W8 weights with FP16 compute. The remaining projections and larger grids use the CPU.

For both Klein and Ideogram, accelerated VAE decoding selects packed convolutions per request up to 8,192 latent positions. Larger grids retain the streaming decoder. See the [Snapdragon handoff measurements](lab-notes/WAVE-HMX-IMAGE-10X.md).

## Generate and edit

```sh
base=http://127.0.0.1:8090/v1
curl -fsS "$base/models" | jq '.data[] | select(.kind == "image")'
target/release/oxe image ideogram-46 'A letterpress card reading OXE' card.png 512x512
target/release/oxe image ideogram-46:fast 'Snowy mountains in ink' mountains.png 4k
target/release/oxe image ideogram-46:turbo 'An illustrated coastal panorama' coast.png 16:9
target/release/oxe image ideogram-46 'Use the second palette on the first card' edit.png --image card.png --image coast.png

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

### Masked edits and quality

Use a PNG mask up to 4 MiB with the original dimensions of image 1. Omit `size` to deliver that size. The edit runs over the full canvas. Optional snapback restores similar areas first, then the mask blends the result with the source. Protected RGB pixels are exact even with `snapback=false`. Masked output requires PNG because JPEG compression can change protected pixels.

| `mask_mode` | Edit | Keep |
|---|---|---|
| `alpha` (default) | Transparent, alpha 0 | Opaque, alpha 255 |
| `luma` | White, 255 | Black, 0 |

Intermediate values blend proportionally. A fully opaque alpha mask returns HTTP 400. For a white-on-black mask, send this multipart request.

```sh
curl -fsS "$base/images/edits" -F model=ideogram-46:fast \
  -F 'image[]=@poster.png' -F 'mask=@letters.png' -F mask_mode=luma \
  -F 'prompt=Change only "MOON" to "NOON"' -F seed=31 \
  | jq -r '.data[0].b64_json' | base64 --decode >noon.png
```

Ideogram `:fast` and `:turbo` accept explicit `steps` from 1 to 32. When omitted, `quality` selects the schedule. `:strict` always uses 12 and rejects other explicit step counts.

| `quality` | Steps on accelerated Ideogram routes |
|---|---|
| `low` | 6 |
| `medium`, `standard` | 8 |
| `high`, `hd` | 12 |
| `auto` or absent | See automatic schedules below |

| Ideogram mode | 512×512 generation | Other generation sizes and all edits |
|---|---:|---:|
| `:strict` | 12 | 12 |
| `:fast` | 8 | 12 |
| `:turbo` | 6 | 6 |

Choose `output_format` of `png` (default) or `jpeg` (quality 95). Both return `b64_json`. Inspect `oxe.effective` for mode, steps, delivered size, initial seed, prompt seed, batch count, snapback, mask mode, Magic Prompt status, output format and timings. `oxe.ignored_fields` identifies unused style or quality hints. `/v1/models` and `oxe_list_image_models` report `magic_prompt_ready` for configured local providers, `supports_caption_object`, mask modes and polarity, output formats, per-mode step ranges, `step_defaults`, any `step_overrides` and `quality_steps`, `max_images` and streaming support.

## Streaming and Arcade

Use `--progress` to report stages and denoising steps on stderr. Use `--quality` or `--steps` to choose a schedule, and `--mask-mode alpha|luma` to set mask polarity. The CLI infers PNG or JPEG from the output filename and accepts `--output-format png|jpeg`. Masked edits require PNG.

```sh
oxe image generate ideogram-46 'A letterpress card reading "OXE"' card.png 1:1 --progress
oxe image edit ideogram-46 'Use blue ink' blue.png --image card.png --progress
```

Both JSON and multipart requests accept `stream` (default false), `partial_images` (0–3, default 1 for streams and 0 otherwise) and `oxe_progress` (default false). Set `stream` to true for a `text/event-stream` response. Each SSE event name matches the JSON `type` in its data line.

| Generation | Edit | Payload |
| --- | --- | --- |
| `image_generation.partial_image` | `image_edit.partial_image` | Zero-based `partial_image_index` and PNG in `b64_json` |
| `image_generation.completed` | `image_edit.completed` | First output in `b64_json`, remaining batch in `additional_images`, optional `revised_prompt` and `oxe` metadata |
| `oxe.image.progress` | `oxe.image.progress` | Opt-in `stage` with `current` and `total` during denoising |

Previews favor later steps. On a 12-step run, one preview uses step 9 and two use steps 8 and 10. Ideogram uses the current velocity to estimate the final image for previews only. A terminal `error` or a stream ending before completion means the request failed. Closing the stream cancels the job. Slow clients may miss intermediate progress or previews. Ideogram and declarative samplers can decode intermediate latents on inference grids up to 1,048,576 pixels. This costs extra memory and time. Leave `partial_images` at zero for progress alone. Klein reports stages only.

In **Arcade → Playground → Create**, select an edit-capable route and add references in order. Move a reference left to change its role or remove it with ×. **Match image 1** sends `auto`. Choose a shared aspect preset for a different canvas. Supported models expose Magic Prompt and the returned caption under **Revised prompt**. **Use as image 1** reuses any of the six latest results in memory while retaining the other references. Export files you want to keep before switching models.

### MCP image tools

Run `oxe setup codex --mcp-only` to preview tool registration, then add `--apply` to install without changing the chat model or provider. See [agent setup](AI_SETUP.md#inspect-and-iterate). The image HTTP timeout defaults to 1800 seconds. Set `OXE_MCP_IMAGE_TIMEOUT_SECS` and the client tool timeout for longer calls.

`oxe_generate_image`, `oxe_edit_image`, `edit_image` and `inpaint` accept the controls above. Use relative workspace paths with ASCII names. Parent directories are created for outputs. Absolute paths, traversal and symlinks are rejected. Use `overwrite: true` only to replace regular files. With `n` from 1 to 4, `renders/poster.png` becomes `renders/poster.png`, `renders/poster_2.png` and so on. Read `structuredContent.output_paths` for the batch. JPEG output takes `.jpg` or `.jpeg`.

Send a token in `params._meta.progressToken` for `notifications/progress` stage and step messages. `partial_images` requests PNGs via `notifications/oxe/image_preview`. Zero lets you track progress without previews. `preview: false` suppresses the final inline thumbnail. Example `tools/call` parameters follow.

```json
{"name":"oxe_generate_image","_meta":{"progressToken":"poster"},"arguments":{"model":"ideogram-46:turbo","prompt":"A poster reading \"MOON\"","quality":"high","n":2,"partial_images":2,"output":"renders/poster.png"}}
```

## Local Magic Prompt for Ideogram 4.6

Start `oxe serve` with an Ideogram model and a local chat model. Preview the effective prompt without starting the image worker, or expand during generation or editing.

```sh
oxe image prompt art --prompt 'A sign reading 東京' --size 16:9 --json
oxe image prompt art --prompt 'Change the sky to dusk' --image scene.png
oxe image generate art:strict 'A sign reading 東京' sign.png 16:9 --magic-prompt auto --magic-prompt-seed 7 --seed 17
oxe image edit art:strict 'Change the sky to dusk' dusk.png --image scene.png --magic-prompt on
oxe image generate art:strict --caption-file sign.json --output sign.png --seed 17
oxe image edit art:strict --caption-file dusk.json --image scene.png --output dusk.png
```

Use `POST /v1/images/prompt` for generation preflight or `POST /v1/images/prompt?edit=1` with edit references. The supervisor and worker check the same 2,048-token Qwen3 limit, including framing. Oversized input returns HTTP 400 with the measured count. The prompt, generation and edit routes accept these JSON controls. Edits also accept multipart fields.

```sh
curl -fsS "$base/images/prompt" -H 'Content-Type: application/json' \
  -d '{"model":"ideogram-46","caption":{"high_level_description":"A sign","compositional_deconstruction":{"background":"sky","elements":[{"type":"text","text":"MOON","desc":"White ink"}]}}}'
```

- `magic_prompt` defaults to `"off"`, which sends the original prompt unchanged. Both `"auto"` and `"on"` request best-effort local expansion. The preview command defaults to `"on"`. It prints the effective text or the full response with `--json`.
- `prompt_seed` (HTTP alias `magic_prompt_seed`) defaults to zero and controls chat sampling independently of image `seed`.
- `caption` accepts a JSON object or a JSON string on HTTP and MCP. For multipart use a string. A valid caption replaces `prompt` and bypasses expansion even when enabled. You can omit `prompt` in this case. Invalid explicit captions return HTTP 400 unless the request separately supplies a plain `fallback_prompt`. Use `--caption-file` for a UTF-8 file containing the object itself.

Set `magic_prompt_strict: true` with expansion or a caption to fail instead of falling back. The local provider gets at most one repair retry after syntax or intent validation fails. The verifier checks exact quoted lettering, source and target order for text replacement, common layout cues and explicit boxes. These checks cannot guarantee spelling or visual placement in the render.

The supervisor tries local vision candidates first. Edit references are sent only to a child reporting vision support, as thumbnails with a maximum side of 1024 pixels. Current text-only children rewrite the instruction without seeing images. The supervisor contacts private loopback ports only and releases chat before image admission. A standalone image worker has no chat provider. Missing providers, timeout or invalid model output leave the original prompt intact. The optional `--adapter-inventory` switch on `tools/prepare_ideogram46.py` reports missing local LoRA files. Native adapter loading is unavailable.

`oxe.magic_prompt_status` is `off`, `applied`, `repaired`, `fallback_unavailable` or `fallback_invalid`. A verified caption appears as a canonical JSON string in `oxe.effective_caption`. The response also includes `oxe.magic_prompt` with `status` (`off`, `supplied`, `expanded` or `fallback`), `provider`, `verified` and a fallback `reason` when applicable. See `oxe.timings.magic_prompt_ms` for preparation time. After verification or attempted expansion each item includes `data[i].revised_prompt`, including the original text on fallback. To replay, send that exact string as `prompt`, omit `caption`, set `magic_prompt` to `"off"` and reuse the same model, backend, mode, steps, size, references, mask and snapback. Use the returned `oxe.seed` for the batch or add the zero-based item index for one output.

### Generation caption for sign.json

```json
{
  "high_level_description": "A railway sign at dusk",
  "compositional_deconstruction": {
    "background": "A violet sky",
    "elements": [
      {"type":"text","bbox":[250,100,700,900],"text":"東京","desc":"White lettering","color_palette":["#FFFFFF"]}
    ]
  }
}
```

Keep key order and literal UTF-8 lettering. Explicit boxes are `[ymin,xmin,ymax,xmax]` with increasing coordinates in 0–1000. Generated captions keep valid boxes. The verifier removes `aspect_ratio` and orders element keys before checking them. An optional `style_description` uses `aesthetics, lighting, photo, medium` or `aesthetics, lighting, medium, art_style`, followed by optional `color_palette`. Use uppercase #RRGGBB entries, up to 16 for style and five per element. The verifier checks the compact caption against the 2048-token limit including the generation or edit framing.

### Edit caption for dusk.json

```json
{
  "instruction_caption": {
    "high_level_instruction": "Change the sky to dusk",
    "content_change_instructions": [{"type":"background_variation","desc":"Make the sky violet"}],
    "content_that_stay_the_same": [{"type":"object_reference","desc":"Keep the sign and lettering"}],
    "style_change_instructions": [],
    "style_that_stay_the_same": []
  }
}
```

## Repeating an image request

After a successful response, `oxe serve` can keep one image worker for up to 30 idle seconds or the configured `idle_unload_seconds`, whichever is shorter. A chat or audio lease, model or manifest change, memory pressure, reload or shutdown reclaims the worker. A disconnected or failed job also releases it. Keep weights immutable during a request.

To check reuse, repeat the same prompt and mode and inspect `oxe.stage_cache` in the JSON response. Each sample reports `stage`, `hit` and elapsed `ms` for prompt conditioning, transformer preparation and VAE decoder preparation. The worker still runs denoising and decoding with the requested seed. Prompt text and embeddings can remain in worker memory during the reuse window.

The worker checks spare headroom **above** the cold admission estimate on every request. At 256 MiB it can keep up to eight prompt entries in least-recently-used order. At 2.25 GiB it can also keep one decoder with its convolution packs. At 8.25 GiB it can additionally keep one transformer, either packed Klein CPU weights, a Klein reference mapping up to 5 GiB, or streamed Ideogram safetensors handles outside Apple Silicon. Declarative CPU and Metal runners can occupy the transformer slot for streamed safetensors or GGUF mappings up to 4 GiB. They retain up to 256 MiB of CPU projections and 1 GiB of Metal weights. Ideogram HMX sessions can span samples within one request. Ideogram GGUF files reopen each time. A cache miss can therefore be expected on smaller machines or larger jobs.

## Returning to Qwen4 after an image

One request lease covers the switch, inference, response and release or parking of the image worker. Before launching an image worker, the supervisor sends `POST /internal/hibernate` on the chat child's private loopback port using its bearer key. The public proxy does not route that path. A standalone server without a configured key refuses it.

At a request boundary Qwen4 joins expert prewarming, drops the expert cache and FastRPC resources, releases prefill scratch and advises the kernel to discard read-only shard pages with `MADV_DONTNEED`. The graph, repacked dense weights, draft model, KV, recurrent state, session history and WorkspaceSam remain in the original process. The supervisor checks the change in RSS, available memory and no-swap policy before retaining that child. Consecutive image jobs can share the sleeping child. Unsupported engines, failed release or insufficient headroom use the ordinary stop path. A configured prefix cache may help on restart, subject to its existing save thresholds and strict-mode limits.

The next chat request rebuilds the expert cache and reopens the original accelerator profile before inference. A matching conversation can reuse its live prefix. New messages and template suffixes still need prefill. Edited history, context limits and strict-mode taint can limit reuse. Compare `timings.cache_n` with the supervisor's hibernation log and `timings.prompt_n` with the new suffix. See the [live test](lab-notes/V070-CHAT-IMAGE-HIBERNATION.md).

### Codex or local agent recipe

Register a Qwen4 alias named `chat` and the edit-capable `ideogram-46` model above. Give the agent the following Python tool in its workspace. Keep the same message list and session header. Use a path in the workspace for the tool result so the chat history stays small. For Klein generation set `model="klein:fast"` and omit the edit call.

```python
import base64, json, pathlib, urllib.request

def post(route, **payload):
    request = urllib.request.Request("http://127.0.0.1:8090/v1/" + route,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-Oxe-Session": "project-card"})
    with urllib.request.urlopen(request, timeout=7200) as response:
        return json.load(response)

def artwork(prompt, output, source=None, model="ideogram-46"):
    job = dict(model=model, prompt=prompt, size="512x512", seed=7)
    if source:
        job["image"] = [base64.b64encode(pathlib.Path(source).read_bytes()).decode()]
    result = post("images/edits" if source else "images/generations", **job)
    pathlib.Path(output).write_bytes(base64.b64decode(result["data"][0]["b64_json"], validate=True))
    return output

messages = []
def turn(text):
    messages.append(dict(role="user", content=text))
    reply = post("chat/completions", model="chat", messages=messages, temperature=0)
    messages.append(reply["choices"][0]["message"])
    print(reply["timings"]["cache_n"], "tokens reused")
    return messages[-1]["content"]

prompt = turn("Write a short image prompt for a fox logo for our Rust project.")
artwork(prompt, "fox.png")
asset = artwork("Use green ink and preserve the silhouette", "logo.png", "fox.png")
print(turn(f"The tool saved {asset}. Write the README Markdown to embed it."))
```

## Semantics and limits

- The `ideogram-46:strict` reference requires 12 CFG-free Euler evaluations. It caches static conditioning projections only. The Rust fixture compares every output at zero ULP against recomputing the projections. A separate 512-value comparison against [the pinned graph](https://github.com/ideogram-oss/ideogram4.6/blob/8d4685de27e2ba222dee8c757842c923f4cbb67d/src/ideogram4/modeling_ideogram4_6.py) had maximum absolute error 1.32e-6 or less in the x86_64 test. A seed reproduces the local noise generator. PyTorch RNG, BF16 arithmetic and OpenCV restoration can produce different pixels.
- The default CPU attention walks 64 queries by 64 keys at a time and rescales the softmax as it goes. This changes floating-point rounding relative to the previous implementation. Strict uses all rows, all keys and f32 projections.
- Ideogram uses approximate inference in `:fast` (the default) and `:turbo` modes. Fast defaults to 8 steps for 512×512 generation and 12 for other sizes and edits. Turbo defaults to 6 steps across all generations and edits. Explicit step counts take priority. Both use SMMLA int8 block projections on ARM with I8MM unless the manifest selects HMX. SpeCa tests block 0 drift against 0.03 or 0.09. TaylorSeer extrapolates deep residuals from three evaluated steps. For six-step 512×512 turbo generation, the drift threshold is 0.13 and the predictor uses the last two evaluations. Extrapolation is capped at one observed interval. A skip forces a refresh and the final two steps disable whole-trunk skips.
- Late region-adaptive sampling (RAS) keeps text, references and the highest-energy 75% or 50% of output patches. Patches whose energy changes by more than 15% also stay active after a prior energy measurement. On evaluated steps the remaining patches bypass QKV, attention and FFN in blocks 1–33 and reuse previous trunk features. On skipped steps they retain cached features instead of a forecast. Inspect `oxe.pruned_patches`, `frozen_patches`, `skips`, `rejected` and `last_relative_l1`.
- SpargeAttn-style pruning uses a maximum key norm per 64-key tile. A query omits that tile only when its scaled dot-product upper bound is more than 10 or 8 below the running maximum. This conservative test can skip nothing. Quality and speed vary by workload.
- On an attended v73 installation with a matching DSP library and the server's `npu-device` feature, set `"hmx":"fp16"`, `"hmx":"w8a8"` or `"hmx":"w4a8"` in the Ideogram manifest for relaxed aliases. The transformer reuses one session across layers and steps. Each synchronous publish uses up to 1152 activation rows within the 32 MiB input and output limits. The W8A8 and W4A8 paths stream the text encoder through a separate W8A8 session that closes before transformer setup. W4 weights expand to W8 records on this dense ABI. They have the same device storage cost as W8. See the lab note for device setup.
- To reuse packed dense weights across steps and requests, set `OXE_IDEOGRAM_CACHE` to a private, writable directory on local disk before starting the image worker. Allow about 17 GiB for one encoder and transformer pair. The first use builds records atomically. Each hit verifies SHA-256. A worker can stage one upcoming matrix (at most 128 MiB) in host memory while HMX runs. Other hits read directly into reusable device buffers. Missing or damaged records are rebuilt from the model. The cache covers the large HMX matrices only. Keep the source files immutable during inference. Replacing or changing them creates a new cache identity based on file metadata. Remove obsolete cache directories when idle. Without this setting, Ideogram W8A8 can reuse up to 10 GiB of packed host records. A worker with transformer cache budget and at least 16 GiB available at admission can retain them across requests while at least 10 GiB remains available at request boundaries. A different model stamp, mode or format discards the records. Within a request up to 24 additional 128 MiB device slabs can hold projections across steps and samples, with one streaming slab reserved. Admission checks host and cgroup memory and leaves 6 GiB of headroom. Set `OXE_IDEOGRAM_RAM_CACHE=0` to disable both forms of weight retention.
- Send 1–4 sequential outputs. Each uses seed + index. Generation defaults to 512². Specify `2k` (2048²), `4k` (4096²) or `WIDTHxHEIGHT` such as `1024x1024`, `2560x1440` or `3840x2160`. Each side must be 256–4096 pixels and divisible by 16. The longer side can be at most six times the shorter. Both routes accept `user` and `style` (`natural` or `vivid`) as compatibility hints. Only Ideogram maps quality to steps. Local oxe does not host image URLs. Prompts allow 16 KiB and up to 2048 framed Ideogram tokens.
- Ratio presets use `1:1` (1024×1024), `16:9` (1280×720), `9:16` (720×1280), `4:5` (896×1120), `5:4` (1120×896), `3:2` (1248×832) and `21:9` (1456×624). Other positive integer `A:B` ratios up to 6:1 fit a 1024² pixel budget on a 16-pixel grid.
- Ideogram accepts 1–4 PNG/JPEG files in arrival order. Repeat CLI `--image` or multipart `image` / `image[]`. In JSON send one field, either `image` (string or array) or `images` (array of strings or objects with one `image_url` or `b64_json` key). Use inline base64 or PNG/JPEG base64 data URLs. HTTP never loads paths or downloads URLs. The request limit is 32 MiB including up to 20 MiB of reference files.
- Each original is limited to 8192 pixels per side and 20 million pixels. References scale down to the 4096² area budget and a maximum side of 4096, then round each side down to a multiple of 32. Encoded sides must be 256–4096 with at most 6:1 aspect and 20,480 combined 32×32 patches. Omit `size` or use `auto` to infer at the first snapped size and restore its original dimensions with bicubic resizing. Aligned images skip resizing. Snapback defaults on for matching delivered dimensions. A matching alpha PNG mask up to 4 MiB protects opaque pixels of the original first reference. Transparent pixels allow edits.
- Check `capabilities` on image entries in `/v1/models` for `magic_prompt`, `edit`, `max_references`, `max_side`, `max_pixels` and `presets`. Responses retain `created` and `data[].b64_json`. The `oxe` object reports delivered `width` and `height`, initial `seed`, `mode`, `reference_cache_hits` and `timings` in milliseconds. Ideogram packs references once for all samples. Up to 64 MiB of spare stage memory can retain packed rows across requests, including reordered edits. Pressure can disable retention.

## Memory planning

The image worker checks available RAM and cgroup limits, with reserves and caps of 12 GiB on 16 GiB hosts and 26 GiB on 32 GiB hosts. An HTTP 503 from the worker reports required and available GiB and bytes. A large model may also fail supervisor admission before worker startup.

These are **admission estimates** for generation without references or Vulkan scratch. Klein assumes a 4,300,644,928-byte Q8_0 transformer. Take the larger of the table value and the text GGUF size plus 3 GiB. Base BF16 text exceeds the 16 GiB tier. A separately prepared quantized encoder changes numerical results.

| Output | Output patches | Ideogram strict | Ideogram fast / turbo | Klein Q8_0 strict / fast |
|---|---:|---:|---:|---:|
| 512² | 1,024 | 6 GiB | 6 GiB | 8.71 / 10.70 GiB |
| 1024² | 4,096 | 6 GiB | 6 GiB | 9.41 / 11.41 GiB |
| 2048² | 16,384 | 6 GiB | 6.80 GiB | 12.22 / 14.22 GiB |
| 3840×2160 | 32,400 | 9.91 GiB | 10.10 GiB | 15.89 / 17.88 GiB |
| 4096² | 65,536 | 18 GiB | 18 GiB | 23.47 / 25.47 GiB |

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
