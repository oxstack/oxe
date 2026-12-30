# Running oxe standalone

`oxe serve` is one OpenAI-compatible HTTP listener in front of a supervised `oxe-server`
child and optional in-process audio workers. Any client that speaks the OpenAI chat-completions wire can use it: the `ox` relay
(`--wire chat_completions`), Codex, Claude Code through `ox`, or plain `curl`.

```
oxe start [--check] [--model ID] [--config PATH] [--listen 127.0.0.1:8090]
oxe serve [--fair-quantum-ms N] [--allow-empty] [--config PATH] [--listen 127.0.0.1:8090] [--allow-remote] [--api-key-file PATH]
```

`oxe start` runs the router in the foreground. Use `oxe start --check` to probe CPU and RAM,
check router health and send a short, temperature-zero chat to the first text model.
Choose another with `--model ID`. The check prints the mode, other routes for the
same model, the reply, and the rates for reading the prompt and generating the reply.
It reuses the loopback listener if available. If the connection is
refused, it starts a temporary router from the catalog on a free loopback port and
stops it after the check. Use `--listen 127.0.0.1:0` to force a temporary router.
For a protected router, set `OXE_API_KEY_FILE` to the client key file.

## Choosing a mode

| Chat mode | Best for | Speed and quality | RAM, disk and switching |
| --- | --- | --- | --- |
| **Exact** · base ID or `:strict` | Coding, math, verification | Lossless for the installed model, with repeatable results at the same settings and seed. | Uses the model's usual memory. |
| **Fast** · `:fast` | Everyday work with long prompts | Starts replying sooner on supported hardware. Quality stays close to Exact, with protections for code syntax and tool calls when checking guesses. | Accelerator settings can require extra working RAM or a model reload. |
| **Turbo** · `:turbo` | Rapid iteration, summarization | Aims for the fastest replies by loosening checks on guesses. Optional shortcuts for long prompts can reduce accuracy, as can the looser checks for math, code and facts. | Helper models can use extra RAM and disk. A different launch profile reloads the model. |
| **1M Context** · `:1m` | Whole repositories, large documents | Keeps exact math and supports a 1M-token context. Older parts of the conversation take longer to read back. | Moves older chat history to SSD to save RAM. Reloads the model on switch. |

The base chat ID defaults to Exact. Chat entries normally expose `:fast` unless you disable it.
`oxe models add` enables `:turbo` when it detects support for drafting guesses. A manually
written catalog can enable it with `turbo_mode = true`.
[1M Context](#optional-1m-token-context) is opt-in on supported models.

Run `oxe models list` to see configured IDs and their context limits, or `oxe status` for
the running server's routes and memory fit. A route marked **Instant switch** shares
the base model's loaded process. Switching between models or to a route with a
different launch profile can reload the model.

## Server configuration

The default config path is `${XDG_CONFIG_HOME:-$HOME/.config}/oxe/models.toml`. By default,
the listener accepts loopback requests without a key. Send the bound port in the Host header
with `127.0.0.1`, `localhost`, or `[::1]` (the port is optional on port 80).

A non-loopback listener requires both `--allow-remote` (or `allow_remote = true`) and
`--api-key-file PATH` (defaults to `OXE_API_KEY_FILE`). Store one key per line and use
`chmod 600` on the file. Blank lines are ignored. An empty or unreadable file stops startup.
With a key file, send `Authorization: Bearer KEY` on every route, including health checks,
even on loopback. The Anthropic routes also accept `x-api-key: KEY`. The child uses a separate supervisor-generated key. Use a TLS proxy
for remote traffic because the listener speaks plain HTTP.

## Connect coding agents

For persistent user settings, close the agent and preview the changes first.
Use a model alias served by your local instance. The defaults are `qwen4` and
`http://127.0.0.1:8090`. Setup accepts HTTP loopback origins only.

```sh
oxe setup --list
oxe setup codex --dry-run --model qwen4
oxe setup codex --apply --model qwen4
oxe setup codex --check --live
oxe setup codex --uninstall
```

Append `--json` for scripts. The preview shows the exact settings to add with
API keys masked. Omit `--apply` to preview or add `--dry-run` to prevent writes.
`--no-mcp` skips the local tool server. `--check` compares installed settings and
looks for an executable `oxe` on PATH when MCP is enabled. `--live` also checks
`/health` and verifies the exact configured model ID in `/v1/models`.
Neither check runs the agent or tests generation.

In **Arcade → Settings → Connect Coding Agents**, Connect uses the displayed
model and endpoint with MCP enabled. Check includes the live probe. Remove
undoes setup. Restart the agent to load changes.

| Agent | User settings under HOME | Behavior |
| --- | --- | --- |
| `claude-code` | `.claude/settings.json` and `.claude.json` | Sets Anthropic origin for Messages, model and dummy API key. Check for inherited authentication or routing overrides before use. |
| `codex` | `.codex/config.toml` | Selects the OXE Responses provider and model. Existing model or provider selections cause a conflict. |
| `cursor` | `.cursor/mcp.json` | Local MCP only. Setup displays the URL for Override OpenAI Base URL. [Cursor cloud cannot reach loopback](https://forum.cursor.com/t/add-an-option-to-add-local-model-in-the-same-machine-or-lan-with-just-the-ip-and-http/148311). With `--no-mcp` there is nothing to install. |
| `opencode` | `.config/opencode/opencode.json` | Select the OXE model in the agent. Uses [V2](https://opencode.ai/docs/migrate-v1) for new configs and preserves V1 provider layouts. |
| `continue` | `.continue/config.yaml` | Select the OXE OpenAI-compatible model. |

Setup targets these standard paths. Check custom config locations and JSONC
files separately. Files are replaced individually by atomic rename with mode
`0600`. A private rollback snapshot under `~/.local/state/oxe/setup/` contains
the original files, which may include credentials. Keep it private until
uninstall. JSON and YAML formatting may change. Setup preserves Continue
comments in block lists and stops if it cannot preserve comments safely.
Uninstall restores unchanged files byte for byte or removes owned entries
from files with unrelated edits. It skips missing files and entries.
Changes to owned values still block removal. To change the model, endpoint or
MCP options, rerun setup with `--apply` and the new options.

## Use Claude Code or Codex locally

Start `oxe serve` with a local text model, then run one of these in another terminal.

```sh
oxe use claude
oxe use codex --model qwen4
oxe use --list
oxe use claude --endpoint http://127.0.0.1:8090 --print-command
oxe use codex --print-command
```

Both commands query `/v1/models` on an HTTP loopback endpoint and use
`OXE_API_KEY_FILE` for protected listeners. Automatic selection uses Exact or Fast, preferring the recommended or ready route when available.
Use `--model ID` to select any advertised local text route, including Turbo or 1M Context.
`oxe use --list` shows the IDs and trade-offs.
Older servers without route metadata cannot confirm a selection. Discovery disables
proxies and redirects. If discovery fails the client doesn't start. Use `--print-command`
to inspect the invocation without launching it.

The agent launch settings are for keyless listeners. Claude Code gets the
listener root and a dummy API key with inherited Anthropic authentication cleared. Codex gets a process-local Responses provider at `/v1` with WebSockets disabled.
OXE does not edit either client's configuration. These settings select the inference
endpoint. They do not sandbox the client's tools or other network activity.

## Local control protocol v1

Use `oxe serve --allow-empty` before the first model is installed. A missing or empty
catalog starts in the Empty state. Invalid configurations still fail. After adding
models, run `curl -X POST http://127.0.0.1:8090/_control/v1/reload`. The listener
keeps its address and authentication settings. A rejected catalog leaves the
previous one in service. If a request is in progress, retry after it finishes.
Direct `oxe serve FILE` listeners require a restart to replace the supplied model.

Only a loopback-bound listener accepts `/_control/v1/` requests. The peer must also be
loopback. Send the exact listener address or `localhost` with the bound port as Host.
An Origin, if present, must match `http://` plus that Host. Normal bearer authentication
still applies to protected listeners, where launch commands are withheld.

| Method | Suffix | Result |
| --- | --- | --- |
| GET | `capabilities` | Protocol and standalone API support, plus `direct`, `can_reload`, `can_edit_catalog` and the catalog `config_path` for file-backed listeners. |
| GET | `status` | Model state, active and queued counts, hardware and memory in bytes. `model_mode` gives the loaded route's default mode when known. Unknown counters are null. Warm KV is reported when the child supplies a hibernation count. `parked_workers` lists idle image and audio models still in RAM, and `has_unloadable_workers` indicates when the listener can release resident memory. |
| GET | `models` | Installed models with supervisor budgets where available, plus five curated estimates in MiB. |
| GET | `jobs` | Bounded history of engine-owned pulls. |
| POST | `reload` | Reload the configured file, emit a status event and return the updated model catalog. A busy engine returns HTTP 409. Direct listeners return HTTP 400. |
| POST | `jobs/{id}/cancel` | Cancel a queued, running or paused job. |
| GET | `integrations` | Executable availability and launch plans for the recommended text model. |
| GET | `events` | SSE snapshot followed by status and jobs updates. Slow readers receive a fresh snapshot after lagging. |

Each installed model row includes its configured `base_id`, route `mode` (strict,
fast or turbo) and `kind` (text, image or audio). Custom aliases need no suffix.
Curated estimates describe potential downloads and do not advertise routes.

Status reports `hardware.active_backend` from the current child's health reply.
It is null when the child supplies no backend telemetry. Available accelerators
describe the host separately. During a health probe, status and recommendations
can use the last known snapshot. SSE waits asynchronously for a fresh snapshot
when it cannot confirm an idle resident. Download progress updates share an
eight-per-second limit across jobs. State changes are broadcast immediately.

The curated estimates include scratch space, separate draft weights and KV at the
listed context, plus a 1 GiB host reserve in the fit check. Actual admission uses
the installed model's budget. A fleet verdict requires a known remote capacity.
The Qwen4 cartridge describes single-file built-in MTP support. The pinned
`oxe pull qwen4` preset still downloads two shards.

The v1 jobs API exposes observation and cancellation only. The Rust owner supplies
the transport and partial file for each pull. Standalone `oxe pull` runs in its own
process and does not register with a running listener.

## Install a model

Install GitHub CLI with `gh attestation verify` first. The installer uses curl for the engine and weights. Python and the Hugging Face CLI are optional.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto
```

With a local copy, preview the exact URLs and paths without network access or writes, then install on your SSD.

```sh
sh install.sh --dry-run --with-model auto --model-dir /mnt/ssd/models
sh install.sh --with-model auto --model-dir /mnt/ssd/models
```

The default directory is `${XDG_DATA_HOME:-$HOME/.local/share}/oxe/models/<preset>/`.
Auto selects `qwen4` at 30 GiB or more, `minicpm5` at 15 GiB or more and
`nanbeige` at 8 GiB or more. Linux MemTotal can exclude reserved RAM.
Pass the preset name instead of `auto` to override it. Use `--model FILE.gguf`
separately for existing weights. See [manual links and commands](../README.md#models--companion-drafters).

Rerun the same command to resume partial downloads. The installer checks SHA-256
for each shard and drafter, including existing files. It runs `oxe models add`
on the target (first shard for Qwen4), replacing the catalog entry with the
preset ID. Qwen4 downloads only the two target shards (~32 GiB). MiniCPM5
and Nanbeige also download a companion and record it as `--draft-model`.
Run `oxe doctor` to check the configured file and listener health.

The managed systemd user service or LaunchAgent runs `oxe-server` directly
with that pair. The installer checks its running state and loopback `/health`.
Pass `--no-service` to register only and print a foreground command.
To use the catalog instead, run `oxe serve` with the port free.
New LLM entries use Exact for the base ID. See [Choosing a mode](#choosing-a-mode)
for when speed and extended-context routes appear. Use `[models.qwen4]` for the installer preset.

## Updates

The installer defaults to stable. Use `sh install.sh --channel dev` or
`OXE_CHANNEL=dev sh install.sh` for the rolling signed build from main.
On the 32 GiB or larger tier, model filenames containing Qwen4 get 262144
tokens with `OXE_QWEN4_NVME_KV=auto`, and MiniCPM5 gets 131072 tokens.
Other filenames keep 65536 tokens. Check the plan with `--dry-run`.

```sh
oxe update --channel dev --check   # preview without writing files
oxe update --channel dev           # install and track dev
oxe update                         # follow the saved channel
oxe update --channel stable        # return to stable even if older
```

Successful explicit selections in `oxe update` and Arcade share
`$XDG_CONFIG_HOME/oxe/update-channel` (default `~/.config/oxe/update-channel`).
Until that file exists, both use the installer’s `<prefix>/lib/oxe/update-channel`.
If neither exists, the default is stable. `OXE_UPDATE_CHANNEL` overrides the file for one invocation,
and `--channel` takes precedence. Busy skips and failed updates preserve the
previous selection. A one-off `--version vX.Y.Z` pins a stable release.
Reinstalls and downgrades outside an explicit channel switch require `--force`.

`oxe --version` reports the CI stamp, for example `0.7.1-dev.42+1a2b3c4`.
Archives and installation directories use `v0.7.1-dev.42.1a2b3c4`. The
numeric commit count orders dev builds before the corresponding stable version.
A different SHA at the same count triggers an update.

The updater downloads with curl and checks SHA-256.
Manual and scheduled updates use `gh attestation verify` to verify the release bundle
against the oxstack/oxe workflow for the channel (`release.yml` or `dev-build.yml`).
Dev updates and `--require-attestation` always require GitHub CLI (`gh`).

On macOS, update the bundled CLI through **OXE Arcade → Settings → Install & Restart**.
For standalone stable updates when `gh` is absent, the updater checks SHA-256 and
verifies both binaries against the installed CLI’s Apple Developer ID team before
running either. Both must have a secure timestamp and hardened runtime.

For a trusted offline stable Linux mirror, `--allow-unverified-provenance` permits checksum-only
installation if the bundle or `gh` is missing. A checksum from the same mirror
cannot establish authenticity. Failed verification still stops the update.
Only point `--base-url`
at a trusted mirror serving `/latest` JSON for stable or `/tags/dev`
JSON with asset names for dev, plus `/download/<tag>/` assets (tag `dev` for dev).

Service installs schedule `oxe update --if-idle` every six hours via the user
`oxe-update.timer` on Linux or `eu.oxstack.oxe.update` on macOS. Pass
`--no-auto-update` or `--no-service` to the installer to skip scheduling.
The updater reads the loopback `listen` in `models.toml` (default port 8090).
Busy servers and older servers without an activity counter skip that run.
An active service restarts after the swap. If restart fails or `/v1/models`
doesn't return HTTP 200 within 20 seconds, the updater restores the previous
files and restarts the service again. For authenticated or custom listeners,
use `--no-restart` and restart manually when idle. Use `--prefix DIR` to override
the inferred installation directory. Models and configuration stay in place.

## Check the installation

Run `oxe doctor` for a read-only check or `oxe doctor --json` for machine-readable
results (memory in bytes). It checks CPU features, accelerators, available RAM,
the user service or LaunchAgent and the catalog's `listen` address. Linux reports
swap accounting and the update timer. Review tips before changing a model's
checkpoint count. The compact Qwen4 profile deliberately uses two checkpoints.
Probes send no credentials, so protected listeners can report unavailable.

When `--session-ram-bytes` is omitted, the server budgets 512 MiB for parked
sessions at 24 GiB of detected RAM or more, 256 MiB at 16 to under 24 GiB,
and zero below that or if RAM is unknown. Explicit byte counts win, including
`0` to disable parking in RAM. New Qwen4 profiles include this budget in admission. Existing profiles with
`--session-ram-bytes 0` still run requests to completion.

## Endpoints

| Route | Meaning |
| --- | --- |
| `GET /health` | `{"status":"ok","models":N,"loaded":"<id>","state":"..."}` |
| `GET /v1/models` | Configured models and aliases. Text rows include `id`, `context_window`, `context_length`, `max_output`, `description` and `oxe_mode_info` with the mode title, trade-offs and switch behavior. |
| `POST /v1/chat/completions` | routed by the request's `model` field |
| `POST /v1/messages` | Anthropic Messages JSON or SSE with `stream: true`. |
| `POST /v1/messages/count_tokens` | Count the rendered chat prompt with the selected model’s tokenizer. |
| `POST /v1/completions` | same routing, legacy completions path |
| `POST /v1/responses` or `/responses` | Stateless JSON or SSE. Send `model` and full `input` history on each turn. Omit `previous_response_id`. |
| `POST /v1/images/generations`, `POST /v1/images/edits` | Select a configured image model. |
| `GET /props`, `GET /_local/status` | Same discovery JSON with `active_model`, `hibernated_models`, `model_limits`, `active_requests`, `queued_requests`, `max_concurrent` and `oxe_hints`. |
| `GET /v1/realtime?model=ID` | Native WebSocket v13 upgrade without Origin. Requires `kind = "realtime"`. |
| `POST /v1/audio/speech` | JSON with `model`, `input`, `voice` (`fish` or `fixture`) and `response_format` (`pcm` or `wav`). |
| `POST /v1/audio/transcriptions` | Synthetic fixture signals only. Multipart `model` and `file` (canonical 24 kHz mono PCM16 WAV), optional `response_format` (`json` or `text`). |

`context_length` is the OpenRouter spelling of the same window as `context_window`; clients that
only read one of the two (`ox`, Claude Code) otherwise assume a 1M context.

The installer starts `oxe-server` directly on Linux. To use the catalog and audio routes,
run `oxe serve` on a free port. Its discovery response differs from the single engine’s `/props`.

### Anthropic Messages

Point Claude Code, OX or an Anthropic SDK at either listener. Use the base URL without
`/v1` and replace `lab` with a text model ID from `GET /v1/models`. Replace the
loopback placeholder with your configured key if authentication is enabled.

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8090
export ANTHROPIC_API_KEY=local-only
claude --model lab
```

Send the full conversation each turn, including assistant `tool_use` blocks and
matching user `tool_result` blocks. Generation requires a positive integer
`max_tokens`. For a count without generation, send the same history, system
prompt, tools and thinking settings to `/v1/messages/count_tokens`. You can omit
`max_tokens` there. Cache hints are ignored. The engine manages prefix reuse.

### Choosing a model ID

For Exact text generation, send the base ID from `GET /v1/models`, for example
`"model": "lab"`. When Exact uses guesses to speed up replies, it verifies them
against the full model. At temperature zero, it keeps the model's choice at each step.
Omit `kind` or use `"text"`, `"chat"` or `"llm"`.

Use the IDs reported by the server. To customize the route names, set
`fast_alias` or `turbo_alias`. Some Fast and Turbo profiles also use lower
precision to read prompts on supported hardware.
The standalone server still accepts `--fast-alias` and `--turbo-alias`.
These options can change output. Omit mode overrides in headers and request
bodies for strict decoding.

Register an image manifest with `oxe models add /path/to/manifest.json --kind image --id ideogram-46`.
Use the same command with the Klein manifest and `--id flux2-klein`.

For [image generation and edits](IMAGES.md), `kind = "image"` defaults to fast when
`fast_mode` is omitted or true. The base ID and `:fast` use the same path.
Ideogram defaults to 12 steps in `:strict` at reference precision, 8 steps
in `:fast` for 512×512 generation and 12 for other sizes and edits, and
6 steps in `:turbo` for every size and edit. Setting `fast_mode = false`
makes the base ID strict. The Fast route remains available through the
automatic `:fast` alias or a configured `fast_alias`. Check `GET /v1/models` for configured IDs
and `oxe.mode` in the image response for the mode used.

### Warm the first turn

For text models, `GET /props` advertises `oxe_hints.prefill_only` and
`oxe_hints.cache_warming`. oxa v0.2.3 checks the first flag for boot preload
when `cacheWarming` is enabled and `oxa.bootPreload` is true. Send the system
message and tools to `POST /v1/chat/completions` with `max_tokens: 0`,
`X-Oxe-Priority: background` and `X-Oxe-Snapshot: keep`. A successful response
reports zero completion tokens. Reuse the same model, session, tools and messages
and append the first user message. Compare `usage.prompt_tokens_details.cached_tokens`
with the warm response's `usage.prompt_tokens`.

### Audio preview in v0.7.1

Add this synthetic model to the catalog to test the transport without downloading weights.

```toml
[models.voice-test]
kind = "realtime"
model = "dual-ar-fixture-v1"
```

For real speech, use an absolute path to a local S2-Pro directory as `model` and
`fish` as the voice. See [the audio test catalog](../tools/audio/wave2.sh).
Speech input accepts 1–128 UTF-8 bytes without control characters. Audio uploads
have a 320 KiB limit including multipart framing and a five-second upload deadline.

### Scheduling

By default, two chats or agents can share a text model. Set `max_concurrent`
in its `[models.ID]` table to change the limit (1–32, shared by mode aliases).
Use `1` to serialize a particular model. Queued work runs in FIFO order.
A pending switch, image or exclusive audio job blocks later chats until active streams drain.

With fair scheduling enabled, set `"priority": "interactive"` (or `"high"`) on
a completion, chat completion or Messages request for latency-sensitive turns.
Other values and omitted priority use normal scheduling. This applies once the
request reaches the engine, after supervisor admission. A normal generation yields
at the next safe decode step or prefill submission boundary. Classes alternate
under contention, with FIFO rotation within a class and a 64 ms cap on the
interactive quantum. Each turn can complete at least one submission. With
`--ubatch-size 32` the ordinary two-ubatch prefill boundary is 64 tokens.
Larger batches, grouped or resident graphs and speculative verification can
take longer. The scheduler preserves the original batch schedule. Ephemeral
and prefill-only requests, and sessions that cannot fit the park budget, run
to completion.

One audio worker can share a ready text child with `max_concurrent >= 2`
without taking a chat slot. This requires at least 24 GiB physical memory,
zero swap use and a zero swap limit in the service cgroup. Both MemAvailable
and cgroup-aware image headroom must cover the full text launch budget, the
audio reservation (8 GiB for a real model, 6 GiB for the full fixture, 256 MiB
otherwise) and another 1 GiB. Set `OXE_AUDIO_EXCLUSIVE=1` to force the
exclusive path. On insufficient or unknown headroom the router also uses the
exclusive path, which can hibernate the text child. A lease timeout (2 seconds)
or failed final memory check returns busy.

```sh
oxe settings                         # inspect multi_stream
oxe settings set multi_stream off    # single-stream FIFO
oxe settings set multi_stream on     # restore concurrent turns
```

The CLI also accepts `true` and `false`. Arcade’s **Settings → Multi-stream
concurrency** uses the same `arcade.json` preference. Restart the local router
to apply changes. The preference defaults to on for older settings files.

For one launch, use `oxe serve --fair-quantum-ms 0` or
`OXE_FAIR_QUANTUM_MS=0 oxe serve` for FIFO. Positive values set the minimum
turn in milliseconds (default 250, maximum 600000). The serve flag takes
precedence over model arguments, then the configured or inherited environment,
then the preference. Direct `oxe-server` accepts the same flag and environment
variable and reports `multi_stream` and `fair_quantum_ms` at `/health`.
See [native HTTP batching](ENVIRONMENT.md) for the separate `OXE_HTTP_BATCH=on` option.

On Snapdragon X and Qwen4 Metal, a lone stream makes no suspension copy.
With a waiting peer, decode yields at a token boundary after at least 250 ms
by default or eight times the last switch cost, whichever is longer. Prefill
runs uninterrupted. Suspended sessions share the parked-session RAM budget.
If a session cannot fit, it finishes before the next one starts.
Switching text models waits for in-flight requests,
stops the old child (TERM, then KILL after the grace period) and admits the new one only after
memory admission passes. SSE bytes are passed through unchanged: `:` comment lines (prefill
and queue progress) and in-stream `event: error` bodies reach the client verbatim. A client
disconnect closes the upstream request. An unknown model is a 404 OpenAI-style error; a full
queue is a 503 with `Retry-After: 1`. The child is unloaded after `idle_unload_seconds`
(default 600) without a request.

### Apple M2 on Linux

On the base Apple M2 (`apple,t8112`), automatic CPU placement uses the four
performance cores for decode. With all eight CPUs available and dynamic
prefill enabled, it orders the prompt team as `4,5,6,7,0,1,2,3`. Small
segments still run on the decode pool. The PI controller can step down to
six and then four workers. Automatic reactive pacing remains enabled.

MiniCPM5 and Nanbeige use a 1,024-token CPU microbatch with this topology
when the context is at most 16,384 positions and the launch budget has at
least 8 GiB available. `--ubatch-size` overrides this choice. MiniCPM5
processes one such microbatch at a time under default grouping to reduce
expert scratch. File-backed weights are warmed only if the target fits the
remaining budget after the context charge and 2 GiB reserve. This is
reclaimable file cache and does not guarantee continued residency.

Short greedy MiniCPM5 DSpark requests use the request-local depth
controller unless the prompt is fully cached. On full prompt hits
fast can use the 14-expert replay router. Both choices are limited to fewer
than 256 positions on this chip. See [the environment reference](ENVIRONMENT.md)
for overrides. Strict verification and the memory-pressure SAM policy stay
in effect.

### Measuring prefill and thermal pacing

For CPU prompt chunks, `timings.wall_prefill_tps` is the same whole-prompt
rate as `prompt_per_second`. It counts fresh tokens over `prompt_ms`, including
thermal waits. Use it for performance comparisons. The diagnostic
`compute_prefill_tps` subtracts only the measured prompt waits in
`prefill_pause_ns`. It still includes other prompt work and time with a
smaller team. Neither rate measures HTTP latency. A full cache hit can
skip all prompt chunks and omit these fields.

`prefill_chunks` counts completed prompt submissions, including a separately
evaluated final token. `prefill_team_width` is the widest selected CPU team in
the request. The corresponding `/metrics` counter `oxe_prefill_team_width_total`
sums worker counts across chunks. Divide its change by the change in
`oxe_prefill_chunks_total` for the average scheduled width on a CPU run.
`oxe_prefill_tokens_total` and `oxe_prefill_compute_ns_total` count fresh tokens
and pause-adjusted time on completed requests.

`oxe_thermal_pause_count_total` (also exposed as `oxe_thermal_pauses_total`)
and `oxe_thermal_pause_ns_total` include both prefill and decode across
workers. `oxe_thermal_team_step_count_total` counts PI team changes in either
direction. Use request timings to isolate prompt pauses.

### Strict greedy exactness receipts

On `/v1/chat/completions`, `/v1/completions` and `/completion`, set
`"exactness": true` to hash the output as it is committed. Set `"verify": true`
to include the receipt and check it against a second run with speculation disabled.
Both options default to false. Ordinary requests skip hashing and replay.

For example, the server test fixture accepts this chat request.

```json
{"messages":[{"role":"user","content":"hi"}],"temperature":0,"max_tokens":3,"verify":true}
```

The following excerpt shows the fixture's result for token IDs 120, 121, 122
with winning logits of 10.0. Streams carry the receipt in the final timings frame.

```json
{
  "timings": {
    "exactness_sha256": "3e43f51b07a030830ce57a8e1a93b3742203058650165a3609fa19bb54bedc87",
    "exactness_scope": "pos_token_top1_f32",
    "exactness_tokens": 3,
    "exactness_verified": true
  }
}
```

For each generated token, append three little-endian 32-bit words to SHA-256
in order — the zero-based output position, token ID and raw IEEE 754 bits of
the target's winning logit. This includes committed EOG and stop-string tokens
even when hidden from the rendered text. Rejected drafts and unused lookahead
are excluded. A one-ULP change affects the digest. Matching receipts cover only
those records. They cannot establish equality of every logit or authenticate
a remote server.

Use strict mode and temperature zero without penalties, logit bias, JSON
constraints or a thinking budget. Unsupported combinations return HTTP 400.
Receipt requests bypass response memoization and continuous batching.
Verification requires at most 4,096 rendered prompt tokens and an effective
output limit of 0–256 tokens. Both passes start cold on the same worker and
backend. Their KV is discarded. Only the first pass emits text and contributes
decode timings. Replay delays the final response or stream frame and can
roughly double the work. A mismatch returns `exactness_verified: false`
with the original output. Receipt-only requests omit that field. Check
`draft_n` to see whether the first pass actually drafted tokens.

## Config

```toml
version = 1
# The engine binary. Default: oxe-server beside the oxe executable.
binary = "/usr/local/bin/oxe-server"
listen = "127.0.0.1:8090"
allow_remote = false
idle_unload_seconds = 600
startup_timeout_seconds = 180
# Requests that may wait for a slot or a switch. 0 = no queue (503 when busy).
max_waiters = 8

[environment]
# Passed to every child. The child starts with a cleared environment that already carries
# HOME, PATH, TMPDIR, LANG and the XDG directories from oxe serve itself, and never any
# ambient credentials; entries here override that base. The private OXE_API_KEY_FILE is
# added by oxe serve and cannot be overridden.
HF_HUB_OFFLINE = "1"

[models.ornith]
max_concurrent = 2
model = "/home/me/models/Ornith-1.0-35B-Q4_K_M.gguf"
arguments = ["--engine", "oxe", "--ctx-size", "131072", "--oxe-cpus", "0-7"]
context_window = 131072
max_output = 4096

[models.ornith.allocation_budget]
kv_bytes_per_position = 22528
scratch_bytes = 1048576
mtp_state_bytes = 1048576
margin_bytes = 1048576
```

`oxe serve` creates a fresh child API key in a private owner-only directory, passes it as
`OXE_API_KEY_FILE`, and binds each model to its own private loopback port. Do not put
`--api-key` or `OXE_API_KEY*` in the config; that is refused.

The four `allocation_budget` fields describe allocations, not the weights file: the supervisor
adds the full resident weights size and refuses the launch when the sum does not fit the
available memory (`available >= kv_bytes_per_position * round_up(ctx, 256) + scratch_bytes +
mtp_state_bytes + margin_bytes + weights_bytes`). `margin_bytes` must be positive.

## Adding a model

```sh
oxe models add ~/models/Ornith-1.0-35B-Q4_K_M.gguf --id ornith --ctx 131072
oxe models list
oxe models rm ornith
```

`models add` runs the engine's own header reader (`oxe admission`, no weights are mapped) and
stores the launch arguments and limits it reports. Narrow `max_output` by hand if you want a
smaller reply bound.

### Qwen4-35B-A3B on Snapdragon

Use an ARM64 release with the Qwen4 engine or follow the
[source build instructions](../README.md#build-from-source) for the `flash` feature.
The engine loads GGUF directly:
- **32 GiB Snapdragon X (recommended):** download [Unsloth `UD-Q4_K_S`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_S)
  (highest quality, ~21.1 GiB RSS at 64K ctx) or `UD-IQ3_S` (~18.9 GiB RSS at 64K ctx) for
  100% resident routed experts up to 64K–128K context.
- **16 GiB Snapdragon X:** download [Unsloth `UD-IQ2_M`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_M)
  (or stream `UD-IQ3_S` experts from NVMe via OXE's bounded LFU cache) at 16K–32K context.

```sh
model_dir=/mnt/data/models/Qwen4-35B-A3B-GGUF  # Set this to a directory on your SSD.
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-Q4_K_S/*' --local-dir "$model_dir"
model="$model_dir/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
oxe admission --model "$model" --ctx 65536 --json
oxe models add "$model" --id qwen4-35b-a3b-local --ctx 65536
```

Qwen4 checkpoints with a built-in `blk.40` head default to native MTP and widened SAM
(`--spec-type mtp`). On Linux AArch64 with all 256 experts resident, strict
greedy requests use a calibrated tree with a ten-row budget and up to five
draft levels. Partial residency and sampling keep the narrow path. Set
`OXE_MTP_TREE=0` for the depth-three fallback. A depth flag still pins the
maximum. [H7C measurements](lab-notes/V090-HYPERION-XELITE-H7C-VERIFY-PROMOTE.md)
showed faster prose and code on both tested quants, with slower UD cold edits
and Q3 warm edits.

`oxe update` removes legacy depth-three pins in installer-managed Qwen4
services and generated native MTP catalog arguments. Remove the installer
marker to manage a service yourself. `oxe doctor` reports overrides that can
disable the defaults.

A nearby DFlash2 file is ignored. To use it, pass
`--draft-model /path/to/Qwen4-35B-A3B-DFlash2-BF16.gguf` to `oxe models add`.
Existing explicit draft paths in `models.toml` continue to work. For coding-agent
and tool-calling workloads, the drop-in `dari-ai/Qwen4-35B-A3B-DFlash2-Agent`
checkpoint improved tool/agent decode by **+34.6% to +44.1%** (while trading
`-8.2%` to `-14.7%` on plain prose/non-tool edits) in a Snapdragon X Plus ABBA
comparison ([lab note](lab-notes/V012-QWEN4-DFLASH2-AGENT-X-PLUS.md)).

The native `qwen4` engine stores compact `Q8_0`/`Q4_0` KV (`kv_bytes_per_position = 11520`, ~12.7 KiB/tok total),
and streams the 11.5 GiB n-gram table from SSD via async `io_uring` `O_DIRECT` into a bounded
64 MiB Clock row cache. For Snapdragon X, install the [open LLVM Hexagon v73
skeleton](HEXAGON-NPU.md) and matching device runtime (optional Adreno/CPU
clock tuning via `sudo tools/snapdragon-perf-tune.sh --apply`) and pass
`--oxe-npu-prefill device --ubatch-size 2048` (`309–424 tok/s` prefill across Snapdragon X Plus /
X Elite). For `MiniCPM5-15B-A2.5B` and `Nanbeige4.3-3B`, place `MiniCPM5-15B-A2.5B-DSpark.gguf` or
`Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` alongside the base GGUF and pass
`--oxe-npu-prefill device --ubatch-size 2048` (`OXE_NPU_ATTN=auto` and `OXE_VK_ATTN=auto` are
enabled automatically out of the box while keeping strict speculative verify 100% on CPU).

Verified on Snapdragon X Plus 8c (X1P42100) and Snapdragon X Elite 12c (X1E80100),
both running Omarchy Linux with 32 GiB RAM and SCMI MEMLAT active
(see the benchmark table in [README.md](../README.md)).

Qwen4 uses in-memory prompt checkpoints and assistant-token replay while the
engine is loaded. On the Mini, a repeated 37-token prompt reused 32 cached tokens.
OXE defaults to a seven-day TTL for assistant-token replay and for the optional
persistent state cache on engines that support it. For this Qwen4 profile, the
10-minute idle unload releases the in-memory inference cache with the engine process.
The GGUF weights stay on disk for the next request.

On Snapdragon, the UD-IQ2_M profile matched all eight greedy tokens from the CPU reference
(llama.cpp `a105b192467c`) after a 2,356-token prompt at 16K context. Mean KL divergence
from the reference was 0.0225. Changing the reference prefill batch from 16 to 1 gave 0.0255.

Restart a running `oxe serve` after registering a model so it reads the updated catalog.

#### Optional 1M-token context

Add `long_ctx_1m = true` directly under `[models.qwen4-35b-a3b-local]` before
its allocation budget table and restart `oxe serve`. Select
`qwen4-35b-a3b-local:1m` to launch a separate strict worker with
`--ctx-size 1048576` and `OXE_QWEN4_NVME_KV=on`. Switching between this route
and the base model reloads the model. The base and its mode aliases keep their original window.

On Linux, Qwen4-35B-A3B defaults to `OXE_QWEN4_NVME_KV=auto`. Through 65,536
tokens the pager does no disk I/O. Larger windows use a disk-backed cache under
`~/.cache/oxe/qsa-kv` (honoring XDG). Set `OXE_QWEN4_KV_PAGE_DIR` to choose
another SSD directory. Ensure enough free space for the cold KV pages.
Set these options in the catalog's top-level `[environment]` table for supervised
workers. Use `"off"` or `"0"` to disable paging on the base model.
The Clock cache defaults to 256 MiB (`OXE_QWEN4_NVME_KV_CACHE_MB`).
Admission also reserves 64 MiB for overhead and counts the pooled indexer
across all ten layers (640 MiB at 1,048,576 tokens). Weights, workspace and
margin are separate. A RAM-backed page directory fails startup.

#### SSD prefix cache for Qwen4

To reuse a long shared system and tool prefix after an idle unload, append
these flags to the Qwen4 model's `arguments` in `models.toml`:

```text
"--prefix-cache", "/mnt/data/oxe-cache/qwen4-prefix",
"--prefix-cache-max-bytes", "4294967296",
"--prefix-cache-min-tokens", "1024",
"--prefix-cache-ttl-h", "168",
```

Use a private directory on the SSD, then restart the listener to pick up the
configuration. The cache contains token IDs and inference state from the
prefix before the first user message. On startup, OXE prunes entries that
haven't been used in seven days. The cache is capped at 4 GiB with these
settings.

The first request with a new prefix still computes it. A later request with
the same token prefix can restore it from SSD and compute the remaining
tokens. Check `timings.resume_src` for `disk` and
`usage.prompt_tokens_details.cached_tokens` for the number reused.
In a 261-token smoke test on the IdeaCentre Mini, a fresh engine reused 240
tokens from SSD and produced identical token log probabilities. An entry
aged eight days was pruned at startup and the same request recomputed it.

## Enabling 2 GiB CMA for Hexagon NPU on Snapdragon X (Omarchy)

Stock Omarchy Linux on Snapdragon X defaults to `cma=0`, leaving no contiguous memory
allocator (CMA) pool for Hexagon CDSP zero-copy `rpcmem` buffers. The previous
`cma=512M@0x0-0x1000000000` setting limited how many experts could stay resident on the NPU.

On Snapdragon X Elite 12c and X Plus 8c systems with 32 GiB RAM, a 2 GiB pool gives
Hexagon v73 **4× the zero-copy buffer capacity** of the 512 MiB pool. Linux can reuse
idle CMA pages for normal movable allocations.

Omarchy manages both systemd-boot and Limine. Replace any earlier custom `cma=` override
with the following setting.

```sh
sudo omarchy-boot-cmdline set oxe-cma cma=2G@0x0-0x1000000000
sudo omarchy-boot-rebuild
# reboot, then verify:
grep -i cma /proc/meminfo   # expect CmaTotal: 2097152 kB
```

On other Linux distributions, add `cma=2G@0x0-0x1000000000` to the bootloader kernel
command line or to `/etc/cmdline.d/oxe-cma.conf` if supported. Rebuild the UKI or
initramfs as appropriate for your distribution, reboot and verify `CmaTotal` as above.

## Importing an oxa settings file

```sh
oxe import-oxa --from ~/.oxa/agent/settings.json
oxe import-oxa --from ~/.oxa/agent/settings.json --dry-run
oxe import-oxa --from ~/.oxa/agent/settings.json --force
oxe import-oxa --from ~/.oxa/agent/settings.json --keep-binary
```

`oxa.local.models.<id>.{model,arguments}`,
`oxa.local.limits.<id>.{context_window,max_output,allocation_budget}` and
`oxa.local.environment` are converted into `models.toml`. The source file is never modified.
Existing ids refuse to be overwritten without `--force`.

`oxa.local.binary` is not copied by default: the engine stays `oxe-server` beside the `oxe`
executable. The source's path is usually another machine's install location; pass
`--keep-binary` to import it anyway. A `--dry-run` prints the resulting `models.toml` and exits
0 without writing anything.

## Using it from ox

```sh
OXE_API_KEY=local-only ox provider add oxe \
  --base-url http://127.0.0.1:8090/v1 \
  --wire chat_completions \
  --env-key OXE_API_KEY
```

The `local-only` placeholder works on keyless loopback listeners. When a key file is
configured, set `OXE_API_KEY` in the client environment to one of its keys.

## Running as a user service

`packaging/systemd/oxe.service` is a `systemd --user` unit with `MemorySwapMax=0`, which is what
the supervisor's no-swap admission checks. `MemoryMax` is optional: the per-model admission
budget refuses a launch that does not fit, with or without a hard cgroup cap.

Its `ExecStart` assumes `oxe` in `~/.local/bin`; edit that line if your binary lives elsewhere
(and the `--config` path if your `models.toml` is not in `~/.config/oxe`). Then:

```sh
install -Dm644 packaging/systemd/oxe.service ~/.config/systemd/user/oxe.service
systemctl --user daemon-reload
systemctl --user enable --now oxe
```

An OpenAI-compatible client connects to this listener. Enabling the unit starts the listener
at user login. Model discovery leaves the weights unloaded. The first completion starts the
model child, subject to its memory budget. A connection refusal means there is no reachable
listener. An HTTP 503 with an admission error gives the available and required memory.

The service tests use `OXE_SERVE_FAKE_MEMORY=1` with a fake child; that hook is internal and
must not be set in a real service.

## Matched Qwen4 agent turns

Run [bench_agent_ttft.py](../tools/bench_agent_ttft.py) from the repository root
on each idle host (Snapdragon X Elite and Apple M4 Pro). Use Python 3.11+, both Qwen4 UD-Q4_K_S
shards in the README layout, and a `llama-server` built from the
[llama.cpp v1.2.0 tag](https://github.com/ggml-org/llama.cpp/tree/v1.2.0)
on PATH. Use this branch's server for streaming IDs. On Linux with systemd,
run the Python command under `systemd-run --user --scope -p MemorySwapMax=0`
to reproduce a no-swap deployment. Allow room under home for temporary KV.

```sh
export TMPDIR=/var/tmp CARGO_TARGET_DIR=/var/tmp/oxe-target-agentbench
cargo build --release --locked -p server --bin oxe-server --features flash
python3 tools/bench_agent_ttft.py \
  --model qwen4/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf \
  --oxe "$CARGO_TARGET_DIR/release/oxe-server" --llama "$(command -v llama-server)" \
  --tokens 64 --exactness --output "agent-$(hostname -s)"
rm -rf /var/tmp/oxe-target-agentbench
```

The runner starts one loopback server at a time with a 20,480-token context.
Each size starts with an empty KV directory. Cold means zero cached prompt
tokens. The OS file cache can be warm, including from hashing weights.
The fixture fits whole Python functions within 32 tokens below 8,192 and
16,384, including instructions, repo content, shell schema and test history.
It appends a pytest call and result, edits a helper around the midpoint
and continues, then restarts each server and adds another exchange.
Prior answers are scripted so later turns stay comparable after divergence.

Both OpenAI-compatible servers receive the same token arrays through native
`/completion`, rendered once by oxe `/apply-template` with thinking disabled.
This isolates generation and prefix reuse. Chat rendering, echo splicing,
model startup and health checks are outside the measurement. With
`return_tokens: true`, oxe returns committed IDs in the final native stream
frame. The runner collects llama.cpp IDs from partial frames. Compare the
arrays directly, including hidden end tokens, and compare SHA-256 of the
concatenated UTF-8 content separately. Optional `--exactness` requests oxe's
logit receipt only. Cross-engine equality is separate from strict verification
against the same backend.

Read the Markdown scoreboard alongside the JSON (commands, host, file and
prompt hashes, IDs and server timings) and server log. Each row is one
observation. TTFT runs from HTTP dispatch to the first nonempty content
frame, wall time through stream completion. Rates use each server's reported
prompt evaluation and decode counters. Linux peak RSS is the process high
water mark through each turn. macOS reports the whole process peak for
every turn in that process. Neither measures separate accelerator allocations.

oxe enables state and prefix stores. llama.cpp explicitly saves slot zero
after turn three (save time in JSON) and restores it before turn four.
Use **Restore + TTFT** for restart comparisons. oxe's in-request restore is
already included. Inspect cached counts and resume source where available.
Zero cached tokens after restart means a miss. Check the binary hashes
against the builds used and retain the log for device settings before
publishing. Run the model-free tests with
`python3 -m unittest discover -s tools -p test_bench_agent_ttft.py -v`.
