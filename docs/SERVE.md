# Running oxe standalone

`oxe serve` is one OpenAI-compatible HTTP listener in front of one supervised `oxe-server`
child. Any client that speaks the OpenAI chat-completions wire can use it: the `ox` relay
(`--wire chat_completions`), Codex, Claude Code through `ox`, or plain `curl`.

```
oxe serve [--config PATH] [--listen 127.0.0.1:8090] [--allow-remote]
```

The default config path is `${XDG_CONFIG_HOME:-$HOME/.config}/oxe/models.toml`. The listener
is loopback-only; a non-loopback `--listen` needs `--allow-remote`. Any `Authorization` bearer
token is accepted and ignored (clients like `ox` require one), so keep the listener on loopback
or put your own authenticating proxy in front of it.

## Endpoints

| Route | Meaning |
| --- | --- |
| `GET /health` | `{"status":"ok","models":N,"loaded":"<id>","state":"..."}` |
| `GET /v1/models` | every configured model, OpenAI list shape: `{"id","object":"model","created":0,"owned_by":"local","context_window":N,"context_length":N,"max_output":N}` |
| `POST /v1/chat/completions` | routed by the request's `model` field |
| `POST /v1/completions` | same routing, legacy completions path |

`context_length` is the OpenRouter spelling of the same window as `context_window`; clients that
only read one of the two (`ox`, Claude Code) otherwise assume a 1M context.

One model is resident at a time. A request for another model waits for in-flight requests,
stops the old child (TERM, then KILL after the grace period) and admits the new one only after
memory admission passes. SSE bytes are passed through unchanged: `:` comment lines (prefill
and queue progress) and in-stream `event: error` bodies reach the client verbatim. A client
disconnect closes the upstream request. An unknown model is a 404 OpenAI-style error; a full
queue is a 503 with `Retry-After: 1`. The child is unloaded after `idle_unload_seconds`
(default 600) without a request.

## Config

```toml
version = 1
# The engine binary. Default: oxe-server beside the oxe executable.
binary = "/usr/local/bin/oxe-server"
listen = "127.0.0.1:8090"
allow_remote = false
idle_unload_seconds = 600
startup_timeout_seconds = 180
# Requests that may wait for the single engine slot. 0 = no queue (503 when busy).
max_waiters = 8

[environment]
# Passed to every child. The child starts with a cleared environment that already carries
# HOME, PATH, TMPDIR, LANG and the XDG directories from oxe serve itself, and never any
# ambient credentials; entries here override that base. The private OXE_API_KEY_FILE is
# added by oxe serve and cannot be overridden.
HF_HUB_OFFLINE = "1"

[models.ornith]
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
The engine loads GGUF. Put both shards of the
[Unsloth UD-IQ2_M GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ2_M)
on the SSD you want OXE to read from. With the Hugging Face CLI installed, use:

```sh
model_dir=/mnt/data/models/Qwen4-35B-A3B-GGUF  # Set this to a directory on your SSD.
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ2_M/*' --local-dir "$model_dir"
model="$model_dir/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf"
oxe admission --model "$model" --ctx 16384 --json
oxe models add "$model" --id qwen4-35b-a3b-local --ctx 16384
```

The native `qwen4` CPU graph runs the 40-layer text backbone. The supervisor counts
backbone weights across the shards. OXE maps the n-gram table from the SSD and reads
the rows selected by each token. This profile uses ordinary autoregressive decoding.
The two shards total about 25 GiB on disk. At 16K context this quantization requires
about 17 GiB available for the no-swap memory admission check, including the engine's
scratch space and safety margin.

This profile was smoke-tested on the Lenovo IdeaCentre Mini 01Q8X10 with Snapdragon
X Plus X1P42100 (8 Oryon cores, 32 GB RAM), Omarchy Linux and an ext4 secondary NVMe.
The ARM64 release generated text from SSD-backed weights at 16K context through
the loopback OXE service and the OX gateway. The OXE API also returned a structured
function call with the expected arguments.

Qwen4 uses in-memory prompt checkpoints and assistant-token replay while the
engine is loaded. On the Mini, a repeated 37-token prompt reused 32 cached tokens.
OXE defaults to a seven-day TTL for assistant-token replay and for the optional
persistent state cache on engines that support it. For this Qwen4 profile, the
10-minute idle unload releases the in-memory inference cache with the engine process.
The GGUF weights stay on disk for the next request.

On Snapdragon, the UD-IQ2_M profile matched all eight greedy tokens from the CPU reference
(llama.cpp `a105b192467c`) after a 2,356-token prompt at 16K context. Mean KL divergence
from the reference was 0.0225. Changing the reference prefill batch from 16 to 1 gave 0.0255.

Restart a running `oxe.service` after registering a model so it reads the updated catalog.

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

The key is a placeholder: `oxe serve` accepts any bearer token. Keep it set so `ox` sends the
header it expects.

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
