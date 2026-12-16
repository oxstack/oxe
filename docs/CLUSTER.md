# Route requests across oxe nodes

Use one endpoint for models hosted on different machines. Each generation runs on one node. The router can recommend a future layer split for a model too large for any one machine.

## Connect two or more hosts

1. Follow [standalone setup](SERVE.md) on each machine. Register the same model ID on multiple hosts for failover. Keep weights, tokenizer, context and mode semantics consistent for that ID. A model available only on one host has no failover.
2. Run `oxe serve --listen 127.0.0.1:8090 --api-key-file node.key` on each worker. Use separate keys and restrict key files to their owner. Forward each remote listener over an encrypted tunnel to a different local port on the router machine. For example, `ssh -N -L 127.0.0.1:18090:127.0.0.1:8090 worker-a` uses an SSH alias. Alternatively, bind the worker to a private VPN address with `--allow-remote` and a key file.
3. Save the following example as `~/.config/oxe/cluster.toml` (under `$XDG_CONFIG_HOME/oxe` when set). Change ports and key files to match your tunnels. Remove unused workers.

```toml
[nodes.mac]
url = "http://127.0.0.1:18090"
host = "127.0.0.1:8090"
api_key_file = "mac.key"
priority = 1
role = "interactive"
tags = ["macos", "M4 Pro"]

[nodes.asahi]
url = "http://127.0.0.1:18091"
host = "127.0.0.1:8090"
api_key_file = "asahi.key"
tags = ["linux", "M2"]

[nodes.snapdragon]
url = "http://127.0.0.1:18092"
host = "127.0.0.1:8090"
api_key_file = "snapdragon.key"
tags = ["linux", "Snapdragon X Elite"]

# Example deployment budget. Replace with your actual bytes and block count.
[models.large]
required_bytes = 42949672960
layers = 64
```

The router connects to `url` and sends `host` as the HTTP Host header on every request. Without `host`, it sends the authority from `url`. For SSH tunnels, use the worker’s listener port in `host`. Loopback workers accept `127.0.0.1`, `localhost` or `[::1]` with that port. Only port 80 can be omitted.

The same setup works on Snapdragon X Plus. Choose each worker's backend locally. The router relies on measured load, residency and optional throughput, without assuming a speed from a chip name. Roles and tags are descriptive. Set `throughput` in a node table to a positive integer relative speed measured on the same workload (default 1). Larger `priority` wins ties (default 0).

```sh
oxe cluster probe
oxe cluster status --json
oxe cluster plan qwen4
oxe cluster plan large --json
oxe cluster serve --listen 127.0.0.1:8095 --api-key-file client.key
```

All commands take `--config PATH`. For a quick check of keyless loopback nodes, run `oxe cluster probe --nodes http://127.0.0.1:8090,http://127.0.0.1:8091`. This bypasses the default file. With an explicit config, the URLs add `node-1`, `node-2`, etc. Use one entry per physical worker, up to 32. Point entries at worker HTTP origins, never at the router itself.

For keyless tunnels, append `=HOST` to each URL that needs an override. This syntax works with all four commands.

```sh
oxe cluster probe --nodes http://127.0.0.1:18090=127.0.0.1:8090,http://127.0.0.1:18091=127.0.0.1:8090
```

## Discovery and placement

`probe` and `status` both print a fresh inventory and capacity totals. Use `--json` for individual node fields and `memory_reporting_nodes`. Each poll concurrently reads `/health`, `/props`, `/_local/status` and `/v1/models` with a two-second deadline and a 256 KiB limit per response. RTT includes the health connection and body. A failed health check removes the node from routing. Missing optional metadata on older workers may leave memory or platform unknown. Missing load counters count as zero. The router polls again one second after each round.

`plan MODEL` lists a primary and ordered failover replicas from healthy catalogs. A resident copy can serve even when free memory is low. For cold copies the planner excludes known insufficient memory and favors known capacity. It reports uncertainty if the budget or free RAM is unavailable. Set `required_bytes` from the deployment's admission budget including weights, KV at the intended context, scratch space and margin (see `oxe admission --help`). Set `layers` from the model's transformer block count. Catalog entries may also supply these fields. Config takes precedence. Host available memory is a snapshot and may exceed a service's cgroup allowance. The worker still makes the admission decision.

## Client API and routing

Use `http://127.0.0.1:8095/v1` as the OpenAI base URL or `http://127.0.0.1:8095` as the Anthropic base URL.

- `GET /health` succeeds when at least one worker is healthy. `GET /_cluster/status` returns the latest snapshot. `GET /v1/models` lists each healthy catalog ID once with its source node names in `nodes`.
- POST JSON with an explicit `model` to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/images/generations`, `/v1/messages` or `/v1/messages/count_tokens`. The router accepts 32 simultaneous connections and up to 8 MiB per request. It forwards the original request bytes and mode headers. It never changes decoding mode.
- Only healthy hosts listing that exact ID qualify. A queued or saturated worker yields to one with spare capacity. Send a stable `x-oxe-session` to prefer the last successful host for this model. Otherwise the router hashes up to 512 bytes of the first message or prompt/input prefix. It stores up to 4096 hash mappings in memory. No KV moves between hosts. A failover can require a fresh prefill.
- Next come resident copies, lower queue and stream counts (including local in-flight requests), higher priority, lower RTT rounded to milliseconds, higher throughput and more free memory. A refused connection or HTTP 503 before forwarding headers tries the next candidate. An ambiguous failure after submission ends the request. SSE events and comments stream directly with backpressure. Disconnecting closes the worker connection. A stream already started is never replayed.

## Credentials

Both hops use plain HTTP. Protect remote links with encrypted tunnels or a private VPN. The router defaults to loopback and checks the Host header there. Remote binds require both `--allow-remote` and `--api-key-file PATH` (or `OXE_API_KEY_FILE`). With keys configured, every endpoint requires a bearer token. Anthropic endpoints also accept `x-api-key`. Use one client key per line.

Worker authentication is separate. The router sends the first nonblank line of each `api_key_file` as a bearer token. Relative paths resolve beside the TOML file. Inline `api_key` is also accepted. Keep files private with `chmod 600`, outside version control. Client credentials never go to workers. All authorized clients share the fleet catalog and can see node labels and status.

## Phase 2 proposal and wire contract

When all healthy nodes report less available RAM than the required budget, the planner divides the budget into equal layers rounded up to whole bytes. Each next layer goes to the node with the highest `free_bytes × throughput / (assigned_layers + 1)` that still has space. The result gives exact contiguous half-open ranges covering every layer once, or a diagnostic if the count is missing, exceeds 16384 or capacity runs out. This assumes uniform layer costs and that shards can be provisioned on every participating worker. Actual embedding, output head, KV and transport costs need per-stage admission before execution.

The proposed protocol is **not implemented** in this release.

1. Establish an authenticated, encrypted bidirectional stream per stage. Frame each message with a little-endian u32 JSON header length, UTF-8 header and exactly `payload_bytes` binary bytes. Reject headers over 64 KiB and payloads above negotiated limits before allocation.
2. `PREPARE` binds protocol version, request ID, epoch, model and tokenizer digests, layer range, context, strict mode, backend, KV layout, activation dtype and memory budget. Require `READY` from every stage before dispatch. Reject incompatible identities or gaps.
3. `STEP` carries sequence number, absolute position, token count and hidden width. The first stage consumes token IDs. Subsequent stages receive contiguous little-endian FP32 activations shaped [tokens, width]. Check dimensions and byte counts before use. Keep KV local to the request and epoch. Use bounded credits and ordered acknowledgments for backpressure.
4. The final stage returns logits to one coordinator for sampling. Commit verified positions across all stages together. On `CANCEL`, timeout or stage failure, discard uncommitted state everywhere. Restart from a verified boundary with a new epoch. Require strict numerical, replay and cache-isolation validation before enabling distributed inference.
