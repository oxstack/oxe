# Route requests across oxe nodes

Use one endpoint for models hosted on different machines. Each request has one decode owner. Compatible workers can share strict GGUF prefill. The router can recommend a future layer split for a model too large for any one machine.

## Home Master + Elastic Laptops

Keep `oxe serve` and `oxe cluster serve` running on one always-on machine. Point clients at the second service. Install the everyday model on the master so it works with every laptop asleep. Each laptop runs its own `oxe serve` plus a small foreground `oxe cluster join` agent. The agent can start before the worker or network is ready.

### Always-on master

Use separate private files for client access, cluster membership and each worker. Put them under `~/.config/oxe` with mode 600. Share the first nonblank line of `join.key` only with trusted fleet administrators. **Any holder can manage all dynamic nodes and direct requests to a worker.** The router rejects reuse of an inference client key as its join key. Without a join key, membership endpoints return 404. The flag overrides `OXE_CLUSTER_JOIN_KEY_FILE`.

Follow [standalone setup](SERVE.md) for the local `oxe.service` listening on loopback port 8090 with `master.key`. Save this as `~/.config/oxe/cluster.toml`. Add other fixed nodes as needed. A keyless local worker can also be added with `--local http://127.0.0.1:8090` on the router, which skips implicit config discovery.

```toml
[nodes.home]
role = "master"
url = "http://127.0.0.1:8090"
api_key_file = "master.key"

# Optional. Omit this table for exact model selection.
[fallbacks]
qwen4-large = ["qwen4", "minicpm5"]
qwen4-preview = "qwen4"
```

Install `~/.config/systemd/user/oxe-cluster.service`. Adjust the binary location for your installation. Enable user lingering for startup without login.

```ini
[Unit]
Description=Home inference router
Wants=oxe.service
After=oxe.service

[Service]
ExecStart=%h/.local/bin/oxe cluster serve --listen 127.0.0.1:8095 --config %h/.config/oxe/cluster.toml --api-key-file %h/.config/oxe/client.key --join-key-file %h/.config/oxe/join.key
Restart=always
RestartSec=3

[Install]
WantedBy=default.target
```

Run `systemctl --user daemon-reload` then `systemctl --user enable --now oxe-cluster.service`.

### Connect across networks with iroh

Keep both HTTP services on loopback. The laptop can roam between networks without a VPN, SSH tunnel, forwarded port or advertised IP. Run the following on the master with the files above, or add `--iroh` to the master service's existing command.

```sh
cd ~/.config/oxe
oxe cluster id
oxe cluster serve --iroh --api-key-file client.key --join-key-file join.key
```

Copy the listener’s printed `oxe://` address over a trusted channel. On the laptop, run `oxe serve` on 127.0.0.1 port 8090 with its own `worker.key`. Replace MASTER_ID with the master's public key. The laptop needs the membership secret and its own worker credential.

```sh
cd ~/.config/oxe
oxe cluster id
oxe cluster join --master oxe://MASTER_ID --iroh --name laptop \
  --local http://127.0.0.1:8090 --join-key-file join.key --worker-key-file worker.key
```

The agent defaults to this local URL and uses its public key as the name if omitted. It advertises its own iroh origin and the local HTTP Host. Only the pinned master key can open streams to that loopback service. Keep the worker agent running during generation. SIGTERM drains active requests before leaving, subject to the configured drain timeout.

Check the fleet from a client with the inference key.

```sh
oxe cluster status --master oxe://MASTER_ID --api-key-file client.key --json
oxe cluster plan qwen4 --master oxe://MASTER_ID --api-key-file client.key
```

The status JSON includes `iroh_origin` for the mesh listener and each mesh worker. For static workers use `url = "oxe://WORKER_ID"` and optionally `host = "127.0.0.1:8090"` in a node table. Match the worker port if different. From the authorized master, `oxe cluster probe --nodes oxe://WORKER_ID` checks a keyless worker at the default port. Use the node table with `api_key_file` for protected workers. Avoid registering a static worker twice.

Each HTTP exchange uses one encrypted QUIC stream with ALPN `oxe/cluster/1`. iroh 1.7 prefers the hybrid key exchange `X25519MLKEM768`, which combines X25519 with a pure-Rust implementation of post-quantum ML-KEM-768. The peer's Ed25519 key authenticates the endpoint even through a relay. Public n0 discovery remains enabled. Relays bootstrap direct end-to-end encrypted P2P connections and can carry encrypted traffic when direct UDP is unavailable. They can observe connection metadata.

Both `oxe://` and `iroh://` take the same 64 lowercase hexadecimal endpoint ID in `--master`, `--nodes`, node URLs and peer allowlists. Choose the relay independently of the key.

- **Helsinki** is the default for `id`, `serve --iroh` and `join --iroh`. Both `--relay ox` and `--relay-url https://relay-hel1.oxstack.eu` select it explicitly. The advertised origin is `oxe://ID`. The `id` command only prints the configured identity and works offline.
- **Public iroh** uses `--relay public` and advertises `iroh://ID`. Clients dialing only plain iroh origins default to public relays. For a self-hosted relay, set `--relay-url https://relay.example.org` or `OXE_CLUSTER_RELAY_URL` on each machine. Either command-line flag overrides the environment.
- **Automatic enrollment** runs before using Helsinki and when dialing an `oxe://` peer. The client sends the app name, its own public ID, a millisecond timestamp and an Ed25519 signature to `https://gate.oxstack.eu/v1/enroll`. The 30-day admission is solely for relay access. Cluster authentication still applies. oxe caches the expiry per identity and gate under the oxe config directory and renews within the final 24 hours. If enrollment or the Helsinki connection fails at startup, the listener warns and advertises `iroh://ID` using public relays or direct UDP. After a gate failure, oxe retries enrollment in the background after 5, 10, then 30 seconds and once per minute thereafter. Once admitted, it can dial Helsinki peers without a restart. The listener keeps its advertised fallback address.
- For offline tests, `OXE_CLUSTER_IROH_LOCAL=1` restricts transport to loopback and disables public discovery and enrollment. Set `OXE_CLUSTER_GATE_URL=http://127.0.0.1:PORT` explicitly to exercise a local mock gate. External gates require HTTPS.

Keep the private 0600 key in `$XDG_CONFIG_HOME/oxe/iroh.key` (normally `~/.config/oxe/iroh.key`) private to one endpoint. Use `--iroh-key PATH` for separate identities. The adjacent 0600 `iroh-addrs.json` remembers direct and relay hints for reconnects.

Use separate API and join credentials. A master requires an inference key or a peer allowlist for mesh access. Repeat `--allow-peer ID` or set top-level `allowed_peers = ["WORKER_ID", "CLIENT_ID"]` before any TOML tables. Include every connecting worker and client. The combined list restricts QUIC connections before HTTP authentication. Without an API key every allowed peer can use inference.

For HTTP registration with an iroh worker, pass `--master http://127.0.0.1:8095 --iroh --allow-peer MASTER_ID` to join over a protected link. The pin must match the router's dialing identity. For iroh registration with an HTTP worker, omit `--iroh` on join and provide `--local`, `--advertise` and `--name` as below. Protect any HTTP leg carrying credentials.

### Laptop connectivity with SSH or VPN

Run the laptop worker on loopback port 8090 with `worker.key`. On the laptop, use an SSH alias for the master and keep this connection running under a service manager.

```sh
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 \
  -L 127.0.0.1:18095:127.0.0.1:8095 \
  -R 127.0.0.1:18090:127.0.0.1:8090 home-master
```

The agent connects to port 18095 and sends the master's real listener in `--master-host`. The master reaches the laptop on port 18090 and sends the worker's real listener in `--host`. Give each laptop a unique reverse port and name.

For Tailscale or WireGuard, bind both listeners to their private VPN addresses with `--allow-remote` and their respective API key files. Restrict access to the fleet. Use the master's VPN URL for `--master`, the worker's VPN URL for both `--advertise` and `--local`, and omit both Host overrides. HTTP carries the join and worker credentials in cleartext inside the protected link.

### Linux laptop

Save as `~/.config/systemd/user/oxe-join.service`. Start the tunnel before this unit and keep it alive through shutdown. Ordering the agent after the worker lets it drain first when both services stop.

```ini
[Unit]
Description=Join home inference cluster
Wants=oxe.service
After=oxe.service

[Service]
ExecStart=%h/.local/bin/oxe cluster join --master http://127.0.0.1:18095 --master-host 127.0.0.1:8095 --join-key-file %h/.config/oxe/join.key --name laptop-a --advertise http://127.0.0.1:18090 --host 127.0.0.1:8090 --local http://127.0.0.1:8090 --worker-key-file %h/.config/oxe/worker.key --priority 10 --throughput 3 --role worker --tags linux,snapdragon --lease-secs 30 --heartbeat-secs 10 --drain-timeout-secs 30
Restart=always
RestartSec=3
TimeoutStopSec=50

[Install]
WantedBy=default.target
```

Run `systemctl --user daemon-reload` and `systemctl --user enable --now oxe-join.service`. Stop the agent with `systemctl --user stop oxe-join.service` before planned sleep.

### macOS laptop

Save as `~/Library/LaunchAgents/eu.oxstack.oxe-join.plist`. This example uses reverse port 18091 for a second laptop. Change the tunnel accordingly. Adjust the executable location if necessary.

```xml
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
  <key>Label</key><string>eu.oxstack.oxe-join</string>
  <key>ProgramArguments</key><array>
    <string>/bin/sh</string><string>-c</string>
    <string>exec "$HOME/.local/bin/oxe" cluster join --master http://127.0.0.1:18095 --master-host 127.0.0.1:8095 --join-key-file "$HOME/.config/oxe/join.key" --name laptop-b --advertise http://127.0.0.1:18091 --host 127.0.0.1:8090 --local http://127.0.0.1:8090 --worker-key-file "$HOME/.config/oxe/worker.key" --priority 10 --tags macos</string>
  </array>
  <key>KeepAlive</key><true/>
  <key>ExitTimeOut</key><integer>50</integer>
</dict></plist>
```

Run `launchctl bootstrap "gui/$(id -u)" ~/Library/LaunchAgents/eu.oxstack.oxe-join.plist`. Use `launchctl bootout "gui/$(id -u)/eu.oxstack.oxe-join"` before planned shutdown.

### Check the live fleet

```sh
oxe cluster status --master http://127.0.0.1:8095 --api-key-file client.key --json
oxe cluster plan qwen4 --master http://127.0.0.1:8095 --api-key-file client.key
```

Through SSH use port 18095 and add `--master-host 127.0.0.1:8095`. Live queries use the master's inventory. Plain probes only see configured nodes. Status shows origin, state, role, priority, throughput, tags, in-flight count, lease TTL, seconds remaining and seconds since the last renewal or static health success. Plans show online placement and potential capacity when unavailable nodes return.

- Send bearer-authenticated JSON POSTs up to 16 KiB to `/_cluster/nodes/{register,heartbeat,drain,leave}`. Register takes `name`, `url`, optional `host`, `api_key`, `priority`, `throughput`, `role`, `tags` and `lease_ttl_secs` (10–300, default 30). Use letters, digits, dots, underscores and hyphens in names (1–64 ASCII characters). Other operations take `name`. Heartbeat can also change the TTL. Static names are reserved. Leave before changing an advertised address or key.
- The fleet holds up to 32 nodes. Expired entries stay visible until re-registration or reuse of a freeable slot. A health probe alone cannot renew a lease. Agents check local health before joining and renewing, drain and leave on local failure, and retry registration after network loss or a master restart.
- SIGINT and SIGTERM stop new admissions via drain. The agent polls `in_flight` until zero or the drain timeout, then leaves. Keep the worker and tunnel running until current streams finish. Abrupt power or link loss can interrupt a stream already in progress. New requests can use surviving replicas.
- In an elastic fleet, priority breaks ties after capacity, memory fit and warm-prefix scoring. Draining, offline and expired replicas disappear from the catalog. A known unavailable model returns 503. Only an explicit fallback entry allows substitution, in listed order, when no replica is online. The router rewrites the top-level model and returns `X-Oxe-Fallback-From` and `X-Oxe-Fallback-Model`. A busy online replica never triggers a model substitution.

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

The same setup works on Snapdragon X Plus. Choose each worker's backend locally. The router relies on measured load, residency and optional throughput, without assuming a speed from a chip name. Tags and non-master roles are descriptive. Set `throughput` in a node table to a positive integer relative speed measured on the same workload (default 1). In static fleets without a master role, larger `priority` wins ties (default 0).

```sh
oxe cluster probe
oxe cluster status --json
oxe cluster plan qwen4
oxe cluster plan large --json
oxe cluster serve --listen 127.0.0.1:8095 --api-key-file client.key
```

Static commands take `--config PATH`. For a quick check of keyless loopback nodes, run `oxe cluster probe --nodes http://127.0.0.1:8090,http://127.0.0.1:8091`. This bypasses the default file. With an explicit config, the URLs add `node-1`, `node-2`, etc. Use one entry per physical worker, up to 32. Point entries at worker HTTP origins, never at the router itself.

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
- POST JSON with an explicit `model` to `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/images/generations`, `/v1/messages` or `/v1/messages/count_tokens`. The router accepts 32 simultaneous connections and up to 8 MiB per request. Except for configured model substitutions, it forwards the original request bytes and mode headers. It never changes decoding mode.
- Only healthy hosts listing that exact ID qualify. A queued or saturated worker yields to one with spare capacity. Send a stable `x-oxe-session` to prefer the last successful host for this model. For short requests without a session, the router hashes up to 512 bytes of the first message or prompt/input prefix. It stores up to 4096 affinity mappings in memory. Long requests use the worker fingerprints below. A failover can require a fresh prefill.
- Next come resident copies, lower queue and stream counts (including local in-flight requests), higher priority, lower RTT rounded to milliseconds, higher throughput and more free memory. A refused connection or HTTP 503 before forwarding headers tries the next candidate. An ambiguous failure after submission ends the request. SSE events and comments stream directly with backpressure. Disconnecting closes the worker connection. A stream already started is never replayed.

### Warm routing

After a successful text response, `oxe serve` publishes one rolling SHA-256 summary in `/_local/status`. The router polls it and exposes it under `nodes[].prefix` in `/_cluster/status`. Each 128-bit digest covers another 4 KiB of serialized messages, prompt or input, up to 128 blocks. The hash includes the endpoint, exact model ID, mode header, system instructions, tools and a worker epoch bound to the child PID and model configuration. Changing JSON formatting can reduce hits. Use a different model ID for every quantization.

Workers suppress the summary while busy or asleep. A new generation replaces it and it expires after 60 seconds. The router estimates 1,024 tokens per matching block. An idle worker with a longer match wins before session affinity. Real cache reuse still requires the engine's own checks. The estimate can overstate reuse after eviction or context truncation. Status contains no prompt bytes. Treat status as private because someone who knows a candidate prefix could test for a match.

### Shared prefill preview

On two trusted aarch64 hosts with the same single-pass attention-only GGUF, opt in on **each** worker. Substitute your configured base model ID and the worker's private interface IP.

```sh
oxe serve --api-key-file node.key --mesh-gguf my-model@192.168.1.20
oxe cluster serve --config ~/.config/oxe/cluster.toml --shared-prefill auto
```

Run the second command once on the router. Use the authenticated worker connections described above. The workers must also reach each other directly over UDP on ephemeral ports. Each helper accepts one authenticated iroh handoff from the selected owner. Use dedicated worker credentials and trusted machines. Helpers receive token IDs or activations and produce KV. Reloading the supervisor configuration clears the opt-in until restart.

The initial path supports non-streaming `POST /v1/completions` requests with exactly the following fields and optional `"stream":false`. Supply real token IDs from the matching tokenizer.

```json
{"model":"my-model","prompt":[1,2,3],"temperature":0,"max_tokens":16}
```

The short example runs locally. The mesh CPU stage supports up to 8,192 input tokens and 256 output tokens within the configured context. Both `auto` (default) and `off` use fresh strict CPU stages for eligible requests on opted-in nodes. `off` disables sharing and bandwidth probes. Chat, sampled generation, relaxed modes and other request shapes use ordinary routing. Supervised resident KV stays separate.

At startup each opted-in worker measures 20 local 16-token tiles. The router measures health RTT and 64 KiB probe goodput over each worker connection, caching bandwidth for 30 seconds. Planning uses the slower leg and summed RTT as a proxy for the direct link. Model loading and tokenizer startup can reduce the realized saving. The planner requires at least 1,024 cold tokens, matching checkpoint SHA-256, sufficient memory and a predicted p95 improvement above 15%. A failed setup runs locally. A failed handoff rewinds and replays locally. The owner discards a timed-out stage and recomputes from scratch before emitting output.

Inspect `shared_prefill` on `/_cluster/status` for policy, enabled state, transfer count, selected owner and helper, predicted savings in milliseconds and the current or most recent decision. Telemetry follows request preparation and worker polls, so transitions can lag by one poll.

## Credentials

Both hops use plain HTTP. Protect remote links with encrypted tunnels or a private VPN. The router defaults to loopback and checks the Host header there. Remote binds require both `--allow-remote` and `--api-key-file PATH` (or `OXE_API_KEY_FILE`). With client keys configured, inference and status require a client bearer token. Anthropic endpoints also accept `x-api-key`. Use one client key per line.

Worker authentication is separate. The router sends the first nonblank line of each `api_key_file` as a bearer token. Relative paths resolve beside the TOML file. Inline `api_key` is also accepted. Keep files private with `chmod 600`, outside version control. Client credentials never go to workers. All authorized clients share the fleet catalog and can see node labels and status.

## Phase 2 proposal and wire contract

When all healthy nodes report less available RAM than the required budget, the planner divides the budget into equal layers rounded up to whole bytes. Each next layer goes to the node with the highest `free_bytes × throughput / (assigned_layers + 1)` that still has space. The result gives exact contiguous half-open ranges covering every layer once, or a diagnostic if the count is missing, exceeds 16384 or capacity runs out. This assumes uniform layer costs and that shards can be provisioned on every participating worker. Actual embedding, output head, KV and transport costs need per-stage admission before execution.

The proposed protocol is **not implemented** in this release.

1. Establish an authenticated, encrypted bidirectional stream per stage. Frame each message with a little-endian u32 JSON header length, UTF-8 header and exactly `payload_bytes` binary bytes. Reject headers over 64 KiB and payloads above negotiated limits before allocation.
2. `PREPARE` binds protocol version, request ID, epoch, model and tokenizer digests, layer range, context, strict mode, backend, KV layout, activation dtype and memory budget. Require `READY` from every stage before dispatch. Reject incompatible identities or gaps.
3. `STEP` carries sequence number, absolute position, token count and hidden width. The first stage consumes token IDs. Subsequent stages receive contiguous little-endian FP32 activations shaped [tokens, width]. Check dimensions and byte counts before use. Keep KV local to the request and epoch. Use bounded credits and ordered acknowledgments for backpressure.
4. The final stage returns logits to one coordinator for sampling. Commit verified positions across all stages together. On `CANCEL`, timeout or stage failure, discard uncommitted state everywhere. Restart from a verified boundary with a new epoch. Require strict numerical, replay and cache-isolation validation before enabling distributed inference.
