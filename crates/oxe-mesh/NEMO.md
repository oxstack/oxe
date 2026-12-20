# Nano fleet inference

## Strict wavefront ring

Set `OXE_MESH_WAVEFRONT=1` on every rank to use
`nemoexp::mesh_fleet::wavefront::RingNode`. This opt-in library API needs
an explicit layout and connected peers. Existing two-node callers keep their
original protocol. The ring supports resident CPU inference and greedy
verification with one outstanding child. Each host independently checks its
live memory allowance, including a third GDP bank and 32 MiB for the child.

1. On each of two to five hosts, call
   `RingNode::open(path, context, available, &cuts, rank)`. Use identical
   checkpoints, context, dense quantization and strictly increasing cuts
   inside 1–39. For example, with `[7, 21, 33]`, rank 0 runs blocks 0–6
   and 33–39, embeddings, head and MTP. Ranks 1 and 2 run blocks 7–20 and
   21–32 respectively. Size the ranges for the banks each machine can hold.
2. Establish one directed link per edge, including the last rank back to
   rank 0. Use `Link::preferred` concurrently on both ends of each edge
   with an independent fresh session secret as described below. The sender
   uses `worker=false`, the receiver `worker=true`. Even two ranks need
   separate outbound and return links. Setup checks the source rank,
   checkpoint fingerprint, layout, context, quantization and math probe.
3. Run `node.serve(incoming, outgoing)` on each worker and
   `let mut ring = node.connect(outgoing, incoming)?;` on rank 0.
   Select the first greedy seed from `ring.prefill(prompt)?`.
   Call `ring.step(seed, remaining)?` for local MTP drafting and a history
   prediction, or `ring.greedy(parent, Some(child))?` to supply drafts of
   one to eight inputs each. Use `None` to run without overlap.
   Both return `(accepted, next_seed)`. Emit the last `accepted` inputs
   from `ring.tokens()` up to the stop token. Close with `ring.close()?`.
   On any error discard all links and replay the committed prefix.

Each wave forwards three unquantized FP32 residual streams per token.
Workers check monotonically increasing IDs, parent references, absolute
positions and rollback epochs. The child reads the parent's provisional GDP
state and appends KV. Only full parent acceptance and a matching target
winner promote it. Otherwise a decision advances the cancellation epoch,
workers truncate KV and replay the accepted parent journal if needed, and
the coordinator drains the cancelled result. Promotion requires no separate
acknowledgement. The activation traversal and target computation still cost
time.

`ring.counters()` reports waves sent (including prefill), promotions,
cancellations and scheduled activation hops. `ring.transport()` reports the
outgoing edge and its measured setup RTT in microseconds. Run the isolated
five-node fixture with
`cargo test --locked -p nemoexp --lib mesh_wavefront_rtt -- --ignored --nocapture`.
It uses known correct child seeds and a 2 ms delay per activation hop.
It measures overlap under full acceptance. It does not measure fleet
capacity, predictor hit rate or physical USB4 bandwidth.

## Two-node Nano inference

The library exposes one coordinator and one worker per session. Both hosts need
the same verified Nano checkpoint at startup. Assign the same mode, context and
`OXE_NEMO_DENSE_QUANT` setting to both. Set `OXE_NEMO_DENSE_QUANT=q8_0`
on both peers for compact inference, including the expert-only worker.
`OXE_NEMO_THREADS` controls each node's persistent CPU pool. Use the **available** budget on each host in bytes, accounting for
other processes and cgroup limits. Linux also clamps this budget to
`MemAvailable` and the remaining space under each visible cgroup v2
`memory.max` limit, including parent groups. Each node checks its budget before loading
weights, including a 3 GiB reserve and a conservative KV allowance. The worker
always keeps its entire partition resident. Layer splits and plans with split
expert banks require full residency on both peers.

* With `Mode::LayerSplit { split: 20 }`, A embeds and runs blocks 0 through 19.
  B runs blocks 20 through 39, readout, the vocabulary head and MTP. Only A
  loads the embedding table. This saves 1,610,612,736 bytes (1.50 GiB) on B
  for 262,144 × 3,072 BF16 values. Each boundary position carries 36,864
  bytes of FP32 residuals and a 6,144-byte embedding for MTP, plus framing
  and metadata. Rows that require more precision travel as FP32. B keeps
  up to eight recent rows. Both nodes preload every assigned expert before
  serving requests. Admission still depends on the live budget on each host.
* Use `Mode::FromEnv` to select expert ownership with
  `OXE_NEMO_FLEET_OWNERSHIP`. The default `split:208` is equivalent to
  `Mode::LatentExpertParallel { first_remote: 208 }`. A owns experts 0–207
  and all dense weights. B owns experts 208–511. All 29 banks count toward
  admission, including the MTP bank. B needs 27.44 GiB for these experts
  alone, plus the reserve. A larger cut shifts memory pressure toward A.
* Set `OXE_NEMO_FLEET_OWNERSHIP=whole:auto` on both peers with
  `Mode::FromEnv`, or use `Mode::AutoWhole`. B loads as many complete
  trunk MoE banks as fit after the reserve, up to 16. Admission fails if
  even one bank cannot fit. After the authenticated layout check, B sends
  its admitted count to A. Both prioritize the DSA MoE blocks 3, 7, 12, 17,
  22, 27, 32 and 36 in that order to overlap remote execution with the
  longer mixer. They fill remaining slots with GDP MoE blocks in model
  order. MTP stays local. Reopen A to change the count after a disconnect.
* Use `whole:N` to fix the count at 1–16 with the same DSA priority.
  B rejects a count that exceeds its budget. With `whole:16`, B owns 16 banks (25.5 GiB) and A owns the
  remaining 12 plus MTP. To mix strategies, pass
  `Mode::Planned(Arc::new(plan))` with a `FleetPlan` indexed by model
  block (0–39 for the trunk, 40 for MTP). Set each MoE entry to
  `Local`, `RemoteWholeLayer` or `SplitAt(k)`. Explicit plans bypass
  automatic placement. Non-MoE entries are unused.

### LayerSplit admission example

The Nano 95B checkpoint metadata with `q8_0` dense weights and a 4,096-token
context gives these minimum available budgets, rounded up to 0.01 GiB.
They include all 29 expert banks across the pair, the KV allowance and a
3 GiB reserve per peer. Check both hosts before loading.

| Split | A banks | A available | B banks including MTP | B available |
| --- | ---: | ---: | ---: | ---: |
| 20 | 14 | 28.57 GiB | 15 | 29.54 GiB |
| 21 | 15 | 30.25 GiB | 14 | 27.85 GiB |

## Coordinator cache for whole banks

A reserves dense weights, embeddings, the full context KV allowance,
wide scratch, any HMX allocation and 3 GiB of headroom. Each local
expert slot uses 3,342,336 bytes.
A must fit at least 80 slots for eight positions with ten routes each.
If all local experts fit, A loads them before inference. In auto mode this
happens during the first `connect`, so allow time for loading in transport
deadlines. Otherwise keep A’s checkpoint available for streaming.

For example, 20 GiB available on B leaves 17 GiB after the reserve, enough
for 10 banks at 1.59375 GiB each. A then owns 18 trunk banks and MTP,
or 9,728 experts in all. Supply the budget **before** the reserve to
`Node::open`. A 16 GiB input budget on B leaves room for eight banks.

A submits local misses before the mixer and finishes them afterward using
the single-node LFU cache and Linux io_uring path with reader fallback.
For a remote bank A sends the request before the mixer and performs no
local expert reads or LFU updates. B returns one 3 KiB FP32 weighted sum
per position. MTP proposals include cold local routes.

To reuse a Nano server `hotset.bin` for the same checkpoint, pass its bytes
to `fleet.preload(&bytes)` before prefill. Remote entries are skipped before applying
the slot limit. Save `fleet.profile()` before closing for the next session.
Resident sessions skip profile loading.

## Wide expert prefill

Set the same `OXE_NEMO_PREFILL_BATCH` on both peers (default 256, range
8–4096). Both peers reserve scratch for the effective batch, capped by
context, before admitting banks. The capacity examples above assume B=8.
Use B=8 to keep the original prompt schedule. CPU-only layer splits and
speculative verification retain their eight-position limit.

For a wider expert pass, A sends a block and row count followed by chunks
of at most 332 positions. B checks the declared size against admission and
assembles the entire batch before grouping by expert. Each frame body fits
262,145 words. Replies carry up to 341 full 768-float vectors per frame.
For split banks A puts each returned vector back at its router rank before
the FP32 sum. For whole banks B performs the same ordered sum. Local cold
experts stream once per pass without changing the decode hotset.

## Partitioned HMX prefill

Set `OXE_NEMO_HMX_PREFILL=1` on both peers for device execution with
`npu-device`, or `emu` with `npu-prefill` for testing. The handshake binds
the backend, HMX policy and effective prompt batch. Each trunk owner charges
its selected matrices rounded up to whole weight slabs, plus activation,
output and command buffers, before sizing its expert cache. Admission,
runtime preflight and placement checks use the same selection. In expert
parallel mode only A owns trunk layers. B needs no HMX session or buffers.
Use a layer split for HMX execution on both nodes.

HMX runs on eligible prompt tiles of at least 64 rows. With HMX configured,
a layer-split prompt batch over eight rows starts with a stage-prefill frame
(tag 15 and row count), followed by contiguous stage boundaries of up to
eight rows each. B validates the count against context and admitted batch,
assembles the rows and returns last-position logits. This commits the
prompt directly. Verification and smaller tails stay on CPU.

## Expert wire sizes

Each trunk MoE block with remote work uses one request and one response
for 1–8 positions, at most 28 exchanges per verification window. MTP
proposals are separate. Each request carries all ten router ranks per
position. B groups repeated IDs for parallel evaluation. Split replies
contain one FP32 vector per remote route, ordered by position then rank.
Whole-bank replies contain one rank-ordered weighted sum per position.

| Positions | FP32 request B | Compact request B | Split reply B at 6 remote routes per position | Whole-bank reply B |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3,213 | 1,005 | 18,485 | 3,125 |
| 4 | 12,669 | 3,837 | 73,781 | 12,341 |
| 8 | 25,277 | 7,613 | 147,509 | 24,629 |

Sizes include a 17-byte header and 32-byte HMAC per frame. Requests start
with three little-endian u32 words (tag, block, count), then all ten
(expert ID, FP32 weight) pairs per row in rank order, then the latent rows.
BF16 keeps tag 6 and 3,072 FP32 bytes per row. Compact modes use tag 14
and the canonical `mxfp4::Input` representation. Each row has 768 signed
INT8 bytes in channel order followed by 24 little-endian FP32 scales,
one per 32 channels. B uses the received bits directly for all ten routes.
Replies add a 4-byte tag and 3,072 bytes per vector. For split banks, A restores the
remote vectors to their original ranks and calls `weighted_routed_sum`.
For whole banks, B calls the same function in the same rank order.

The 864-byte latent is 28.125% of the FP32 size (3.56× compression).
For 4,096 rows across 16 whole banks, outgoing latent data falls from
192 MiB to 54 MiB, saving 138 MiB. Including 80 routing bytes and one
3,072-byte reply per row, the whole-bank exchange falls from 6,224 to
4,016 bytes per row (35.5% less before framing). Split savings depend
on route counts. These are byte counts, excluding transport and setup.

## LayerSplit greedy decoding

Both peers must support stage protocol v3. The authenticated partition
includes the marker `0x4e530003` after the split. Older peers fail the
layout check. The transport and expert-only protocol remain at version 2.

For each greedy window, B compares the draft suffix with the target winners
in order, keeps the seed plus the matching prefix, and settles its KV, GDP
and MTP state. One `Winners` frame returns the target IDs and a proposal
starting with the winner at the last kept position. A checks the same
prefix and settles locally. The next `propose` for that seed uses the
returned proposal without an exchange. Explicit verification still waits
for `Decide` and `Ack` because the caller controls the accepted length.

B can only run MTP in that reply while each input embedding is available.
A new winner may be unknown to A until the reply arrives. On a cache miss,
B stops drafting and can return just the verified seed. An initial draft or
`propose_full(seed)` sends the seed embedding with `Draft`. Later inputs
can use `NeedRow` and `Embedding` for up to two additional exchanges.
To start immediately with one exchange, call
`greedy(&[seed])` after prefill, then alternate `propose` and `greedy`.

Set `OXE_NEMO_FLEET_STAGGER=1` on A to opt into one exchange per committed
row instead of one per batch. After sending a verified input, A computes
the next proposed input while B finishes the current row. Both stages run
one row at a time. Intermediate `Step` replies carry the winner only as
their proposal. On a hit A forwards the prepared boundary. On a miss A
discards the speculative KV and GDP updates and returns the correct seed
for the next call. A cancelled or failed exchange invalidates the session.
Use `fleet.set_cancel` for cooperative cancellation and transport deadlines
for blocked reads. Drop the fleet and replay the committed prefix on fresh
links.

### Spec-Ahead across windows

Set `OXE_NEMO_FLEET_SPEC_AHEAD=1` on A before opening the LayerSplit node.
It defaults off and takes precedence over Stagger. Admission charges a third
GDP bank and 4 MiB for the extra row. B needs no new setting or wire format.

After sending a greedy or full-logit window, A assumes the full window will
commit. It searches the last 2,048 history tokens plus the window for a
matching suffix of up to 16 tokens, preferring recent matches. It copies the
following token or repeats the final input if no match exists. A runs its
layers on that one seed while B processes the parent. The committed bank,
parent scratch and predicted bank remain separate. The prediction owns the
appended KV tail until resolution.

Only a full commit with matching session epoch, parent window, extent and
next input can reuse the row. Greedy also checks B's settled winner. With
`verify` and `commit`, the caller samples the unchanged target logits and
supplies the next input. A mismatch drops the row and truncates the KV
vectors in fixed work per layer, independent of context length. A partial
parent commit still uses the ordinary GDP journal replay. Prefill discards
any prepared row. On failure, reconnect and replay as for Stagger.

A hit skips seed computation on the next call. If the caller adds MTP
candidates, A computes the remaining rows and sends them together with the
seed in one frame. The caller remains in control of stopping. Low hit rates
or a slow first stage can increase latency.

Run the two-task timing experiment on the small 40-block fixture with
`cargo test --locked -p nemoexp spec_ahead_lan -- --ignored --nocapture`.
It uses authenticated Unix streams with 1.78 ms delay in each direction,
24 greedy inputs from plain decoding, and widths one and two. Width two
supplies the correct second token to every mode. The timer excludes setup
and prefill. Overlap is the sum of intersections of A's predicted forward
and B's corresponding verification through settlement and proposal. These
measurements describe the fixture on one host. If A finishes during outbound
transit, the reported compute overlap is zero. To exercise simultaneous
compute with the same small matrices, run
`OXE_NEMO_THREADS=1 cargo test --locked -p nemoexp --config 'profile.test.package.nemoexp.opt-level=0' spec_ahead_lan -- --ignored --nocapture`.
Report that build separately from optimized timings. Production throughput needs
a separate full-model run on both devices.

## USB4 and Thunderbolt preference

Set `OXE_MESH_THUNDERBOLT_PREF=1` on both updated peers. During
`Link::preferred` setup the receiving peer offers up to eight temporary TCP
listeners on bridge*, thunderbolt*, usb* or link-local interfaces via the
authenticated iroh stream. The sender tries on-link routes, remapping IPv6
link-local scopes to local interface indices. A failed fast path falls
back to the configured LAN address, then iroh. Direct sockets request
TCP_NODELAY and 4 MiB send and receive buffers. The OS may cap these.
Linux busy polling remains opt-in through `OXE_NEMO_LAN_BUSY_POLL_US`.

`Link::mesh_transport_kind()` returns `thunderbolt_direct` for a preferred
candidate, `lan_direct` for ordinary TCP and `relay` for the iroh fallback.
These are selection labels. A bridge can be virtual and iroh can itself
route directly. `Link::mesh_transport_rtt_us()` measures the initiator's
authenticated setup exchange, including protocol processing.

## Direct LAN transport

For automatic transport selection, use the embedding steps below with
`node.connect_preferred(quic, key)` on A and `node.serve_preferred(quic, key)`
on B. These methods replace manual link construction and the corresponding
connect and serve calls. Both sides must opt into the negotiation API on a
fresh authenticated iroh stream, even when using the default iroh data path.
The existing v2 API remains available for peers without negotiation support.

Set `OXE_NEMO_LAN_ADDR=192.168.1.20:4400` on both hosts, substituting the
worker's interface address and a port reserved for this session. B binds
only during setup. If either side is unconfigured, the port is occupied,
or TCP setup fails, both peers select the encrypted iroh stream. An error
on the control stream aborts setup. A live session never retries inference
on another transport. Keep the iroh connection alive during negotiation.

Direct v3 derives an AES-256-GCM key with HMAC-SHA256 over a protocol label
and the ordered client and server challenges. Each side proves possession
with an encrypted Ack before exchanging the Nano layout. The 17-byte header
is visible and authenticated. The nonce encodes direction and the shared
checked sequence. Each socket uses TCP_NODELAY, a two-second setup I/O
deadline and 30 seconds per frame. Linux users can opt into QUICKACK or
busy polling as described in [ENVIRONMENT.md](../../docs/ENVIRONMENT.md).
To measure synthetic echo RTT locally, run
`cargo test --locked -p oxe-mesh --lib lan_rtt -- --ignored --nocapture`.

## Embedding the executor

1. Call `nemoexp::mesh_fleet::Node::open(path, context, available, mode, worker)`
   with `worker = false` on A and `true` on B.
2. Create an `oxe_mesh::nemo::Link::new(stream, key, worker)` on each side.
   Supply a fresh shared 32-byte session secret bound to the checkpoint
   digest, partition, quantization, context and peer identities through your authenticated
   control channel. Never reuse the key. Frame authentication uses HMAC-SHA256,
   protocol version, direction and a shared sequence counter. Version 2
   derives the frame key from fresh 32-byte challenges from both peers.
   The authenticated handshake checks dense quantization, a floating-point
   math probe, context, layout, compact expert encoding, automatic placement
   policy and HMX configuration. The probe detects differing results on
   fixed inputs and cannot certify all possible math library differences. The v2 codec alone leaves TCP plaintext. Use
   `Quic(handle, send, recv)` on an authenticated iroh bidirectional stream.
   Keep the connection and multithreaded Tokio runtime alive and run inference
   on blocking threads. The caller owns transport timeouts and cancellation.
3. Keep both nodes mutable. Run `node.serve(link)` on B for each accepted
   connection and call `node.connect(link)` concurrently on A. Call
   `fleet.prefill(prompt)` for the final logits. Select a seed from those logits.
4. For greedy decoding, call `fleet.propose(seed)` then `fleet.greedy(&proposal)`.
   Emit the returned number of accepted inputs and use the returned target
   winner as the next seed. To verify one input, pass just the seed to greedy.
   For explicit stop handling, use `fleet.verify(&proposal)` and
   `fleet.commit(keep)` instead. The caller must check draft tokens against
   the preceding target rows before accepting them. Full logits cost 1 MiB
   per position on the layer link. Only one window of up to eight inputs
   may be pending. Commit zero to roll back the whole window.
5. Call `fleet.close()` after settling the final window. On transport failure,
   drop the fleet, reconnect with fresh links and replay the committed prefix.
   Both nodes retain the loaded weights. Each worker serves one session at a time.

The parity tests use synthetic weights over local sockets, TCP and QUIC
loopback. They do not measure 95B checkpoint fit, physical memory bandwidth
or throughput on Snapdragon.
