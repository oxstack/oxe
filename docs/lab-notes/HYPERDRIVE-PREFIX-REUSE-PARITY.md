# MiniCPM5 serial prefix reuse

[Wave 8](X-ELITE-HYPERDRIVE-WAVE8-BATCH.md#shared-prompt-parity-failure)
reported 5/15 matching greedy response hashes for cached serial requests
and 15/15 for batching. The 897-token common prefix included five tokens
of the message starting at 892.

## What changes at 897

The serial cache can rewind pure-attention KV to any token. MiniCPM5 has
no recurrent state. The worker then starts a new prefill call at that
position. The batch fork planner shares complete calls and resumes at 892.

For a 920-token prompt ending in a 28-row segment, cold prefill uses seven
four-row groups. Starting at 897 leaves 23 rows, so positions 917–919 move
from GEMM to the single-row GEMV tail. In the ARM64 Q8_K activation
quantizers, the four-row path rounds the scaled float before converting
to an integer. The row path fuses multiplication with a rounding bias.
These can disagree at a half-integer. In the synthetic MiniCPM5 fixture,
token 43 gives 2 versus 3 at index 162 after the first attention norm.
That changes K before attention runs. Both calls pad attention to 1,024
positions.

A QEMU control replayed identical suffixes after rewinding the same
sequence, with no change of tokens. Across 16 synthetic 920-token cases
(last three IDs `i, i+16, i+32` for `i=0..15`), restarting at 897 changed
serialized KV in 12 cases and logits in 10. Restarting at 896 matched both
byte for byte in all 16. Both paths used the same KV truncation operation.

## Fix and scope

For a live KV rewind inside the previous prompt, the worker rounds back
to a complete four-row group relative to the active message, pre-think
split and ubatch. Here it reuses 896 tokens and replays one. Exact repeats
still bypass prefill. The cache applies the taint cap before rounding and
keeps the existing checkpoint path for recurrent engines.

The Linux ARM64 test `batch::tests::prefix_897_serial_parity` uses the
three-layer testkit model, ubatch 2,048, and distinct 919/920-token prompts.
It compares every serialized KV byte and every first-token logit bit
against uncached serial prefill for both RAM reuse and a fork at 892.
On `866a54c` under QEMU the first differing byte was 235,264
(layer 0, K head 0, position 919 at 256 bytes per row), and logits differed.
With aligned reuse both comparisons passed at 0 ULP.
Run with `cargo test --locked -p server --lib prefix_897_serial_parity`.

The synthetic test isolates a reproducible cause of divergence. The original
15-request SHA-256 comparison and throughput still need a Yoga rerun with
the 15B Q4_K_M weights and the Wave 8 HTTP settings.
