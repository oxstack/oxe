# Two-node Nano inference

The library exposes one coordinator and one worker per session. Both hosts need
the same verified Nano checkpoint at startup. Assign the same mode, context and
`OXE_NEMO_DENSE_QUANT` setting to both. Set `OXE_NEMO_DENSE_QUANT=q8_0`
on both peers for compact inference, including the expert-only worker.
`OXE_NEMO_THREADS` controls each node's persistent CPU pool. Use the **available** budget on each host in bytes, accounting for
other processes and cgroup limits. Each node checks its budget before loading
weights, including a 3 GiB reserve and a conservative KV allowance. A partition
that cannot fit fails at startup. There is no streaming fallback.

* With `Mode::LayerSplit { split: 20 }`, A embeds and runs blocks 0 through 19.
  B runs blocks 20 through 39, readout, the vocabulary head and MTP. B also
  needs the embedding for MTP. Each input position carries 36,864 bytes of
  FP32 residuals plus framing and token metadata. The first position and batch
  length identify a contiguous range.
* With `Mode::LatentExpertParallel { first_remote: 256 }`, A owns experts
  0 through 255 and the dense weights. B owns experts 256 through 511.
  Lower the cut if A needs more room for dense weights and KV. Each routed
  request carries 3,072 bytes of FP32 activations plus routing and framing.
  The reply carries 3,072 bytes **per remote expert**. A applies the original
  weights in router rank order. A token may require one exchange per MoE block.

## Embedding the executor

1. Call `nemoexp::mesh_fleet::Node::open(path, context, available, mode, worker)`
   with `worker = false` on A and `true` on B.
2. Create an `oxe_mesh::nemo::Link::new(stream, key, worker)` on each side.
   Supply a fresh shared 32-byte session secret bound to the checkpoint
   digest, partition, quantization, context and peer identities through your authenticated
   control channel. Never reuse the key. Frame authentication uses HMAC-SHA256,
   protocol version, direction and a shared sequence counter. TCP is plaintext.
   Set TCP deadlines and TCP_NODELAY. For encrypted transport use
   `Quic(handle, send, recv)` on an authenticated iroh bidirectional stream.
   Keep the connection and multithreaded Tokio runtime alive and run inference
   on blocking threads. The caller owns transport timeouts and cancellation.
3. Run `node.serve(link)` on B. Call `node.connect(link)` on A. Call
   `fleet.prefill(prompt)` for the final logits. Select a seed from those logits.
4. For greedy decoding, call `fleet.propose(seed)` then `fleet.greedy(&proposal)`.
   Emit the returned number of accepted inputs and use the returned target
   winner as the next seed. To skip MTP, pass just the seed to greedy.
   For explicit stop handling, use `fleet.verify(&proposal)` and
   `fleet.commit(keep)` instead. The caller must check draft tokens against
   the preceding target rows before accepting them. Full logits cost 1 MiB
   per position on the layer link. Only one window of up to eight inputs
   may be pending. Commit zero to roll back the whole window.
5. Call `fleet.close()` after settling the final window. On transport failure,
   discard both nodes and replay the committed prefix in a fresh session.

The parity tests use synthetic weights over TCP and QUIC loopback. They do not measure
95B checkpoint fit, physical memory bandwidth or throughput on Snapdragon.
