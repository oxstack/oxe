# Experimental Nano DFlash2

Use a local Nano target and the [TensorFold checkpoint](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2). The draft directory needs `config.json` and `model.safetensors`.

```sh
oxe serve --model "$NANO" --draft-model "$DRAFT"
oxe serve --model "$NANO" --draft-model "$DRAFT" --spec-type tree-dflash2
oxe-server --model "$NANO" --draft-model "$DRAFT" --spec-type none
```

An explicit directory selects a linear chain by default. In a model catalog, set `draft_model` to the directory and include `"--spec-type", "tree-dflash2"` in the server arguments for tree selection. Use `--spec-type none` to skip loading the draft and disable speculation. Without a directory the existing Nano policy applies.

SAM copies and enabled episodic proposals retain priority. On a miss, the draft consumes post-block readouts from target blocks 0, 10, 19, 29 and 39. It uses the target embedding and output matrices, scores the full target vocabulary and reranks the top 32 tokens per slot. Each block has one anchor and 15 masks. Tree mode expands up to 23 candidate nodes by cumulative log probability. Nano verifies one causal path at a time. If a target correction selects a sibling with descendants and both paths fit within 24 total rows, Nano rolls back and verifies the alternate path from the anchor. This can require a second target pass.

The target commits only its own winners. For sampling, the server verifies deterministic proposals with the target CDF and rewinds at the first mismatch. This preserves the plain sampler's RNG sequence. The draft uses Nano's internal block-32 Q8 packing. The 1,280 MiB fixed allowance covers packed weights and workspace. Add 40 KiB per configured context position for five layers of FP32 KV, plus 60 KiB per prefill row for taps. At 8,192 positions and a 256-row prefill batch that totals 1,615 MiB. Admission also preserves Nano's expert minimum and memory reserve.

Live rewind and snapshots truncate draft KV with the target. Nano's disk prefix cache is skipped for attached drafts. Restoring a target-only disk state clears draft history and falls back to SAM/MTP until reset. No draft weights or masks enter persisted target state.

The miniature tests exercise inference, verification and rollback. Production acceptance rates, throughput and agreement with the training implementation still require a full checkpoint run.
