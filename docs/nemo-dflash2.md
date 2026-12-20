# Experimental Nano DFlash2

Use a local Nano target and the [TensorFold checkpoint](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2). The draft directory needs `config.json` and `model.safetensors`.

```sh
oxe serve --model "$NANO" --draft-model "$DRAFT"
oxe serve --model "$NANO" --draft-model "$DRAFT" --spec-type tree-dflash2
oxe-server --model "$NANO" --draft-model "$DRAFT" --spec-type none
```

An explicit directory selects a linear chain by default. In a model catalog, set `draft_model` to the directory and include `"--spec-type", "tree-dflash2"` in the server arguments for tree selection. Use `--spec-type none` to skip loading the draft and disable speculation. Without a directory the existing Nano policy applies.

## CPU proposal and verification

SAM copies and enabled episodic proposals retain priority. With a draft attached, strong SAM copies can use 23 proposals plus the anchor, subject to the existing memory, survival and request limits. DFlash2 starts at three proposals. Any decode expert miss or zero accepted proposals drops the next limit to two. Two consecutive full accepts without misses raise it by one, up to five. A shorter request or context tail still wins.

On a copy miss the draft consumes post-block readouts from target blocks 0, 10, 19, 29 and 39. Each block has one anchor and 15 masks. Before the first rotary embedding, masks at positions 4 through 15 share one projection because the anchor has left the four-tap window. All layers need all 16 keys and values for noncausal attention. In the final layer only the anchor and requested positions need queries, attention outputs and MLPs because both four-tap output convolutions look backward. Only the requested mask rows reach the target's shared output matrix and the top-32 candidate selector.

Tree mode keeps the best chain plus one alternative. It ranks runner-up edges by cumulative log probability and requires room for at least one child after a correction. The two paths together cost at most six proposed rows, counting the repeated prefix twice, plus one anchor per pass. A warm rejection matching that alternative triggers a rollback and a second causal pass. A cold pass or a winning primary chain skips replay. At depth five there is room only for the primary chain.

The target commits its own winners. For sampling, the server verifies deterministic proposals with the target CDF and rewinds at the first mismatch. This preserves the plain sampler's RNG sequence.

## Optional draft compression

The default uses block-32 Q8 draft weights and the full configured vocabulary. Try both experimental options together or separately.

```sh
OXE_NEMO_DFLASH_QUANT=q4_had OXE_NEMO_DFLASH_VOCAB=65536 \
  oxe serve --model "$NANO" --draft-model "$DRAFT" --spec-type tree-dflash2
```

Signed Hadamard Q4 uses 18 bytes per 32 weights instead of 34 for the five layers. The tap mixer and selector stay Q8. The draft uses the same four-row layout on ARM64 and x86-64. ARM64 dispatches to I8MM or SDOT where available. The x86-64 draft uses AVX2 when available and otherwise falls back to scalar arithmetic. The shortlist uses the first N Tekken IDs and the resident head's existing quantization, including Q5. Either option can change draft acceptance. Neither changes the target vocabulary, target weights or sampling rule. Measure acceptance, expert misses, peak memory and end-to-end speed on the intended hardware before choosing either option.

## Memory and persistence

The 1,280 MiB fixed allowance covers packed weights and workspace. Add 40 KiB per configured context position for five layers of FP32 KV, plus 60 KiB per prefill row for taps. At 8,192 positions and a 256-row prefill batch that totals 1,615 MiB. Admission also preserves Nano's expert minimum and memory reserve.

Live rewind and snapshots truncate draft KV with the target. Nano's disk prefix cache is skipped for attached drafts. Restoring a target-only disk state clears draft history and falls back to SAM/MTP until reset. No draft weights or masks enter persisted target state.

The miniature tests exercise inference, verification and rollback. Production acceptance rates, throughput and agreement with the training implementation still require a full checkpoint run.

## Synthetic timings

Run `RAYON_NUM_THREADS=8 cargo test -p nemoexp --lib dflash::bench -- --ignored --nocapture --test-threads=1` on an idle host. The two fixtures use five layers with empty KV history and a synthetic Q5 head. They report separate warm medians for forward and projection, excluding packing, selection, verification and storage. The 15-position Q8 case exercises full width in the current implementation. The full fixture needs about 2 GiB of free memory. QEMU is useful for ARM64 numerical tests only.
