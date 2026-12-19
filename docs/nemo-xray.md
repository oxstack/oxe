# Nano expert survey and draft vocabulary audit

Run the tokenizer audit before deciding whether to restrict local MTP proposals.

```sh
cargo run --locked -p nemoexp --bin nemo_xray -- --vocab-only tokenizer.json
cargo run --locked -p nemoexp --bin nemo_xray -- --vocab-only model.gguf
cargo run --locked --release -p nemoexp --bin nemo_xray -- model.gguf
```

The full survey needs a supported Nano checkpoint and tokenizer, either GGUF or a checkpoint directory. Leave the disk pack cache unset. The survey resets context between prompts, skips the output projection, counts ten routes per input token in every trunk MoE layer and writes a new `xray_profile.json`. Use `--output FILE` to select another unused path. It never repacks weights.

## Pack a survey

Run both commands against the same unchanged checkpoint. Choose unused output paths and leave `OXE_NEMO_PACK_CACHE` unset.

```sh
cargo run --release --locked -p nemoexp --bin nemo_xray -- model.gguf --output xray_profile.json
cargo run --release --locked -p nemoexp --bin nemo_stq_pack -- --format stq2 --xray-profile xray_profile.json model.gguf mixed.oxstq
```

The profile replaces the positional rate. Version 1 must match the checkpoint fingerprint and list each routed block and expert exactly once, including MTP block 40. The packer checks both the bucket and its numeric `bpw` before encoding. High uses 3.0, SafeUnknown uses 2.5 and ForeignSpecialist uses 2.0. All experts remain present. Use `--format stq1` for the same allocation with dense down projections. The survey guides lossy compression. Test quality on your own workload before switching packs.

## Reading the profile

Version 1 records the checkpoint fingerprint, dense mode, atlas digest, token counts, thresholds and layer records. Each expert has a zero-based ID, routing hits, number of prompts with positive mass, and a `category_mass` array ordered by the top-level `categories`. Mass sums the router's actual combine weights across all probe tokens. Longer categories therefore carry more weight. The first five categories are protected. The remaining three contribute to foreign purity, which is zero for unseen experts.

| Bucket | Suggested bpw | Rule |
| --- | ---: | --- |
| High | 3.0 | Protected mass above the limit, or a well-observed mixed expert outside the specialist criteria |
| SafeUnknown | 2.5 | Unseen or insufficient evidence, including the proposal-only MTP layer 40 |
| ForeignSpecialist | 2.0 | Positive foreign mass, purity ≥ 0.92 and protected mass ≤ 0.001, with all protected categories probed |

The specialist rule also requires at least two positive prompts, three routed rows and total mass of at least one. Override the thresholds with `--purity` and `--max-keep-mass`. Estimated MiB savings compare both expert matrices against uniform 3 bpw, excluding metadata, scratch, resident cache and other tensors. A probe atlas cannot prove an expert has no other uses. Any bitrate change needs separate quality testing.

Use `--atlas path.json` to replace the built-in prompts. The file is a JSON object mapping category names to arrays of strings, for example

```json
{
  "en_everyday": ["How do I store leftovers?"],
  "en_world": ["Explain the water cycle."],
  "no_general": ["Hvordan lager jeg grøt?", "Kva gjer vi i morgon?"],
  "nordic_eu": ["Hur lagar jag soppa?"],
  "coding": ["Explain Rust borrowing."],
  "cjk": ["为什么天空是蓝色的？"],
  "arabic": ["كيف تصنع الخبز؟"],
  "other_nonlatin": ["Как работает компас?"]
}
```

## Proposal scoring

`OXE_NEMO_LATIN_VOCAB_ONLY=1` affects ordinary local CPU MTP proposals. Set `OXE_NEMO_DRAFT_VOCAB=0` to use the full vocabulary as the starting point. The default prefix is 32,768 IDs. The target always sees every token, even when a masked draft token is its top choice. This preserves the verification contract and allows the model to answer in any script.

The audit groups decoded pieces into mutually exclusive classes. ASCII includes ASCII punctuation. Symbols includes protected Greek, emoji and non-ASCII punctuation. Mixed pieces containing a protected character and non-Latin letters remain eligible. Byte fragments are preserved. Quantized heads skip complete four-row tiles only. A scattered vocabulary can yield much smaller savings than the percentage of pure non-Latin tokens suggests. The mask saves scoring work and leaves weight storage unchanged.
