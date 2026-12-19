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

## Compact CPU output heads

`OXE_NEMO_LATIN_VOCAB_ONLY=1` and `OXE_QWEN4_LATIN_VOCAB_ONLY=1` restrict **target generation as well as proposals**. Both default to off. Even with strict arithmetic, enabling either flag changes the distribution and can change the winning token. Leave them off for unrestricted generation. Prompt IDs and input embeddings remain intact.

Both engines classify decoded pieces. They keep Latin, Greek, digits, punctuation, symbols, emoji, mixed pieces, byte fragments and special tokens. Pure letters in other scripts, including their combining marks, receive negative infinity. Kept rows retain their original order and scores. The loader compacts rows before kernel interleaving and pads the last group with zeros. Padding never participates in sampling.

Nemo uses four-row groups. Local MTP applies the same selection within the first 32,768 original IDs by default. Set `OXE_NEMO_DRAFT_VOCAB=0` to start from all IDs. The optional 2-bit screen scores compact rows and returns original IDs. The adaptive shortlist is bypassed. Fleet heads and the separate VTCM drafter are unchanged.

Qwen4-35B uses eight-row groups for K-quants and four for other formats on Linux. The static MTP table keeps eligible entries and fills a final partial group with additional distinct eligible IDs. The optional 2-bit screen operates on that smaller table. Dynamic MTP tails require original row offsets and are disabled. The graph scatters scores before argmax or legal-token selection. Compact heads cannot supply a dense external draft table. Metal keeps its original layout.
