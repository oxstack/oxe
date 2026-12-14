# Magic 3 · Context-aware Horizon drafting

Base [371b6a4](https://github.com/oxstack/oxe/commit/371b6a4a8e1e183e568905847b7f3dfea3d9c629). Local Linux x86-64 replay, 2026-12-14. The paired ARM machine did not permit shell commands. No physical Snapdragon measurements or matching production target and draft weights were available. These results do not predict end-to-end throughput.

## What changes

With `OXE_SPEC_TREE=on` (or `auto` when Horizon is active), greedy DSpark and DFlash2 can use two workspace continuations. Qwen4 uses the same lookup under its existing hybrid tree gate. The existing literal suffix automaton gets first choice. Spare slots can now use two indexes over the same scoped prompt, session and committed generation tokens.

* Identifier pieces use trimmed ASCII spellings. A change in leading indentation or token ID can still match. A four-piece syntax key preserves punctuation and abstracts word pieces. At least two syntax pieces and three matching fingerprints are required for a structural hit. Matching can extend to 16 pieces, stopping at the previous line break.
* Two recent end positions per bucket compete by suffix length, exact fingerprint count and a one-point bonus within 256 tokens. Fingerprint collisions can waste a proposal. They cannot supply a target decision. Raw continuations stop at turn boundaries, rejected edges or the depth limit.
* The index catches up lazily on lookup, waiting for the successor to be committed. Compaction invalidates positions. Each queried scope adds at most 64 KiB of bucket storage, or 512 KiB across eight default scopes. The vocabulary adds four bytes per entry up to 2 MiB per engine. Larger vocabularies use literal lookup only. The first lookup can scan the retained ring under its lock.
* A lexical score below four is skipped at neural root confidence ≥0.85. Structural scores cap at seven, below the long verbatim copy prior. Fusion records provenance as it interns each edge. Neural and workspace agreement shares a row. All proposals use the existing selection and verification pass, capped at 16 rows including the anchor.
* Route pricing can truncate a topological tail. Greedy witnesses can skip unreachable heads. The walk uses the surviving lanes and commits only the reached ancestors. Sampled requests keep their original proposals and Leviathan acceptance and residual draws. Changing the proposal law can change a seeded transcript even when the marginal is exact, so the new lookup stays on the greedy path. Prefill, KV storage, taint rules and relaxed acceptance are unchanged.

## Causal replay

Run `cargo test --locked -p server --lib magic3_replay -- --nocapture`. The [fixture](../../crates/server/src/workspace_sam/context/replay.rs) splits words, underscores, punctuation and leading spaces. It uses the latest observed bigram successor as a seven-token primary branch, the live SAM, scoped history and the production adaptive selector with its fixed MiniCPM5 cost prior. A fixed answer supplies target decisions only after selection. Each step advances by accepted drafts plus one correction or bonus, capped at the end of the answer. Only the warm edit seeds a previous turn.

The baseline uses literal workspace lookup at match length four. I also ran that arm against an exported 371b6a4 tree with the same test harness and SHA-256 dev dependency. The branch runs both arms in one process. Alpha is accepted draft tokens divided by verify steps. Context share counts accepted trie edges absent from the primary path, divided by all accepted edges. A shared prefix is credited once to the primary. This measures incremental proposal coverage under a proxy drafter. It excludes neural inference, full driver bypass decisions, actual route drops and timing.

| Workload | Base α | Magic 3 α | Base context share | Magic 3 context share |
|---|---:|---:|---:|---:|
| fresh LRU | 85/193 = 0.440 | 93/185 = 0.503 | 36/85 = 42.35% | 46/93 = 49.46% |
| cold edit | 20/22 = 0.909 | 22/20 = 1.100 | 18/20 = 90.00% | 20/22 = 90.91% |
| warm edit | 36/14 = 2.571 | 38/12 = 3.167 | 35/36 = 97.22% | 36/38 = 94.74% |
| refactor | 56/38 = 1.474 | 58/36 = 1.611 | 34/56 = 60.71% | 37/58 = 63.79% |
| tool | 9/38 = 0.237 | 12/35 = 0.343 | 4/9 = 44.44% | 6/12 = 50.00% |
| prose | 1/30 = 0.033 | 2/29 = 0.069 | 0/1 = 0.00% | 0/2 = 0.00% |
| Pooled | 207/335 = 0.618 | 225/317 = 0.710 | 127/207 = 61.35% | 145/225 = 64.44% |

## Tokenizer sensitivity

The second pass uses only the Qwen3-0.6B GGUF tokenizer (file SHA-256 `1c15a88244c9e852516e5ba0e394fc97f2182f1f2757413fb99fe6a9214c033b`). Run `OXE_TEST_MODEL=/path/to/model.gguf cargo test --locked -p server --lib magic3_bpe_replay -- --ignored --nocapture`. The predictor and all six input and answer strings stay fixed.

| Workload | Base α | Magic 3 α | Base context share | Magic 3 context share |
|---|---:|---:|---:|---:|
| fresh LRU | 25/146 = 0.171 | 28/143 = 0.196 | 4/25 = 16.00% | 5/28 = 17.86% |
| cold edit | 12/16 = 0.750 | 13/15 = 0.867 | 0/12 = 0.00% | 6/13 = 46.15% |
| warm edit | 20/13 = 1.538 | 21/12 = 1.750 | 20/20 = 100.00% | 21/21 = 100.00% |
| refactor | 31/30 = 1.033 | 34/27 = 1.259 | 15/31 = 48.39% | 26/34 = 76.47% |
| tool | 5/23 = 0.217 | 5/23 = 0.217 | 0/5 = 0.00% | 0/5 = 0.00% |
| prose | 1/30 = 0.033 | 2/29 = 0.069 | 0/1 = 0.00% | 0/2 = 0.00% |
| Pooled | 94/258 = 0.364 | 103/249 = 0.414 | 39/94 = 41.49% | 58/103 = 56.31% |

Both tokenizers reconstructed all six answer strings byte for byte in both arms. On Qwen3 BPE, verify steps fell by 9/258 (3.49%). The JSON call was unchanged. The prose example gained one primary-path token after the selector changed, with zero exclusive context hits. The lexical split saved 18/335 steps (5.37%). The per-step counts depend on segmentation and proposal overlap.

## Independent correctness checks

Replay hashes only check fixture reconstruction. The model tests below compare computed target decisions and state. The Linux AArch64 fixtures use QEMU user mode, the repository's miniature GGUFs and CPU kernels. No HMX, GPU or production-scale validation was performed.

| Scope | Comparison | Result |
|---|---|---|
| Greedy signature, miniature MiniCPM5 and DSpark | Renamed argument, correct first hint, wrong second hint, serial argmax | Same tokens and serialized target state. Little-endian u32 output SHA-256 `fbb01d3ef85ef9a82d430ac40311da3fb5c7841e8104744c67ed7ba060ecbd2b` |
| Greedy history chain | First wrong edge at depths 1–15, F16 and KV8, route pricing and witnesses enabled | 30/30 paths, reached logit rows at 0 ULP, committed state and next-step state byte identical |
| Priced and witnessed tree | Dense and MoE, full logits and relaxed guards, unreachable branches, truncated live prefix | Active walk matched the full reference prefix, state and next logits matched |
| Seeded sampled HTTP fixture | T=0.85, seed 17, 9 tokens, top-k 9, top-p 0.82, min-p 0.1, penalties and bias | Same token IDs, traced logits, probability bits and target state as serial, partial rewind passed |
| Qwen4 GDN scalar replay | 128×128 state, seed 9119, four rollback sequences of lengths 16, 25, 16, 25 | All 86 prefix comparisons passed byte for byte against the scalar recurrence |
| Seeded point proposals | Force rejection at each depth 1–15 with two equally weighted residual alternatives | Check the residual token, draw count and committed lane count at every depth |
| Tree boundary cases | Equal maxima with EOS, anchor-only fallback, shared neural edges, turn boundaries, eviction and rejected edges | See `workspace_sam::context::tests` |

Reproduce the engine checks on AArch64 with the following commands.

```sh
export OXE_SPEC_TREE=on OXE_ROUTE_FOREST=on OXE_REJECT_WITNESS=on
cargo test --locked -p server --lib tests_sampled_tree -- --nocapture
cargo test --locked -p model --lib -- horizon_binary_0ulp_walk_and_committed_kv witness_and_priced_tree_state
```

On Linux x86-64, `cargo test --locked -p qwen4exp --lib gdn_scalar_delta_replay_is_bit_exact` builds the standalone GDN replay self-test. The scalar result covers rollback arithmetic. A live Qwen4 graph replay with suspended branches and paired production DSpark/DFlash2 runs on Snapdragon remain unverified.
