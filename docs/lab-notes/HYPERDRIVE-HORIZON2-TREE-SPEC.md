# Horizon 2.0 and Qwen4 decode stalls

Base `393d43e`. These changes separate two Qwen4 scheduling fixes from an opt-in experiment in selecting speculative branches.

## Qwen4

The [X Elite trace](https://github.com/oxstack/oxe/blob/869bb68385bf6b527f289584a72c386fbd77d1d2/docs/lab-notes/HYPERDRIVE-QWEN4-6K-X-ELITE.md) recorded a 519.917 ms final verification and 1,575.293 ms in the first single-row output projection. The latter includes conversion and synchronization. The trace did not time the sync separately.

* With one output left, strict greedy generation consumes an already verified row first. Otherwise Qwen4 DFlash2 without an extent request runs just the anchor. The engine capability defaults to false so MTP drivers retain their existing state transitions. The two-token regression checks the output and that no speculative rows were appended.
* After repacking the 248,320 × 2,048 Q6_K output, the model starts one worker. It borrows the immutable arena, converts 64 rows at a time, and synchronizes and maps the unnamed file (417,177,600 bytes). A release store publishes the complete handle. Each eligible output partition performs an acquire load and uses packed projection while the handle is null. Full logits still use the packed weights. Thread creation failure or a null result leaves packed projection available. Model close joins before freeing buffers and closes the mapping once.
* The worker can contend for CPU, storage and memory bandwidth. Removing the synchronous dependency does not guarantee a particular TTFT or decode rate. The plane policy stays enabled by default. The previous warm-edit measurements were from different builds.

## Branch selection

Set `OXE_SPEC_TREE=on` to try the binary scheduler. The default `off` preserves existing tree and cost policies. Explicit `auto` follows Horizon activation on the request. The neural path requires a strict tree-capable driver. Native verification requires pure attention and DSpark uses Top64 Markov scores. Qwen4 uses its own graph verifier and requires argmax, no extent or triple request and no confidence override. Sampled and relaxed verification retain their existing policies.

DFlash2 and DSpark already produce topologically ordered candidates. Schedule the largest reachable joint proposal score first. A second child must score at least 80% of the first. With unmodified neural scores this cancels shared prefix probability and softmax normalization, giving a scaled logit gap at most ln(1.25). After hint merging the comparison uses the combined proposal scores. Clamp to the parent score and discard scores below 0.05. Both thresholds are experimental. The anchor counts against the smaller of 16 and the available row budget. The scheduler uses fixed arrays and does not run a second target pass to resolve a fork.

The native engine constructs `TreeSpec` from the selected parent indices. RoPE uses prefix length plus depth. Each row sees the prefix followed by its ancestors and itself in causal order. The shared walk follows only the exact winner of a live parent under strict decoding. A miss or leaf emits the target correction or bonus. Only rows on the consumed path enter committed KV. Qwen4 uses its existing graph tree masks, argmax walk and path commit.

## Synthetic checks

On Linux AArch64 (Apple M2), the plane harness exercised delayed publication, failed open and teardown, then compared the production mappings for both vocabulary sizes across widths 1–16 and top-1/2/32. Its randomized suite reported 10,048 cases and zero false prunes or ID/bit mismatches.

The six-layer synthetic MiniCPM5 test uses a nonempty prefix, f16 and KV8. At each fork depth 1–7 the target chooses the first child, the second child or neither. It checks masks and positions, target winners, accepted logit bits, serialized live state and a subsequent decode against linear verification. Driver tests also cover synthetic Nanbeige DFlash2 and DSpark. Selector tests cover a single anchor, tied scores, an invalid score, displacing a weak tail and budgets up to 32.

Run `cargo test --locked -p model ambiguous_branch_replay -- --nocapture` for the deterministic proposal benchmark. Each depth occurs twice, once with each child preferred. All other predictions on the correct path match. Each of 14 rounds has seven possible draft positions and one correction or bonus. Acceptance here means accepted positions divided by 98 possible positions.

| Proposal | Total verified rows | Accepted positions | Acceptance | Output tokens per verify |
| --- | ---: | ---: | ---: | ---: |
| Linear | 112 | 70 | 71.43% | 6.00 |
| Binary | 168 | 98 | 100% | 8.00 |

The binary replay uses 50% more rows. It deliberately supplies the correct continuation behind both alternatives and measures coverage only. For a device comparison, replay the pinned cold and warm prompts on X Elite, check output IDs against greedy, and record wall time, prefill and decode rates, TTFT, peak RSS, idle CPU and request overhead. No Snapdragon speedup is claimed here.
