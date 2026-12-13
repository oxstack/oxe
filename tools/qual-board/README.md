# Snapdragon X qualification board

Compare the same prompts and token IDs on a dedicated Linux Yoga or other
Snapdragon X host. The board runs on Python 3.11+ with the standard library.
The Rust judge needs stable Rust 2021, a C linker, bubblewrap with user
namespaces, and util-linux `prlimit`.

**Generated Rust runs on the client.** Use a disposable, isolated judge host
without secrets. Bound processes, memory and writable storage externally.
The judge isolates compilation and execution in separate bubblewrap namespaces
with no network, read-only system tools, a temporary workspace and resource
limits. This provides partial containment. Never disable isolation to get a pass.
Keep results outside Git. They contain model answers and reversible token IDs.

## Run from the repository root

Use an existing OpenAI-compatible oxe-server, or start one with your supported
target and matching draft options. For example, for a resident model that fits
with a 65,536-token context, start the following in another terminal.

```sh
oxe-server --model "$MODEL" --ctx-size 65536 --port 8090
```

The default URL is `http://127.0.0.1:8090/v1`. Override with `--base-url`.
The client uses sibling oxe routes `/props`, `/apply-template` and `/completion`
for exact IDs, cache control and timings. A proxy exposing only chat completions
cannot supply these. For authentication, pass `--api-key-env NAME` naming an
environment variable for that trusted server.

```sh
umask 077
python3 -B tools/qual-board/board.py --quick --out /tmp/yoga-quick.jsonl
python3 -B tools/qual-board/board.py --full --out /tmp/yoga-full.jsonl
```

Use fresh filenames. An interrupted file without a summary is incomplete.
The default arms are a cold, non-speculative greedy strict reference plus
`:strict`, `:fast` and `:turbo`. To include experimental builds that implement
both additional modes, run

```sh
python3 -B tools/qual-board/board.py --quick --modes strict fast turbo guardian bridge --out /tmp/yoga-five.jsonl
```

The client sends `oxe_mode` and checks `timings.mode` on every request.
Revision `2ef6c15` falls back to strict for guardian and bridge, which the
client rejects during preflight. KV probes always require fast and turbo.
Record server revision, model and draft hashes, context, KV configuration,
firmware, power mode and cache state alongside results. Run without concurrent
clients. Fixed request order and cache reuse affect speed. Use randomized paired
runs for performance publication.

## Workloads and reproduction

| Set | Per category | Total tasks | Samples per prompt, temperature and arm |
| --- | ---: | ---: | ---: |
| `--quick` smoke | 10 | 40 | 16 |
| `--full` | 440 | 1,760 | 4,096 |

Default `generated-v1` regenerates all tasks locally. The coding problems use
eight algorithm families and the math problems use four families. Variations
of a template share structure. For the **original Round 2 board**, add
`--suite /path/to/suite.jsonl` to any command, including trace collection.
Use the external kit's manifest directly or reproduce it outside the repository.
Respect the upstream dataset terms. On a preparation machine with PyArrow
(tested with 26.0.1), put the following pinned files in one directory.

* From [CodeContests](https://huggingface.co/datasets/deepmind/code_contests/tree/802411c3010cb00d1b05bad57ca77365a3c699d6/data),
  save test and valid as `test.parquet` and `valid.parquet`, training shard
  00000 as `train.parquet` and the next four as `00001.parquet` through `00004.parquet`.
* From [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be),
  save `test.jsonl` as `math.jsonl`.

```sh
python3 tools/qual-board/regenerate.py /path/to/sources /tmp/round2.jsonl
python3 -B tools/qual-board/board.py --full --suite /tmp/round2.jsonl --out /tmp/yoga-round2.jsonl
```

Regeneration checks the original SHA-256 before writing. It selects 440
distinct contests with 10,011 private cases and 440 math problems, then
recreates the synthetic tool and retrieval tasks. The board records the
manifest hash. Compare results only within the same suite.

* **Competition coding** compiles a test calling the submitted `main` via
  `rustc` as an ordinary binary with overflow checks (`-Coverflow-checks=yes`). Each stdin case must match gold by
  whitespace-separated bytes. Ownership diagnostics, arithmetic overflow,
  runtime failure, timeout and wrong output have separate labels. Generated
  tests reach 300,000 elements. CPU limits are 25 seconds for compilation
  and 3 seconds per case, with 35 and 5 second wall limits. Timeouts flag
  possible complexity problems. Alternate valid witnesses can fail fixed gold.
* **Multi-step math** requires one final `FINAL:` line with the exact integer or
  Round 2 LaTeX answer. This checks the answer format and value only.
* **Retrieval** finds the newest signed record among 1,900 decoys and four
  conflicting records. Inspect `prompt_n` for actual token counts.
* **JSON calls** require one exact typed object. Extra fields, duplicate keys,
  non-finite constants, prose and boolean/integer substitutions fail.
  This tests generated text without invoking tools.

## Reading results

Greedy limits are 8,192 tokens for code and math and 128 otherwise. A limit
stop fails quality. Each score reports exact token/text/stop differences,
regressions and rescues relative to the reference, draft counts and total
tokens divided by total server decode seconds. Quick exits successfully on
strict parity and matching probes even when answers are wrong. It has no
quality gate. Full additionally requires all arms to clear the quality gate.
Inspect individual scores to distinguish a weak teacher from a regression.

`lower95` gives one-sided Wilson and exact Clopper-Pearson lower bounds.
`family95` uses Bonferroni α = 0.05/4 across four categories **per arm**.
The full gate uses the exact bound with a 99% accuracy target. At 440/440
the lower bound is 0.9900903. One miss fails. Simultaneous inference across
multiple models or arms requires further correction. Certification of a
population requires representative independent holdouts within each category.
The fixed and templated suites support a finite regression screen only.

Sample probes compare independent seed streams at temperatures 0.7 and 1.0 on
two prompts. They hash the first 1, 3 and 8 IDs into 16 bins and test maximum
absolute frequency differences using a two-sample Hoeffding threshold with
family α = 0.01. Full defaults to 65,536 sampled requests across four arms.
`--samples N` changes the resolution. Small samples and hash collisions can
hide bias. Check `strict_speculation_observed` and per-stream draft counts.
Zero drafts leave speculative behavior untested even when outputs match.

Eight transitions per relaxed mode replay the prompt plus all but the last
generated token under strict. The warm response must reuse a positive prefix
within the original prompt and match a cold non-speculative strict replay.
These live checks cannot establish internal rollback, disk isolation or the
exact sampled law. Retain server tests for those invariants.

## Parallel Guardian teacher traces

```sh
python3 -B tools/qual-board/board.py --quick --collect-guardian-traces --trace-tokens 32 --out /tmp/yoga-traces.jsonl
```

Use `--full` for 880 coding and math prompts or quick for 20. Increase
`--trace-tokens` for longer trajectories. Allow room for another 16 tokens.
The collector saves strict teacher IDs and timings, then visits **every**
teacher prefix. It shuffles widths 1, 4, 8, 12 and 16 with a fixed seed.
Each step records proposal IDs, lane agreement, accepted prefix, commits and
milliseconds. A first mismatch commits the teacher correction. A perfect
prefix earns one bonus token. Commits stop at the trace boundary.

* **Stock replay** takes proposals from `--draft-mode fast` by default.
  It re-primes KV to one token before the prefix end and times strict prefill
  of that last token plus all proposal lanes and one prediction. It checks
  the actual cached length. Replay cost adds draft decode time to that measured
  verify proxy. It excludes HTTP and priming. `free_draft_ceiling` recomputes
  the best path assuming zero draft cost with those same proposals and verify
  times. This is conditional on the measured replay workload. A stock server
  exposes aggregate speculation counters and no internal Guardian proposals,
  parallel head costs or rollback timings. Replay cannot establish native
  Guardian throughput.
* **Native measurement** requires an instrumented server. Add
  `--native-guardian` to require the proposed extension. For a one-token
  `:guardian` completion with `guardian_trace_widths`, the server must return
  the teacher token and a `timings.guardian_blocks` array with one object per
  requested width. Each object contains `width`, `proposal` (up to width minus
  one IDs) and positive `total_ms` for that independent block, including
  draft, full verification, rejected lanes and rollback. The client preserves
  extra telemetry. Missing measurements fail the run. The included contract
  test uses simulated telemetry.

The oracle minimizes elapsed time by backward dynamic programming. At each
position it minimizes measured block time plus the best remaining time at
the next committed prefix. The reported rate divides total teacher tokens by
summed optimal times. The 150 and 250 tok/s flags apply to that source only.
The result is exact for the measured choices with prefix-dependent costs.
It assumes hindsight and ignores changes in thermal or cache state caused by
different paths. Repeat under controlled conditions before drawing conclusions.

## Offline CI

```sh
cargo build --locked --release -p server --bin oxe-server
python3 -B tools/qual-board/selftest.py target/release/oxe-server --full
python3 -I tools/ci/scan_tree.py
cargo fmt --all --check
```

Omit `--full` for a shorter check. The test generates a temporary byte
tokenizer, starts `--engine stub` on loopback and terminates it gracefully.
It expects fixed replies to fail full quality while preserving parity.
Stub timings have no hardware performance meaning.
