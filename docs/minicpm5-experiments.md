# MiniCPM5 coding and routing experiments

All three runtime experiments start disabled. Compare each independently against the same weights, prompt, cache state and mode. Record accepted draft tokens per pass, time to first token, sustained decode and peak memory. Validate greedy output and rewind against plain decoding on the same backend before enabling either copy experiment by default.

* `OXE_REPOSAM=on` adds a separate 262,144-token sliding suffix index to each active WorkspaceSam scope. Chat tool results, named read_file messages and fenced code feed it. Scope eviction and cache clearing discard both indexes. Repeated requests can incur tokenization and indexing work. No files are read from the server filesystem.
* `OXE_PLD_PLUS=on` records three earlier positions from head zero of the final layer at the root of a CPU attention pass. The probability conversion loop collects them without rereading KV. Fused paths without a probability row supply no new hints. After a copy miss, greedy DSpark can match five of six tokens near a peak. The first continuation token must match its neural winner. Exact target verification stops at the first mismatch. Sampling uses the existing sampling path.
* `OXE_MOE_SPEC_ADAPTIVE=on` starts at 34 experts on MiniCPM5 `:fast` verify passes with 2–16 lanes. Use an integer from 32 through 48 to change the initial budget. Blocks 1–3 and 25–27 retain all experts. The middle blocks reserve all 16 lane-zero experts and the first 12 lane-one experts (`OXE_MOE_SPEC_CORE` accepts 12–16). Remaining experts compete on survival-weighted mass per byte. Standard GGUF stores one quantization per tensor, so costs within a layer are equal. Every lane retains at least one expert, raising the minimum budget if necessary. An acceptance EMA below 2.0 after four or more observations per stage raises the budget to 42, then 48, then returns to ordinary fast routing. This guard reacts to regressions and cannot guarantee a minimum acceptance rate. Compare alternating runs on Snapdragon X Elite or Snapdragon X Plus before deployment.

## Offline byte diet

```sh
cargo run --release --locked -p model --bin cpm5-diet-pack -- \
  --head-q4k --router-q8 input.gguf diet.gguf
```

Use a new destination. The packer always converts Q6_K routed down projections to Q4_K. Omit either flag to keep the corresponding head or router weights. All unchanged tensor payloads are copied byte for byte. The result uses ordinary GGUF types and can be supplied as the server model. Quantization changes the target model in every mode. Keep the original for quality comparisons and use separate cache files. Reduced file size alone does not establish a decode speedup.

## Reboot persistence on Linux

On a plugged-in desktop, inspect `bash tools/snapdragon-perf-tune.sh --print-persistent` and save the printed lines in `/etc/tmpfiles.d/oxe-snapdragon-perf.conf` after checking that both paths exist. Check `--status` after reboot. Remove that file to stop applying the settings at boot. The performance governor and boost increase power draw and may reduce laptop battery life.
