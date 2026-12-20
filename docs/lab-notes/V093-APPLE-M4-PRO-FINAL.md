# v0.9.3 preview · Apple M4 Pro

On J2GDHHGP9T (48 GiB, macOS 27.3, Metal), three interleaved passes compared Qwen4-35B-A3B UD-Q4_K_S on [ca898e22](https://github.com/oxstack/oxe/commit/ca898e22f4547e9e91ea87db0c475762f2eef013) and the v0.9.1 reference [8f76eb43](https://github.com/oxstack/oxe/commit/8f76eb438b2f25e3846583c85bf917a7427e8146) on the same day. Rates are tokens per second.

| Workload | v0.9.3 preview | v0.9.1 same day | Reported change |
|---|---:|---:|---:|
| 4K prefill | 618.90 | 623.69 | −0.77% |
| 16K prefill | 641.05 | 649.90 | −1.36% |
| Prose | 67.49 | 67.72 | −0.34% |
| Code | 71.33 | 72.19 | −1.18% |
| Cold edit | 116.88 | 117.40 | −0.44% |
| Warm edit | 149.61 | 149.63 | −0.01% |
| Sampled | 75.27 | 75.79 | −0.70% |
| Peak RSS | **16.51 GiB** | 17.37 GiB | −0.85 GiB (−4.92%) |

All seven rates were lower. The run summary reports a same-day saving of 0.85 GiB (0.86 GiB using the displayed peaks). The [historical v0.9.1 report](V091-APPLE-M4-PRO-FINAL.md) lists 19.56 GiB, **3.05 GiB** above 16.51 GiB. The supplied historical delta of −2.83 GiB cannot be reconciled with these peaks.

Spotlight (`mds_stores`) and Defender (`wdavdaemon_enterprise`) ran during the session. They may help explain why the same-day v0.9.1 4K rate was 623.69 versus 651.56 historically. The run did not isolate their impact.

## Strict replay

The historical v0.9.1 output token ID check passed **42/42**. The two builds matched on 21/21 comparisons and strict speculation matched plain decoding on 21/21. All 256/256 experts were resident and each warm edit reused 985 tokens on every pass. These checks cover replay on the measured backend. They do not measure cross-backend numerical accuracy or establish performance parity with v0.9.2.
