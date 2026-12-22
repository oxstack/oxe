# ARM64 projection dispatch on Snapdragon X Plus

Single-thread Linux measurements on an eight-core Oryon CPU. Run
`cargo run --release -p fitq --example dispatch` from the repository root.
Each timed call projects a warm synthetic matrix including row scales and
the output transform. K is 2048 and N is 512 except for Fq6 with N of 4096.
The inputs are prepared before timing. Effective GB/s counts packed weight
bytes once per projection. These figures measure projection throughput only.

The baseline uses a2a77dc1 with the expanded benchmark cases. Each result
is a median of 21 runs with alternating backends and exact output checks.
The fused columns report the median of three such sweeps. The benchmark
uses a shared machine without frequency or core pinning. Small differences
may vary. T1p5 has no baseline implementation.

The last column divides the new Auto-selected backend throughput by the
old Auto-selected backend throughput. Previously only Fq2p5 at T ≥ 8
selected I8MM. We selected conservative crossovers where I8MM won in all
three sweeps through T=16, testing every integer T. Fq6 retains SDOT
because the larger batches show no sustained I8MM win.

| Codec | T | Old SDOT | Old I8MM | Fused SDOT | Fused I8MM | Auto | Speedup |
|---|---:|---:|---:|---:|---:|---|---:|
| Fq2p5 | 1 | 3.4817 | 2.9413 | 5.0534 | 4.3152 | SDOT | 1.451× |
| Fq2p5 | 2 | 2.9127 | 2.7177 | 4.3419 | 4.0616 | SDOT | 1.491× |
| Fq2p5 | 4 | 2.3241 | 2.2286 | 3.7205 | 3.7786 | SDOT | 1.601× |
| Fq2p5 | 8 | 1.6483 | 1.5988 | 2.7201 | 2.9127 | I8MM | 1.822× |
| Fq2p5 | 12 | 1.2264 | 1.2290 | 2.0847 | 2.3449 | I8MM | 1.908× |
| Fq2p5 | 16 | 1.0044 | 1.0175 | 1.7447 | 1.9053 | I8MM | 1.873× |
| Fq3p5 | 1 | 4.6826 | 4.0873 | 7.0408 | 6.0620 | SDOT | 1.504× |
| Fq3p5 | 2 | 4.0109 | 3.7706 | 6.2072 | 5.7010 | SDOT | 1.548× |
| Fq3p5 | 4 | 3.2264 | 3.1135 | 5.2026 | 5.2997 | SDOT | 1.613× |
| Fq3p5 | 8 | 2.2689 | 2.2142 | 3.7933 | 4.1410 | I8MM | 1.825× |
| Fq3p5 | 12 | 1.6958 | 1.7153 | 2.8813 | 3.3465 | I8MM | 1.973× |
| Fq3p5 | 16 | 1.3877 | 1.4220 | 2.4059 | 2.7491 | I8MM | 1.981× |
| Fq6 | 1 | 6.2803 | 5.5363 | 9.0443 | 7.8941 | SDOT | 1.440× |
| Fq6 | 2 | 5.5188 | 5.2308 | 8.1476 | 7.5801 | SDOT | 1.476× |
| Fq6 | 4 | 4.5984 | 4.4126 | 6.6540 | 6.7217 | SDOT | 1.447× |
| Fq6 | 8 | 2.8519 | 2.8002 | 3.8770 | 3.2403 | SDOT | 1.359× |
| Fq6 | 12 | 2.0901 | 2.0819 | 2.8602 | 2.8939 | SDOT | 1.368× |
| Fq6 | 16 | 1.5807 | 1.5727 | 2.1931 | 2.0261 | SDOT | 1.387× |
| Fq4 | 1 | 4.6711 | 4.0639 | 6.6975 | 5.8696 | SDOT | 1.434× |
| Fq4 | 2 | 3.8987 | 3.7688 | 5.6584 | 5.7098 | SDOT | 1.451× |
| Fq4 | 4 | 3.3376 | 3.1418 | 5.1307 | 5.3402 | I8MM | 1.600× |
| Fq4 | 8 | 2.3697 | 2.2530 | 3.7673 | 4.1323 | I8MM | 1.744× |
| Fq4 | 12 | 1.7398 | 1.7102 | 2.7089 | 3.3037 | I8MM | 1.899× |
| Fq4 | 16 | 1.4995 | 1.4465 | 2.4966 | 2.7807 | I8MM | 1.854× |
| Plain8 | 1 | 13.8750 | 13.5391 | 18.7981 | 19.8937 | SDOT | 1.355× |
| Plain8 | 2 | 12.4814 | 12.0699 | 18.8861 | 18.7977 | SDOT | 1.513× |
| Plain8 | 4 | 9.6838 | 9.1429 | 15.8028 | 16.6111 | I8MM | 1.715× |
| Plain8 | 8 | 6.0714 | 5.8288 | 10.3086 | 11.6307 | I8MM | 1.916× |
| Plain8 | 12 | 4.1519 | 4.0378 | 7.0271 | 8.6741 | I8MM | 2.089× |
| Plain8 | 16 | 3.4368 | 3.2752 | 5.8305 | 6.8409 | I8MM | 1.990× |
| Fq2 | 1 | 2.8436 | 2.4291 | 4.2618 | 3.5346 | SDOT | 1.499× |
| Fq2 | 2 | 2.2982 | 2.1864 | 3.4450 | 3.3734 | SDOT | 1.499× |
| Fq2 | 4 | 1.8964 | 1.7580 | 2.9677 | 3.1855 | I8MM | 1.680× |
| Fq2 | 8 | 1.3006 | 1.2243 | 2.1175 | 2.3798 | I8MM | 1.830× |
| Fq2 | 12 | 0.9295 | 0.9178 | 1.5065 | 1.8641 | I8MM | 2.005× |
| Fq2 | 16 | 0.7969 | 0.7596 | 1.3415 | 1.5128 | I8MM | 1.898× |
| Fq3 | 1 | 4.1780 | 3.5445 | 6.1082 | 5.1996 | SDOT | 1.462× |
| Fq3 | 2 | 3.4348 | 3.2389 | 5.0332 | 5.0433 | SDOT | 1.465× |
| Fq3 | 4 | 2.8447 | 2.6233 | 4.4620 | 4.7423 | I8MM | 1.667× |
| Fq3 | 8 | 1.9458 | 1.8378 | 3.1444 | 3.5050 | I8MM | 1.801× |
| Fq3 | 12 | 1.3858 | 1.3732 | 2.2390 | 2.7236 | I8MM | 1.965× |
| Fq3 | 16 | 1.1800 | 1.1408 | 1.9681 | 2.2429 | I8MM | 1.901× |
| T1p5 | 1 | — | — | 2.7414 | 2.3697 | SDOT | — |
| T1p5 | 2 | — | — | 2.2140 | 2.1998 | SDOT | — |
| T1p5 | 4 | — | — | 1.8865 | 2.0628 | I8MM | — |
| T1p5 | 8 | — | — | 1.3618 | 1.5618 | I8MM | — |
| T1p5 | 12 | — | — | 1.0399 | 1.2617 | I8MM | — |
| T1p5 | 16 | — | — | 0.8789 | 1.0373 | I8MM | — |
