# FLUX.2 Klein stage reuse on Yoga Slim 7x

Two consecutive requests to a single [main server](https://github.com/oxstack/oxe/commit/22d9b79cdce25fc3bfa121267ab152344378fa92) produced byte-identical PNGs. The second request saved 3.356 s (12.45%). This is a single pair on Snapdragon X Elite with 32 GiB.

Request | Wall s | Encoder ms | Transformer ms | VAE ms | Peak RSS MiB
---|---:|---:|---:|---:|---:
Cold | 26.960 | 3643.118 miss | 2536.144 miss | 229.426 miss | 7845.3
Repeat | 23.604 | 0.561 hit | 2480.273 miss | 0.003 hit | 8091.1

The Q8_0 4B checkpoint ran in fast mode with 512×512 output, four steps and seed 7. Wall time covers the HTTP request through JSON response. The stage columns cover preparation. Denoising and VAE decoding still ran twice. The DiT log reported 28 W8A8 HMX linears and 52 CPU linears on each request, with 28 DSP calls in each last step. The [accelerator session ends within its stage](../IMAGES.md#repeating-an-image-request), explaining the repeat transformer miss. Server CPU was 0.00% over two-second idle samples before and after. Peak cgroup swap was 0 B.

Both files had SHA-256 `8ebe8615f0b4dbd75f0510e77ca1efb460e203271d306f74baa86353c69e9955`.

[Request, stage receipts and DSP counters](V091-YOGA-IMAGE-CACHE.json)
