# Ideogram 4.6 Dev edits, prompt preflight and MCP

Snapdragon X Elite, 32 GiB · Linux aarch64 · 2026-12-29

The release build (`flash-npu,npu-device`) replayed the 0.11.2 inputs (`84e653e1`) on isolated loopback with W8A8 HMX conditioning and denoising and a CPU VAE.

## Poster replay

The retained 512×512 poster came from `:turbo`, six steps, seed 17. Every edit used the same source and seed 31.

> A minimalist screen printed poster. The only text is "MOON" in huge bold white uppercase sans serif type centered across the middle. Small orange crescent above the word, flat dark navy background, wide margins. No other lettering.

> Change only the word "MOON" to "NOON" in the same bold white uppercase lettering. Keep the orange crescent, background, white margins and layout exactly unchanged.

Jumps average absolute 8-bit RGB differences per pair. The grid test compares left and upper neighbors across 16-pixel boundaries in x=[108,404), y=[16,496), excluding rows 190–322. The transparent rectangle x=[115,397), y=[227,309) defines 23,124 inside pixels, 239,020 outside and 728 crossing pairs. Source boundary mean was 0.522. MAE is per channel against the original. Wall times include loading and cache effects.

| Test | Before | After | Wall s before → after |
|---|---|---|---|
| Default `:turbo`, snapback on, 12 steps | 2,443/12,809 grid jumps >15 (19.0725%), outside MAE 13.40038 | 0/12,809 (0%), MAE 0.09104 | 144.671 → 215.176 |
| MCP `edit_image`, turbo, 6 steps | 1,363/12,809 (10.6410%), MAE 5.12837 | 0/12,809 (0%), MAE 0.06970 | 76.849 → 137.191 |
| Multipart RGBA, fast 12, snapback off | Boundary mean 68.712, p95 228.667 | 1.751, p95 3.000 | 125.950 → 233.899 |
| MCP `inpaint`, fast 12, snapback on | Boundary mean 68.712, p95 228.667 | 0.547, p95 1.333 | 54.109 → 186.019 |
| Masked partial | Step 1, mean 103.736, unreadable | Step 9, mean 2.060, NOON | — |

Both masked finals and the preview preserved all 239,020 outside pixels. Visual review and OCR confirmed full-size NOON. The duplicate crescent and white stripe disappeared. Interior MAE against fresh independent unmasked fast renders was 0.347 with snapback off and 0.136 with it on. Separate accelerated renders vary slightly. At alpha 128, interior MAE against the source fell from 44.854 to 22.192 and the outside remained exact.

Unmasked snapback still changed 34,985 outside pixels, down from 57,943. Full-canvas edits took longer. Cache state varied and some runs overlapped compilation.

Luma preserved all 23,124 black pixels over MOON in the grayscale mask. Inverting it produced NOON with 0.549 boundary mean and exact outside pixels. Its interior differed from the RGBA snapback run by 0.123 levels on average (max 2). HTTP and MCP rejected opaque alpha masks with transparent-hole and luma guidance.

## Prompt and tool checks

| Probe | Observed result |
|---|---|
| MiniCPM5-15B-A2.5B Q4_K_M, CPU, 4096 context, no draft | Prompt seed 0 changed from fallback to verified `repaired` JSON matching the retained chat replay minus one bracket. Image seeds 17 and 99 gave identical captions. The seed-17 render used that exact caption and read MOON (105.006 s). |
| Edit and layout | MCP returned `text_replace` with both words. Contradictory lettering, `object_add` replacement and changed boxes returned 400. MiniCPM5 omitted an added box even on retry. Best effort retained the brief with `fallback_invalid`. Strict expansion identified the missing box with 400. |
| 2,400 repetitions of `word ` | Preview 200 → 400 and generation 503 → 400, both 2,409/2,048 framed tokens. Edits returned 400 with 2,406/2,048. |
| Discovery | Both catalogs reported readiness, mask conventions, formats, steps, four outputs, streaming and caption objects. Without a provider, best effort returned `fallback_unavailable` and strict expansion returned 400. |
| MCP caption-only batch | Previously rejected. The supplied object with `quality=high` produced distinct MOON posters at seeds 17 and 18 in 193.138 s. White text spanned x=[45,467), y=[216,332) and x=[46,466), y=[213,333) against the requested box x≈46–466, y≈210–333. |
| MCP events and files | 29 progress messages and four previews at steps 8 and 10. The batch wrote `sub/test.png` and `sub/test_2.png`, then refused a collision. Inpaint delivered 15 updates without previews. Explicit overwrite wrote a valid JPEG. Masks require PNG. |
| Steps | Low/medium/high selected 6/8/12, standard/hd 8/12, turbo auto 6. Explicit 9 overrode high. Strict stayed at 12 and rejected 6. |
| Errors and setup | Invalid quality, missing mask, batch overflow, traversal, absolute paths, drive names and symlink escapes were rejected. Disposable Codex `--mcp-only` install and live check preserved chat settings. Uninstall restored the file byte for byte. |

Scoring excludes a stream interrupted during shutdown and cold admission failures. The first HTTP mask final measured 1.783. Its noisy step-6 preview prompted the step-9 replay above. The final supervisor peaked at 19.2 GiB including charged cache with zero swap and OOM events. FastRPC teardown and listener closure were confirmed.
