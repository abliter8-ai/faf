# CR-009 — `faf_image_bridge_opt10b`: Contiguous `[H, KV, 128]` HKVD FlashAttention, VAE `4w1r<9>` + Fused `add+RMSNorm`, Pool-Backed `mid_attn` & Stored `zlib` PNG

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-008`](CR-008-faf-image-bridge-opt9.md)
> **Evidence:** [`paired_bench_opt10b.json`](../benchmarks/qwen-image-2.1/paired_bench_opt10b.json) · [`opt10b_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt10b_prefix_eq.json) · [`visual_suite_opt10b_vs_opt9.json`](../benchmarks/qwen-image-2.1/visual_suite_opt10b_vs_opt9.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

`faf_image_bridge_opt10b` cuts active `1024×1024` 8-step generation by **`−0.253 s` (`15.550 s` → `15.297 s` cache hit; `−4.132 s` vs `opt6d:hit` `19.429 s`)** and brings full process total to **`18.890 s`**, with **`0` spills / `priv=0` across all 1,130 kernels**, and **100.000% byte-identical `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` vs `opt9` across all 7 visual regression cases** (plus 100% lossless decoded RGBA from `zlib` stored PNGs on all 7).

1. **Contiguous `[H, KV, 128]` Q/K/V and `[H, P, 128]` `cache_k`/`cache_v` layout (`kernels/qwen_image21.{hpp,hip}`, `runtime/qwen_image21.cpp`):**
   - `qi_linear_q8_norm_rope_3axis(..., hkvd=true)` writes contiguous heads for `to_q`/`to_k`.
   - New `qi_linear_q8_store_hkvd` (`k_qi_wmma_4x4_store_hkvd`) writes contiguous heads for `to_v` and mirrors `cache_v_` directly, removing the step-0 `save cv` D2D copy (`attn_proj_ms: 3,354.3 → 3,303.0 ms`).
   - Dedicated minimal-VGPR **`k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2<false>`** (exact `exp2f`, constant `stride=128`, `else if (qi < R_pad)` zeroing) drops isolated `P=64, I=4096` FlashAttention from **`13.273 ms` → `12.011 ms`** (`×256`: `3.398 s → 3.075 s`; `P=63`: `12.047 ms`). Overall profiled `attn_ms: 3,714.9 → 3,449.0 ms` (`−265.9 ms`).
2. **VAE `conv3×3` 1-row/wave `k_vae_conv3x3_direct_pk_v2_4w1r_bf16x2_f32<9>` (`Cout==144 && H>=256`):** Uses `72` accumulator VGPRs with `0` spills for Stage 4 (`s4`).
3. **Fused VAE `k_vae_add_rmsnorm_2d_1pass_f32` (`C=144` `TP=4`, `C=288` `TP=8`):** Wired through `run_res_fused` across Stage 4 (`ri=0→1→2→head`) and Stage 3 (`ri=0→1→2`) (`norm+add: 173.2 → 165.2 ms`, `−8.0 ms` profiled).
4. **Pool-backed `run_mid_attn_fast` (`runtime/qwen_image21_vae.cpp`):** Carves mid-attention buffers (`~97 MiB`) from `pool.x_stage` (`<= 604 MiB`), eliminating 14 `hipMalloc`/`hipFree` calls at `0` extra VRAM (`mid_attn_ms: 21.9 → 19.1 ms`).
5. **Stored lossless `zlib` PNG (`stbi_write_png_compression_level = 0`, `filter=0`):** Drops unprofiled PNG save from **`41 ms` → `9–21 ms`** (`9 ms` in `--verify-det`, `17.5 ms` profiled). Note: stored blocks raise every `1024×1024` RGBA PNG to **`4,195,716 B` (~`4.0 MiB`)** vs `1.84 MiB` at `level=1` (`~41 ms`); decoded RGBA is verified 100% lossless on all 7 visual cases.

### Lessons & Superseded `opt10` Candidate
- **Superseded `opt10` (`f059416b...`, `1,129` kernels, `0` spills) exposed two issues fixed in `opt10b`:**
  1. The templated `k_qi_flash_attn_8w_cached_fast_bf16x2<true, true>` hit `VGPR=255` and regressed `HKVD` attention (`14.10 ms` vs `12.011 ms` in dedicated `k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2<false>`).
  2. `v_exp_f32` (`USE_HW_EXP2=true`) matches `exp2f` with `0 / 1,048,576` diffs on `[-126, 0]`, but flushes subnormals in `[-149, -126)` to `0`, causing `vis_photo_irish` (`P=63`) to diverge vs `opt9` (`6/7` matched). Reverting to `exp2f` restored **7/7 exact byte-identity** with `opt9`.
- **Remaining step-0 regression identified for `opt11`:** `prefix_cached=false` (step 0) in `qi_flash_attn_8w_pack_f16_hkvd_bf16x2` still calls `k_qi_flash_attn_8w_cached_fast_bf16x2<true, true>`, raising profiled `step0_ms` from `1,811.1 ms` (`opt9`) to `1,891.4 ms` (`opt10b`, `+80.3 ms`).

---

## 2. Frozen Binary & Paired Benchmark (`n=5` Alternating, `1024×1024`, 8 Steps)

- **`faf_image_bridge_opt10b` SHA-256:** `1857113f12a2e9cf261a4b5ad3b5b45eecac335e78970fa73e1447cbdb328a81` (**1,130 kernels, 0 spills, `linear_wmma 118..251`, `moe_experts 58..171`, `other 4..255`**).

| Configuration | Active gen median (`n=5`) | Process total median | DiT / VAE / PNG median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|
| `faf_image_bridge_opt9:hit` | `15.550 s` `[15.540..15.550]` | `19.130 s` | `14.25 s / 1.23 s / 0.041 s` | `2689.62 MHz / 91.0 °C` |
| `faf_image_bridge_opt10b:miss` | `15.546 s` `[15.531..15.551]` | `22.619 s` | `14.03 s / 1.21 s / 0.011 s` | `2736.97 MHz / 92.0 °C` |
| **`faf_image_bridge_opt10b:hit`** | **`15.297 s` `[15.290..15.300]`** | **`18.890 s`** | **`14.04 s / 1.21 s / 0.018 s`** | **`2693.00 MHz / 88.0 °C`** |

- Cold runs: `opt9:hit` `wall=19.608 s` (`proc=19.142 s`, `active=15.562 s`), `opt10b:miss` `wall=23.354 s` (`proc=22.619 s`, `active=15.559 s`), `opt10b:hit` `wall=19.326 s` (`proc=18.900 s`, `active=15.310 s`).
- Changed prompts (`n=3` active): `opt10b:miss 15.429 s [15.416..15.536]` (`dit 14.02–14.03 s`, `vae 1.21 s`).
- `profile.json` (`vis_photo_irish`, hit): `dit.total_ms = 14,095.4` (`step0 1,891.4`, `cached 12,203.9`, `embed_pack 27.2`, `norm 3.1`, `attn_proj 3,303.0`, `rope 0`, `attn 3,449.0`, `ffn 7,132.8`, `residual 146.0`, `final_proj 14.6`, `euler 0.09`), `vae.total_ms = 1,250.0` (`denorm 0.53`, `conv1x1 36.5`, `conv3x3 868.9`, `norm 94.4`, `add 70.9`, `mid_attn 19.1`, `upsample 15.6`, `dup_up 23.8`, `rgba_pack 0.08`), `png_save_ms = 17.5`.
- Memory (`vis_photo_irish`, hit): `start_rss 154.5 MiB`, `post_dit_hip_used 96,514.8 MiB` (`+8,145.5 MiB` vs `start_hip_used 88,369.3 MiB`), `post_vae_hip_used 89,466.2 MiB`, `peak_hwm 768.1 MiB`.

---

## 3. Four Independent Verification Verdicts

1. **Repeatability:** PASS — `P=63` `--verify-det` returned `latent_bit_identical=TRUE`; `prefix_cache=on` ≡ `--no-prefix-cache` on both `final_lat_f32.bin` and `rgba_u8.bin` across `p33`, `p48`, `p63`, `p64`, and `p65` (`opt10b_prefix_eq.json`).
2. **Numerical Accuracy:** PASS — Exact `exp2f` and `bf16x2` (`P_hi + P_lo`) compute preserved (`AGENTS.md §4.8`); `v_exp_f32` subnormal flush isolated and reverted.
3. **Optimisation Invariance (`opt10b` vs `opt9`):** **100.000% byte-identical** across all 7 of 7 visual cases on `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` (`visual_suite_opt10b_vs_opt9.json`), with `png_lossless=True` decoded RGBA on all 7.
4. **Model Fidelity (`opt10b` vs Official Upstream BF16):** PASS — automatically identical to `opt9` / `opt8` / `opt7b` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`) by exact byte equality.

---

## 4. Next Step (`opt11` → `< 15.0 s`)

1. Add a dedicated contiguous-HKVD `STEP0=true` path to `k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2` (zero-branch linear KV reads from `[H, P+I, 128]`, removing the `+80 ms` `step0_ms` regression).
2. Precompute `cos_tbl[M, 64]` / `sin_tbl[M, 64]` once per image instead of recomputing `cosf`/`sinf` across every head, layer, and step in `k_qi_wmma_4x4_norm_rope_3axis`.
3. Expose `q/k/v/o` and `ffn_gate/down` sub-timers in `profile.json`, inspect `expand_q8` strip launch / overlap costs (`~403 ms/image` across `qkv/o/gu/down`), and break down the `~80 ms` un-timed `hipMalloc`/`hipFree` gap in `VaeFloatPool`.
