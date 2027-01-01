# CR-007 — `faf_image_bridge_opt8`: Per-Decode VAE Buffer Pool & Fused DiT `norm+RoPE` / `gated_residual` Epilogues

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-006`](CR-006-faf-image-bridge-opt7b.md)
> **Evidence:** [`paired_bench_opt8.json`](../benchmarks/qwen-image-2.1/paired_bench_opt8.json) · [`opt8_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt8_prefix_eq.json) · [`visual_suite_opt8_vs_opt7b.json`](../benchmarks/qwen-image-2.1/visual_suite_opt8_vs_opt7b.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

`faf_image_bridge_opt8` cuts active `1024×1024` 8-step generation by **`−0.521 s` (`16.583 s` → `16.062 s` cache hit; `−3.367 s` vs `opt6d:hit` `19.429 s`)** and brings full process total under 20 seconds (**`19.662 s`**), with **`0` spills / `priv=0` across all 1,115 kernels**, and **100.000% byte-identical `cond_bf16.bin`, `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png` vs `opt7b` across all 7 visual regression cases**.

1. **Per-decode grow-on-demand `VaeFloatPool` (`runtime/qwen_image21_vae.cpp`):** Reuses temporary FP32 buffers across all 17 ResBlocks, 4 upsamples, middle attention, and head within a single `decode_rgba` call while retaining zero persistent VRAM between images. Unprofiled `vae_run_s` drops **`1.48 s` → `1.33 s` (`−0.15 s`)**. *(Note: a duplicate unused `struct VaeFloatPool` declaration exists at the bottom of `qwen_image21_vae.cpp` and is queued for cleanup in `opt9`.)*
2. **Fused `to_q / to_k` `RMSNorm(128) + 3-axis RoPE` epilogue (`k_qi_wmma_4x4_norm_rope_3axis<FullM>`, `vgpr=189/190, lds=8704, priv=0`):** Uses single-strip `k_qi_expand_single_q8_g64<P16>` (`vgpr=25, priv=0`) and GPU-initialized `rope_freqs_` (`k_qi_init_rope_freqs_3axis`, matching `norm_and_rope_head_3axis` bit-for-bit via `powf`). Mirrors `[0, P)` directly into `cache_k_` on step 0 and eliminates the separate `32.8 GB` DRAM read/write pass (`rope_ms: 185.6 → 0.0 ms`). Guarded against wave-subset divergence before `__syncthreads()`.
3. **Fused `to_out / down` in-place `gated_residual` epilogue (`k_qi_wmma_4x4_gated_res<SW_MODE, SW_COLS, FullM>`, `vgpr=191, lds=3072, priv=0`) + single-read `k_modnorm_pack_f16_d4096` (`vgpr=37, lds=36, priv=0`):** Eliminates `proj_out_` / `mlp_out_` intermediate DRAM write/read round trips and cuts `residual_ms` from `324.6 → 143.1 ms` (`−181.5 ms`).
4. **Negative / diagnostic findings informing `opt9`:**
   - `Panel16` vs `RowMajor` Q8 weight layout showed `0.00–0.03 ms` difference on cold rotating weights — keeping `RowMajor`.
   - Cold `M = 4129` (`step 0`, `m_blks = 33`) hits a wave-quantization cliff at the current `M = 4096`-tuned strip sizes (`down` at `16 MiB` drops `48.30 → 34.85 TF/s` from `165` vs `160` CTAs; `gate_up` at `15 MiB` drops `51.33 → 44.79 TF/s`).
   - Pre-transposed `V^T` direct global load FlashAttention variants (`m1_vtdirect`, `m0_vtlds_b128`, `m0_vtlds_b64`) were slower than `opt7b` (`14.24–52.5 ms` vs `13.74 ms`) and discarded.

---

## 2. Frozen Binary & Paired Benchmark (`n=5` Alternating, `1024×1024`, 8 Steps)

- **`faf_image_bridge_opt8` SHA-256:** `6243269e870fe20509cac67001eed52eb11b2e091d83f2eba984a09664ac9146` (**1,115 kernels, 0 spills, `other VGPR 4..240`, `priv=0`**).

| Configuration | Active gen median (`n=5`) | Process total median | DiT / VAE / PNG median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|
| `faf_image_bridge_opt7b:hit` | `16.583 s` `[16.562..16.595]` | `20.153 s` | `14.97 s / 1.48 s / 0.104 s` | `2699.25 MHz / 89.0 °C` |
| `faf_image_bridge_opt8:miss` | `16.321 s` `[16.291..16.333]` | `23.431 s` | `14.60 s / 1.33 s / 0.102 s` | `2747.85 MHz / 92.0 °C` |
| **`faf_image_bridge_opt8:hit`** | **`16.062 s` `[16.044..16.083]`** | **`19.662 s`** | **`14.60 s / 1.33 s / 0.103 s`** | **`2707.19 MHz / 90.0 °C`** |

- Cold runs: `opt7b:hit` `wall=24.714 s` (`active=16.803 s`), `opt8:miss` `wall=24.216 s` (`active=16.312 s`), `opt8:hit` `wall=20.172 s` (`active=16.084 s`).
- Changed prompts (`n=3` active): `opt8:miss 16.201 s [16.175..16.299]` (`dit 14.57 s`, `vae 1.33–1.34 s`).
- `profile.json` (`vis_photo_irish`, hit, event-timed):
  - `dit.total_ms = 14,842.5` (`step0 1,962.33`, `cached 12,880.1`, `embed 27.50`, `norm 3.15`, `attn_proj 3,438.31`, `rope 0`, `attn 3,858.78`, `ffn 7,341.15`, `residual 143.11`, `final 8.74`, `euler 0.10`).
  - `vae.total_ms = 1,455.74` (`conv3x3 889.87`, `norm 126.73`, `add 46.28`, `conv1x1 36.37`, `dup_up 23.81`, `mid_attn 22.24`, `upsample 15.59`, `denorm 0.26`, `rgba_pack 0.09` → `1,161.2 ms` kernel sum vs `1,330 ms` unprofiled).
  - `png_save_ms = 100.58`.
  - `memory_mb`: `start_hip_used 88,369.3`, `post_dit_hip_used 96,514.4`, `post_vae_hip_used 89,465.8`, `peak_hwm 768.6`.

---

## 3. Four Independent Verification Verdicts

1. **Repeatability:** PASS — `P=63` `--verify-det` returned `latent_bit_identical=TRUE`; `prefix_cache=on` ≡ `--no-prefix-cache` byte-for-byte on `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png` across all 7 boundary lengths (`p33, p47, p48, p49, p63, p64, p65`, see `opt8_prefix_eq.json`).
2. **Numerical Accuracy:** PASS — GPU `powf` `rope_freqs_` matches `norm_and_rope_head_3axis` (`0 / 16,777,216` mismatches); `test_opt8_fused` verified `gres x_mism=0, pk_mism=0` on `M=4096, 4129`.
3. **Optimisation Invariance (`opt8` vs `opt7b`):** **100.000% byte-identical** across all 7 of 7 visual cases on `cond_bf16.bin`, `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png` (`visual_suite_opt8_vs_opt7b.json`).
4. **Model Fidelity (`opt8` vs Official Upstream BF16):** PASS — automatically identical to [`opt7b`](../benchmarks/qwen-image-2.1/visual_suite_opt7b_vs_official_bf16.json) / `opt7` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`, lossless PNG verified on all 7) by exact byte equality with `opt7b`.

---

## 4. Next Step (`opt9` → `< 15.0 s` active cache hit)

1. **FlashAttention deep pipeline (`bench_opt9_fa_deep.hip`):** Separate `p_lds` (removes 130 `lds_bar()` barriers/call), overlap `V` loads with `Q@K^T` and `vt_lds` writes with softmax, test `WAVES=4` (`BR=64, BC=32`) and `ld_b64` on `P_STR=36`.
2. **Step-0 (`M = 4129`) `expand_ws` strip tuning (`bench_opt9_vae_and_q8.hip`):** Eliminate the `165`-vs-`160` CTA wave cliff on `down` and `gate_up` (`~−100–150 ms`).
3. **PNG row-filter fast path:** `stbi_write_force_png_filter = 0` with `compression_level = 1` (expected `~−65–75 ms`, lossless decode verified).
4. **VAE remaining overhead (`~170 ms` gap + `conv3×3` + `norm`):** Larger `TH=16, TW=16, 8w` / streamed-`wf` `NT=5/6` `conv3×3` tiles, 1-pass `C=576/1152` RMSNorm, zero-copy `stage_in` buffer swapping, GPU latent denormalization, and closing the `1.16 s` → `1.33 s` unprofiled gap (reusing `VaeFloatPool` / `mid_attn` buffers).
