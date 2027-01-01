# CR-006 — `faf_image_bridge_opt7b`: Fused Attention→F16 Pack Epilogue, Wave-Aligned Q8 Strip Sizing & 1-Pass VAE RMSNorm

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-005`](CR-005-faf-image-bridge-opt7.md)
> **Evidence:** [`paired_bench_opt7b.json`](../benchmarks/qwen-image-2.1/paired_bench_opt7b.json) · [`visual_suite_opt7b_vs_opt7.json`](../benchmarks/qwen-image-2.1/visual_suite_opt7b_vs_opt7.json) · [`visual_suite_opt7b_vs_official_bf16.json`](../benchmarks/qwen-image-2.1/visual_suite_opt7b_vs_official_bf16.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

`faf_image_bridge_opt7b` reduces active `1024×1024` 8-step generation by **`−0.588 s` (`17.173 s` → `16.585 s` cache hit; `−2.844 s` vs `opt6d:hit` `19.429 s`)**, with **`0` spills / `priv=0` across all 1,105 kernels**, and **100.000% byte-identical `cond_bf16.bin` and `final_lat_f32.bin` vs `opt7` across all 7 visual regression cases**.

1. **Shape-aware `expand_ws` sizing aligned to 40 CUs & 32 MiB MALL (`runtime/qwen_image21.cpp`):** Backing scratch raised `24 → 32 MiB` (`+8 MiB`).
   - `to_q / to_k / to_v / to_out` (`4096×4096`): `32 MiB` (`1` strip vs `2`, `42.9 → 47.5 TF/s`).
   - `gate_up_swiglu` (`12288×4096`): `15 MiB` (`13×960` strips, `50.07 → 51.23 TF/s`).
   - `down` (`4096×12288`): `16 MiB` (`7×640` strips, exact `5×32 = 160` CTAs = `2.0` full waves on 40 CUs, `41.66 → 48.22 TF/s`).
   - *(Note: inline Q8→F16 WMMA prototype was also benchmarked and discarded — `6–40 TF/s` vs `48–51 TF/s` for `strip_expand_4x4`.)*
2. **Fused FlashAttention → packed F16 `x_packed_` epilogue (`qi_flash_attn_8w_pack_f16_bf16x2`):** Uses exact `cvt_pkrtz` (matching `linear_pack_x_f16` bit-for-bit, `0 / 17.04M` step-0 diffs, `0 / 16.78M` cached diffs; `vgpr = 221`, `lds = 26,752 B`, `priv = 0`). Eliminates `attn_out_` write/read and all 256 `linear_pack_x_f16` launches. Includes `R_pad - prefix_len` grid sizing so tail rows `[M_total, R_pad)` are always zeroed for any `P`.
3. **1-pass register-resident VAE RMSNorm (`k_vae_rmsnorm_2d_1pass_f32`):** Compile-time `NCH = 36` for `C = 144` (`TP = 4`, `vgpr = 96..103`) and `C = 288` (`TP = 8`, `vgpr = 96..106`), `priv = 0`, `177–191 GB/s`. Also vectorized `k_vae_add_f32` with `float4`.
4. **Discarded experiment (`res_add` fused into VAE `conv3×3` epilogue):** Removed `46.5 ms` of `vae_add_f32` but regressed `conv3×3_ms` by `+113.1 ms` (`889 → 1,002 ms`) due to uncoalesced scalar residual reads inside `conv3×3`. Reverted cleanly.

---

## 2. Frozen Binary & Paired Benchmark (`n=5` Alternating, `1024×1024`, 8 Steps)

- **`faf_image_bridge_opt7b` SHA-256:** `0d1c51e084b3030a5fcda6187208b5c4e2aca8de0571eb655611bf8765896cf5` (**1,105 kernels, 0 spills, `other VGPR 4..240`, `priv=0`**).

| Configuration | Active gen median (`n=5`) | Process total median | Container wall median | DiT / VAE / PNG median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|---:|
| `faf_image_bridge_opt7:hit` | `17.173 s` `[17.154..17.175]` | `20.744 s` | `21.302 s` | `15.55 s / 1.48 s / 0.102 s` | `2712.69 MHz / 89.0 °C` |
| `faf_image_bridge_opt7b:miss` | `16.813 s` `[16.802..16.843]` | `23.903 s` | `24.693 s` | `14.94 s / 1.48 s / 0.103 s` | `2739.46 MHz / 91.0 °C` |
| **`faf_image_bridge_opt7b:hit`** | **`16.585 s` `[16.567..16.587]`** | **`20.175 s`** | **`20.725 s`** | **`14.97 s / 1.48 s / 0.104 s`** | **`2699.29 MHz / 88.0 °C`** |

- Changed prompts (`n=3` active): `opt7b:miss 16.678–16.780 s` (`dit 14.90–14.93 s`, `vae 1.47–1.48 s`).
- `profile.json` (`vis_photo_irish`, hit): `dit.total_ms = 14,928.2` (`attn_proj 3,281.55`, `attn 3,910.72`, `ffn 7,160.20`, `residual 324.58`, `rope 185.58`), `vae.total_ms = 1,498.07` (`conv3x3 902.00`, `norm 127.01`, `add 46.23`, `conv1x1 36.30`, `dup_up 23.84`, `mid_attn 22.19`, `upsample 15.52` → **`1,173.4 ms` accounted vs `1,498.1 ms` total = `324.7 ms` `hipMalloc`/`hipFree` GTT churn!**), `post_dit_hip_used = 96,514.3 MB` (`+8.2 MB` vs `opt7`).

---

## 3. Four Independent Verification Verdicts

1. **Repeatability:** PASS — `P=63` `--verify-det` `TRUE`; `prefix_cache=on` ≡ `off` across all 7 boundaries (`p33`–`p65`) (verified pre-`cvt_pkrtz` fix on identical layout; final binary checked on `test_opt7_kernels` + 7 visual cases).
2. **Numerical Accuracy:** PASS — `test_opt7_kernels` (`0 failure(s)`), `chk_pack_eq` (`step0: 0 / 17,039,360`, `cached: 0 / 16,777,216`).
3. **Optimisation Invariance (`opt7b` vs `opt7`):** **100.000% byte-identical `cond_bf16.bin` and `final_lat_f32.bin` on all 7 of 7 visual cases.** `rgba_u8` differs by at most `1` LSB on ~0.002% of pixels (`rgb_mae = 0.000018..0.000046`, `a_mae = 0.000006..0.000017`) from 1-pass FP32 RMSNorm reduction order in the VAE.
4. **Model Fidelity (`opt7b` vs Official Upstream BF16):** PASS — identical to `opt7` to `0.00 dB` / `0.0000` SSIM / `0.00000` `alpha_mask_iou` on all 7 cases (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915` on transparent badge, lossless PNG verified on all 7).

---

## 4. Next Step (`opt8` → `< 15.5–15.0 s`)

1. **VAE buffer pool (`−0.30–0.32 s`, 100% bit-identical!):** Eliminate `~325 ms` of per-block `hipMalloc`/`hipFree` GTT churn inside `decode_rgba` / `run_res`.
2. **DiT `to_q / to_k` fused `RMSNorm(128) + 3-axis RoPE` epilogue (`~−0.18 s`):** Eliminate `32.8 GB` DRAM read/write pass (`rope_ms = 186 ms`).
3. **DiT `o_proj / down` fused `gated_residual` epilogue + 1-read `modnorm_pack_f16` (`~−0.16 s`):** Eliminate `32.3 GB` DRAM read/write pass (`proj_out_`, `mlp_out_`).
4. **Re-examine live vs microbench gap in `FFN` (`7.16 s` live vs `6.31 s` warm bench)** and `attn_ms` (`3.91 s`).
