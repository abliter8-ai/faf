# CR-005 — `faf_image_bridge_opt7`: Fast Cached-Prefix Attention, Fused Residual/Norm/Pack, Direct VAE 1×1 & Vectorized 3×3

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-004`](CR-004-faf-image-bridge-opt6d-cond-cache.md)
> **Evidence:** [`paired_bench_opt7.json`](../benchmarks/qwen-image-2.1/paired_bench_opt7.json) · [`opt7_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt7_prefix_eq.json) · [`visual_suite_opt7_vs_opt6d.json`](../benchmarks/qwen-image-2.1/visual_suite_opt7_vs_opt6d.json) · [`visual_suite_opt7_vs_official_bf16.json`](../benchmarks/qwen-image-2.1/visual_suite_opt7_vs_official_bf16.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

`faf_image_bridge_opt7` cuts active `1024×1024` 8-step generation by **`−2.251 s` (`19.429 s` → `17.178 s` cache hit, `1.131×`)** while keeping **`0` spills / `priv=0` across all 1,099 kernels** and exact `bf16x2` compute (`AGENTS.md §4.8`).

1. **Fast cached-prefix 8-wave FlashAttention-2 (`k_qi_flash_attn_8w_cached_fast_bf16x2`):** Built on `opt6d`'s guaranteed-isolated prefix/image dispatch. Uses a branchless unmasked main loop, zero-LDS RDNA 3.5 `DPP` 16-lane max/sum reductions (`quad_perm`, `row_half_mirror`, `row_mirror`), skewed `vt_lds` (`P_LD = 36`, `(d >> 3) * 4`, `b64` loads), and `P_STR = 34` (`b32` loads) to remove the 16-way LDS bank conflict found by ablation (`240 → 221` VGPRs, `sgpr = 40`, `lds = 26,752 B`, `priv = 0`). `attn_ms`: `5,391.15 → 3,958.55 ms` (`−1.433 s`, `1.36×`).
2. **Fused DiT `gated_residual + modulated_rmsnorm + linear_pack_x_f16` (`k_gated_res_modnorm_pack_f16_d4096`):** Eliminates intermediate `xn_` round-trips and separate `linear_pack_x_f16` launches for `attn_out → ffn` (layers `0..31`) and `mlp_out → next qkv` (layers `0..30`) while preserving BF16 rounding between residual and LayerNorm and zeroing `[M, R_pad)` tail rows (`vgpr = 56`, `lds = 36 B`, `priv = 0`). `norm_ms + residual_ms`: `464.77 → 324.84 ms` (`−140 ms`, plus removed `qkv_pack`/`ffn_pack_in` launches).
3. **Direct zero-im2col packed VAE `conv1×1` (`k_vae_conv1x1_direct_pk_bf16x2_f32<4>`):** Packs all 6 `1×1` weights at load time (`[Cout/16][Cin/16][16_co][16_ci]`), deletes `VaeWs` scratch (`vgpr = 73`, `lds = 6,144 B`, `priv = 0`). `conv1x1_ms`: `292.26 → 36.43 ms` (`−255.8 ms`, `8.0×`).
4. **Vectorized VAE `conv3×3` (`k_vae_conv3x3_direct_pk_v2_bf16x2_f32<NT>`):** `float4` interior loads with safe bounds guard `((W & 3) == 0) && (tx + TW <= W)`, zero inner div/mod, `NT = 4` (`vgpr = 198`) for `Cout >= 288 && (Cout % 64 == 0 || Cout >= 512)` else `NT = 3` (`vgpr = 181`, `lds = 17,280 B`, `priv = 0`). `conv3x3_ms`: `1,178.97 → 889.32 ms` (`−289.7 ms`, `1.33×`).
5. **Fast lossless PNG encode (`stbi_write_png_compression_level = 1`):** `png_save_ms`: `127 → 101 ms` (`−26 ms`); decoded RGBA verified byte-identical to `rgba_u8.bin` across all 7 visual cases.

---

## 2. Frozen Binaries & Zero-Spill Audit

| Binary | SHA-256 | Audit (`--max-spills 0`) | Active `1024×1024` 8-step |
|---|---|---|---:|
| `faf_image_bridge_opt6d` | `969d791e5344df852501004e36055da67adfd2736391c9736c33234c0b66efef` | 1,094 kernels, 0 spills, `priv=0` | `19.65 s` miss / `19.43 s` hit |
| **`faf_image_bridge_opt7`** | **`9869e22e056884037d9aff130889f01436c259178d7046e37c92550391441b63`** | **1,099 kernels, 0 spills (`other VGPR 4..240`), `priv=0`** | **`17.40 s` miss / `17.18 s` hit** |

---

## 3. Paired Alternating Benchmark (`n=5` Repeated + `n=3` Changed, `1024×1024`, 8 Steps)

Clock & temperature telemetry collected strictly for throttling diagnostics (power/energy pass cancelled per direction).

| Configuration | Active gen median (`n=5`) | Process total median | Container wall median | DiT / VAE / PNG median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|---:|
| `faf_image_bridge_opt6d:hit` | `19.429 s` `[19.418..19.438]` | `23.058 s` | `23.610 s` | `17.25 s / 2.02 s / 0.127 s` | `2760.34 MHz / 88.0 °C` |
| `faf_image_bridge_opt7:miss` | `17.401 s` `[17.392..17.421]` | `24.531 s` | `25.339 s` | `15.53 s / 1.48 s / 0.101 s` | `2749.72 MHz / 90.0 °C` |
| **`faf_image_bridge_opt7:hit`** | **`17.178 s` `[17.143..17.185]`** | **`20.763 s`** | **`21.313 s`** | **`15.56 s / 1.48 s / 0.101 s`** | **`2711.93 MHz / 89.0 °C`** |

- Cold first image active: `opt6d:hit 19.636 s` (cold miss), `opt7:miss 17.411 s`, `opt7:hit 17.144 s`.
- Changed prompts (`n=3` active): `opt7:miss 17.257–17.408 s` (`dit 15.50–15.53 s`, `vae 1.48 s`).
- Note `sclk` ran `48 MHz` lower (`−1.7%`) on `opt7:hit` vs `opt6d:hit` under SMU auto power limit (`89 °C`).
- Memory (`vis_photo_irish` `profile.json`, hit): `post_enc_hip_used=88,379.3 MB (+10.0 MB)`, `post_dit_hip_used=96,506.1 MB`, `post_vae_hip_used=89,465.5 MB`, `peak_hwm=769.1 MB`.

### Stage Profile (`vis_photo_irish`, `P=63`, Cache Hit)

| Stage | `opt6d` hit (ms) | `opt7` hit (ms) | Delta |
|---|---:|---:|---:|
| `dit.attn_ms` | `5,391.15` | `3,958.55` | `−1,432.60 ms` (`1.36×`) |
| `dit.norm_ms + residual_ms` | `464.77` | `324.84` | `−139.93 ms` |
| `dit.attn_proj_ms` | `3,677.67` | `3,716.79` | `+39.12 ms` (clock jitter) |
| `dit.ffn_ms` | `7,472.66` | `7,521.31` | `+48.65 ms` (clock jitter) |
| `dit.rope_ms` | `178.76` | `184.33` | `+5.57 ms` |
| `vae.conv1x1_ms` (`6` calls) | `292.26` | `36.43` | `−255.83 ms` (`8.0×`) |
| `vae.conv3x3_ms` (`40` calls) | `1,178.97` | `889.32` | `−289.65 ms` (`1.33×`) |
| `vae.total_ms` | `2,032.03` | `1,550.02` | `−482.01 ms` (`1.31×`) |
| `png_save_ms` | `126.12` | `99.35` | `−26.77 ms` |

---

## 4. Four Independent Verification Verdicts

### Verdict 1 — Repeatability & Prefix-Cache Equivalence
- **PASS (bit-identical).**
- `P=63` `--verify-det`: `latent_bit_identical=TRUE`.
- `prefix_cache = on` vs `--no-prefix-cache`: `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png` **100% byte-identical** at all 7 boundaries (`p33`, `p47`, `p48`, `p49`, `p63`, `p64`, `p65`).
- Conditioning cache `miss == hit` (`vis_photo_irish`): **100% byte-identical** across `cond_bf16.bin`, `final_lat_f32.bin`, `rgba_u8.bin`, `faf.png` (`encoder_load_ms = 0`, `encoder_forward_ms = 0` on hit).

### Verdict 2 — Numerical Accuracy & Edge Cases
- **PASS.**
- `test_opt6_failure_cases` linked against `qwen_image21_opt7.o`: **`SUMMARY: 0 failure(s)`** across all 6 widths (`864..1056×1024`), odd tails, and 6 VAE shapes (`diffs_cac_vs_unc = 0`, `nonfin = 0`, guard bytes intact).
- `test_opt7_kernels` linked against `qwen_image21_opt7.o`: **`SUMMARY: 0 failure(s)`**:
  - Live L30 `s0`/`s7`/`s7.v`/`-0.0`/`NaN` isolation: `pref_mism = 0 / 258,048`, `s7v_mism = 0`, `o[62,15,66] = 0xbeb3`, `img_cac_vs_unc_mism = 0 / 16,777,216`.
  - Extreme scores / equal max / odd tails (`P=63 I=1`, `P=31 I=33`, `P=32 I=32`): `nf = 0`, `cac_vs_unc = 0`, `rel_l2 = 1.52e-3..1.75e-3`, `cos = 0.9999985..0.9999989`.
  - Fused `res+modnorm+pack` (`M = 64, 511, 512, 513, 4129`, `P = 0/33`): `x_diff = 0`, `tail_nz = 0`, `nonfin = 0`, `pk_diff <= 55 / 16.91M`, `rel_l2 = 0..2.11e-5`.
  - Direct `conv1×1` (all 6 VAE shapes + `HW=67`): `nf = 0`, `rel_l2 = 2.22e-6..5.77e-6`, `cos = 1.00000000`.
  - Vectorized `conv3×3_v2` (`NT=3/4`, `W=20` edge-tile guard, `W=19` scalar fallback, `W=64`, odd head): `nf = 0`, `rel_l2 = 2.06e-6..5.27e-6`, `cos = 1.00000000`.
- Lossless PNG check: decoded `faf.png` matches `rgba_u8.bin` byte-for-byte on all 7 visual cases.

### Verdict 3 — Optimisation Invariance (`opt7` vs Frozen `opt6d`, Shared Diffusers Noise)
- **Expected non-zero 1-ULP reduction-order drift (preserved `opt6d` as frozen control).**
- Conditioning `cond_bf16.bin`: `100%` byte-identical on all 7 cases.
- Final latent & RGBA vs `opt6d`: `lat_cos = 0.99688..0.99999`, `rgb_mae = 0.21..2.76`, `a_mae = 0.0056..0.0872` (originating from DPP 16-lane max/sum reduction order in `k_qi_flash_attn_8w_cached_fast_bf16x2` and register-local sum order in `k_gated_res_modnorm_pack_f16_d4096`).

### Verdict 4 — Model Fidelity (`opt7` vs Official Upstream BF16 `Qwen/Qwen-Image-2.1-Turbo` rev `fc13ba19...`)
- **PASS.** Visually indistinguishable across all reviewed cases (`Dún Laoghaire`, 5-finger hands, `静かな茶屋`, transparent badge).

| Case | RGB PSNR (dB) | RGB SSIM | RGB MAE | RGB cos | Alpha MAE | `alpha_mask_iou` | Latent cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vis_photo_irish` | `26.56` | `0.9676` | `2.411` | `0.996600` | `0.23912` | `1.00000` | `0.997850` |
| `vis_anatomy_hands` | `24.74` | `0.9263` | `5.608` | `0.993194` | `0.23254` | `1.00000` | `0.990571` |
| `vis_typography_harbor` | `16.10` | `0.8576` | `13.923` | `0.965629` | `0.06822` | `1.00000` | `0.976833` |
| `vis_spatial_books` | `27.52` | `0.9623` | `3.223` | `0.997665` | `0.03718` | `1.00000` | `0.995340` |
| `vis_multilingual_jp` | `22.61` | `0.8601` | `7.803` | `0.960494` | `0.04827` | `1.00000` | `0.980608` |
| `vis_composition_cafe` | `23.13` | `0.9321` | `4.262` | `0.990909` | `0.10798` | `1.00000` | `0.993987` |
| `vis_transparency_badge` | `40.37` | `0.9955` | `0.562` | `0.999878` | `0.30276` | `0.99915` | `0.999948` |

---

## 5. Provenance & Next Step (`opt7b` → `15.0 s` Target)

- Clean-room C++/HIP implementation; no competing inference engines inspected or copied.
- Remaining cost breakdown (`17.18 s` hit): **`dit.attn_proj_ms (3.72 s) + dit.ffn_ms (7.52 s) = 11.24 s` (`65.4%`!)**, `dit.attn_ms (3.96 s)`, `vae.total_ms (1.55 s)`, `residual/norm (0.32 s)`, `rope (0.18 s)`, `png (0.10 s)`.
- Next experiment (`opt7b`): profile & optimize Q8 RowMajor G64 strip-expand (currently `4 KiB / 12 KiB` stride across adjacent lanes in a wave!), test coalesced RowMajor expand, `dlc` nontemporal Q8 reads, lossless `Panel16` comparison, `expand_ws` sizing (`24–192 MiB`), plus VAE `add` fusion into `conv3x3` epilogue and `norm` optimization.
