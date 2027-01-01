# CR-004 — `faf_image_bridge_opt6d`: Persistent Exact BF16 Conditioning Cache & `gfx1151` Masked-V Isolation Fix

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-002`](CR-002-faf-image-bridge-opt6b.md) · [`CR-003`](CR-003-qwen4-encoder-negative-result.md)
> **Evidence:** [`paired_bench_opt6d.json`](../benchmarks/qwen-image-2.1/paired_bench_opt6d.json) · [`opt6d_cond_cache_summary.json`](../benchmarks/qwen-image-2.1/opt6d_cond_cache_summary.json) · [`visual_suite_opt6d_vs_opt6b.json`](../benchmarks/qwen-image-2.1/visual_suite_opt6d_vs_opt6b.json) · [`visual_suite_opt6d_vs_official_bf16.json`](../benchmarks/qwen-image-2.1/visual_suite_opt6d_vs_official_bf16.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

1. **Persistent exact BF16 prompt-conditioning cache (`runtime/qwen_image21_cond.{hpp,cpp}`, `tools/faf_image_bridge.cpp`):** Opt-in (`--cond-cache-dir DIR`, `--cond-cache-max-mb 256`), bounded LRU, strictly independent of the DiT prefix cache. Caches the pre-final-RMSNorm `Qwen3-VL-8B` BF16 conditioning tensor losslessly (`FAFQIC01`) with automatic SHA-256 invalidation over the encoder `.faf` 128-byte header and full tensor index (`pread`, no `mmap`), full `tokenizer.json` bytes, prompt template, conditioning contract, and prompt UTF-8 bytes. On cache hit, neither `Tokenizer` nor `Qwen3VlTextModel` is constructed or loaded.
2. **Root-cause fix for `gfx1151` `v_wmma_f32_16x16x16_bf16` masked-V sign-bit leak (`kernels/qwen_image21.hip`):** While validating `opt6c` on `P = 63` (`vis_photo_irish`), `prefix_cache = on` vs `--no-prefix-cache` diverged at `steps = 8` (`10,713 / 262,144` latent floats, `rel_l2 = 2.69e-4`). Live Layer 30 Q/K/V/O dumps pinned a 1-ULP flip (`0xbeb4` vs `0xbeb3`) in `attn_out[62, 15, 66]` even though `q[:63]`, `k[:63]`, and `v[:63]` were bit-identical. Isolating `v[63]` proved that on RDNA 3.5 (`gfx1151`), `v_wmma_f32_16x16x16_bf16(ph, vf, o)` propagates the sign bit of `0.0 * v[j]` (`+0.0` vs `-0.0` — literally bit 15 of `v[63]`) and `NaN` within a 16-key tile into the internal 17-way aligned sum.
   - **Fix (`faf_image_bridge_opt6d`):** Zero changes inside `k_qi_flash_attn_8w_bf16x2`. In the host launcher `qi_flash_attn_8w_bf16x2`, when `!prefix_cached && prefix_len > 0 && img_len > 0`, dispatch prefix causal attention in isolation (`img_len = 0`, never reads image Q/K/V, pads with `+0.0`) followed by image bidirectional attention on the `prefix_cached = true` layout (`q + stride, k + stride, v + stride, ck = k, cv = v`). Zero extra VGPRs, zero spills, identical image-row tiling across all 8 steps, and guaranteed `prefix_cache = on == off` bit-identity by construction.

---

## 2. Frozen Binaries & Zero-Spill Audit

All prior binaries remain preserved untouched in `strixhalo3:/home/abliter8/faf/qwen-image-phase0/`.

| Binary | SHA-256 | Audit (`audit_kernels.py --max-spills 0`) | Active `1024×1024` 8-step |
|---|---|---|---:|
| `faf_image_bridge_baseline` | `4622f5aa202b015a18e68b1b257cf358dd69d3c4a56c0e275075b80eca989ae3` | 0 spills | `176.8 s` |
| `faf_image_bridge_opt3_v1` | `273f963d41d61af5cc2314a47d82248d5e560269001e13a0ba87d728cc36d46e` | 0 spills | `33.32 s` |
| `faf_image_bridge_opt4` | `690c9c063139274e0df6f2d2edf7206e6d4ccd93ace17833c8d7b3d42df4dfbd` | 0 spills | `31.15 s` |
| `faf_image_bridge_opt5` | `a8d11cf96311b87204bd6820fa41e5705e5381b68876e05cddb8a60775f625ad` | 1,091 kernels, 0 spills, `priv=0` | `30.03 s` |
| `faf_image_bridge_opt6` | `0e38bad2bd12817e6f97eb470d6df7cb399f9a9ede946e80f2865eac3086468d` | 1,094 kernels, 0 spills, `priv=0` | `19.98 s` |
| `faf_image_bridge_opt6b` | `ec263d37a08737e89a3ba1a1c77c739a7c4a541afcba740c6409f3172d4b4515` | 1,094 kernels, 0 spills, `priv=0` | `19.67 s` (re-measured paired) |
| `faf_image_bridge_opt6c` | `51eb241cb1a54fccc307788c768e76d37939b97ffba41a26d9c6b61691b4f2ca` | 1,094 kernels, 0 spills, `priv=0` | superseded by `opt6d` (`P=63` bug) |
| **`faf_image_bridge_opt6d`** | **`969d791e5344df852501004e36055da67adfd2736391c9736c33234c0b66efef`** | **1,094 kernels, 0 spills (`other VGPR 4..240`), `priv=0`** | **`19.65 s` miss / `19.42 s` hit** |

---

## 3. Paired Alternating Benchmark (`n=5` Repeated + `n=3` Changed, `1024×1024`, 8 Steps)

Clock & temperature telemetry collected strictly for throttling diagnostics (power/energy pass cancelled per direction).

| Configuration | Active gen median (`n=5`) | Process total median | Container wall median | DiT / VAE median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|---:|
| `faf_image_bridge_opt6b` (fresh enc) | `19.666 s` `[19.666..19.676]` | `26.746 s` | `27.480 s` | `17.24 s / 2.02 s` | `2788.1 MHz / 88.0 °C` |
| `faf_image_bridge_opt6d:miss` (fresh enc + store) | `19.646 s` `[19.625..19.665]` | `26.725 s` | `27.514 s` | `17.22 s / 2.02 s` | `2787.0 MHz / 88.0 °C` |
| **`faf_image_bridge_opt6d:hit` (enc skipped)** | **`19.418 s` `[19.387..19.468]`** | **`22.999 s` (`−3.747 s`)** | **`23.541 s` (`−3.94 s`)** | `17.24 s / 2.02 s` | `2762.1 MHz / 88.0 °C` |

- Cold first image active: `opt6b 19.636 s`, `opt6d:miss 19.635 s`, `opt6d:hit 19.377 s`.
- Changed prompts (`n=3` active): `opt6b 19.554–19.682 s`, `opt6d:miss 19.529–19.649 s` (`cond_cache` miss lookup `25.1–26.3 ms`, hit lookup+H2D `30.8–31.8 ms`).

### Memory Residency on Cache Miss vs Hit (`vis_photo_irish`, `profile.json`, Live Shared UMA Host)

| Snapshot | `opt6d` Miss (Fresh Encoder) | `opt6d` Hit (Encoder Skipped) | Delta |
|---|---:|---:|---:|
| Start HIP used | `88,369.3 MB` | `88,369.3 MB` | `0.0 MB` |
| Post-encoder HIP used | `96,695.6 MB` (`+8,326.3 MB`) | **`88,379.3 MB` (`+10.0 MB`)** | **`−8,316.3 MB`** |
| Post-encoder host RSS | `300.4 MB` | **`164.8 MB`** | `−135.6 MB` |
| Post-DiT HIP used | `96,525.6 MB` | `96,506.0 MB` | `−19.6 MB` |
| Post-VAE HIP used | `89,451.6 MB` | `89,451.4 MB` | `−0.2 MB` |
| Process `VmHWM` | `812.3 MB` | **`769.2 MB`** | `−43.1 MB` |

---

## 4. Conditioning Cache Verification & Edge Tests

- **All 7 visual regression cases (`miss` vs `hit`):** `100%` byte-identical across `cond_bf16.bin`, `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png`. On every hit: `encoder_load_ms = 0`, `encoder_forward_ms = 0`, cache lookup+H2D `28.6–39.2 ms` (vs `3,471–3,542 ms` load + `172–291 ms` forward on miss).
- **Different seed reuse (`seed = 123`, `vis_photo_irish`):** `fresh == hit` across `cond_bf16.bin`, `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png`; `encoder_load_ms = 0`, `encoder_forward_ms = 0`.
- **Payload corruption recovery:** Flipped final byte of `.qic` payload → logged `cond_cache=miss` (`payload_sha256_mismatch`), re-encoded cleanly, matched original `miss` across all 4 artifacts (`seed = 1001`).
- **Tokenizer invalidation:** Modified `tokenizer.json` copy → logged `cond_cache=miss`, stored distinct key (`8` `.qic` files).
- **Bounded LRU eviction (`--cond-cache-max-mb 1`, 4 entries stored):** evicted oldest entries down to `2` files / `884,960 B` (`<= 1,048,576 B`).

---

## 5. Four Independent Verification Verdicts

### Verdict 1 — Repeatability & Prefix-Cache Equivalence
- **PASS (bit-identical).**
- `P = 63` `--verify-det` (3 runs): `latent_bit_identical=TRUE`.
- `prefix_cache = on` vs `--no-prefix-cache` full-pipeline (`1024×1024`, 8 steps, `seed = 42`): **`eq = True`** across `final_lat_f32.bin`, `rgba_u8.bin`, and `faf.png` at all tested boundaries: `P = 33, 47, 48, 49, 63, 64, 65`.

### Verdict 2 — Numerical Accuracy & Live L30 Isolation
- **PASS.**
- `test_opt6_failure_cases.hip` linked against `qwen_image21_opt6d.o`: `SUMMARY: 0 failure(s)` across all 6 widths (`864..1056×1024`), odd tails (`P=17 I=259`, `P=33 I=513`), and 6 VAE shapes (`diffs_cac_vs_unc = 0`, `nonfin = 0`, guard bytes intact).
- Live Layer 30 replay (`P = 63`, `s0` vs `s7`, `s0 + s7.v`, `s0 + (-0.0 v[P:])`, `s0 + (NaN v/k/q[P:])`): **`prefix mism = 0 / 258,048`** (`o[62, 15, 66] = 0xbeb3` across every `+0.0`, `-0.0`, `±10.875`, `±3.5625`, `±huge`, `±maxfin` test of `v[63]` and `v[64]`).

### Verdict 3 — Optimisation Invariance (`opt6d` vs Frozen `opt6b`, Shared Diffusers Noise)
- **Bit-identical on 6 of 7 visual cases; intentional 1-ULP leak fix on `P = 63` (`vis_photo_irish`).**
- `vis_anatomy_hands`, `vis_typography_harbor`, `vis_spatial_books`, `vis_multilingual_jp`, `vis_composition_cafe`, `vis_transparency_badge`: `cond`, `final_lat`, `rgba_u8`, and `faf.png` are **100% byte-identical** (`max_abs = 0.0`, `rel_l2 = 0.0`, `cos = 1.00000000`).
- `vis_photo_irish` (`P = 63`): `cond_bf16` identical; `final_lat` `max_abs = 0.3545`, `rel_l2 = 1.202e-2`, `cos = 0.99992775`; `rgba_u8` `rgb_mae = 0.4351`, `a_mae = 0.00377` (eliminates the `L30` masked-V sign-bit leak present in `opt6b`).

### Verdict 4 — Model Fidelity (`opt6d` vs Official Upstream BF16 `Qwen/Qwen-Image-2.1-Turbo` rev `fc13ba19...`)
- **PASS.** Identical to `opt6b` on 6 of 7 cases; `vis_photo_irish` moves `26.68 → 26.28 dB` (`SSIM 0.9680 → 0.9666`, `RGB MAE 2.347 → 2.486`, `aIoU 1.00000`).

| Case | RGB PSNR (dB) | RGB SSIM | RGB MAE | RGB cos | Alpha MAE | Alpha IoU | Latent cos |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vis_photo_irish` | `26.28` | `0.9666` | `2.486` | `0.996375` | `0.24089` | `1.00000` | `0.997711` |
| `vis_anatomy_hands` | `25.78` | `0.9295` | `5.145` | `0.994637` | `0.23504` | `1.00000` | `0.992569` |
| `vis_typography_harbor` | `16.07` | `0.8555` | `14.071` | `0.965390` | `0.06841` | `1.00000` | `0.977076` |
| `vis_spatial_books` | `28.15` | `0.9665` | `2.960` | `0.997982` | `0.03632` | `1.00000` | `0.995760` |
| `vis_multilingual_jp` | `23.57` | `0.8798` | `6.848` | `0.968203` | `0.04798` | `1.00000` | `0.984269` |
| `vis_composition_cafe` | `22.32` | `0.9244` | `4.845` | `0.989067` | `0.10889` | `1.00000` | `0.993290` |
| `vis_transparency_badge` | `43.44` | `0.9965` | `0.488` | `0.999940` | `0.21727` | `0.99963` | `0.999953` |

---

## 6. Provenance & Next Step (`opt7` → `15 s` Target)

- Clean-room C++/HIP implementation; no competing inference engines inspected or copied. Exact `bf16x2` compute policy (`AGENTS.md §4.8`) preserved with zero spills.
- Next highest-leverage costs from `profile.json`:
  1. **`DiT attn` (`5.40 s`, `33%` peak):** `opt6d` guarantees Pass 2 is always `prefix_cached = true`, unlocking a branchless unmasked main loop (`40 → 16` `v_exp_f32`, removing 1,400+ lines of branching ISA), double-buffered `ds_load_b128` (`98` `s_waitcnt lgkmcnt(0)` stalls), `P_STR = 40` bank-conflict padding, and K/V prefetch.
  2. **`DiT` overhead (`0.95 s`):** fuse `gated_residual + modulated_rmsnorm + linear_pack_x_f16` (eliminates ~51 GB DRAM round-trips per image).
  3. **`VAE` (`2.02 s`):** vectorize `float4` loads, remove inner div/mod, double-buffer LDS, and expand output tiling in `k_vae_conv3x3_direct_pk_bf16x2_f32` (`1.18 s`); optimize `conv1x1` (`291 ms`).
  4. **`PNG` (`125 ms`):** fast lossless deflate level.
