# CR-002 — `faf_image_bridge_opt6b`: Sub-20s Qwen-Image 2.1 Turbo on `gfx1151`

> **Branch:** `feat/qwen-image-2.1` (off `upstream/main` @ `83093ab`)
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`IP-002`](../b-implementation_plans/IP-002-faf-image-bridge.md) · [`CR-001`](CR-001-qwen-image-2.1-phase0.md)
> **Evidence:** [`paired_bench_opt56.json`](../benchmarks/qwen-image-2.1/paired_bench_opt56.json) · [`visual_suite_opt6b_parity.json`](../benchmarks/qwen-image-2.1/visual_suite_opt6b_parity.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Frozen Binaries & Zero-Spill Audit

All prior binaries remain preserved untouched in `strixhalo3:/home/abliter8/faf/qwen-image-phase0/`.

| Binary | SHA-256 | Audit (`audit_kernels.py --max-spills 0`) | Active `1024×1024` 8-step |
|---|---|---|---:|
| `faf_image_bridge_baseline` | `4622f5aa202b015a18e68b1b257cf358dd69d3c4a56c0e275075b80eca989ae3` | 0 spills | `176.8 s` (warm) |
| `faf_image_bridge_opt3_v1` | `273f963d41d61af5cc2314a47d82248d5e560269001e13a0ba87d728cc36d46e` | 0 spills | `33.32 s` (paired med) |
| `faf_image_bridge_opt4` | `690c9c063139274e0df6f2d2edf7206e6d4ccd93ace17833c8d7b3d42df4dfbd` | 0 spills | `31.15 s` (paired med) |
| `faf_image_bridge_opt5` | `a8d11cf96311b87204bd6820fa41e5705e5381b68876e05cddb8a60775f625ad` | 1,091 kernels, 0 spills, `priv=0` | `30.03 s` (paired med) |
| `faf_image_bridge_opt6` | `0e38bad2bd12817e6f97eb470d6df7cb399f9a9ede946e80f2865eac3086468d` | 1,094 kernels, 0 spills, `priv=0` | `19.98 s` (`conv1x1` reg.) |
| **`faf_image_bridge_opt6b`** | **`ec263d37a08737e89a3ba1a1c77c739a7c4a541afcba740c6409f3172d4b4515`** | **1,094 kernels, 0 spills, `priv=0`** | **`19.65 s` (paired med)** |

Key `opt6b` device kernels (`--cuda-device-only -S`, `gfx1151`):
- `k_qi_flash_attn_8w_bf16x2`: `VGPR=240 SGPR=42 vspill=0 sspill=0 priv=0 lds=26624 B`
- `k_vae_conv3x3_direct_pk_bf16x2_f32`: `VGPR=173 SGPR=42 vspill=0 sspill=0 priv=0 lds=17280 B`
- `k_vae_pack_conv3x3_w_bf16`: `VGPR=18 SGPR=27 vspill=0 sspill=0 priv=0 lds=0 B`

---

## 2. Paired Alternating Benchmark (`n=5` Repeated + `n=3` Changed, Real `Qwen3-VL-8B` Encoder)

Workload: `1024×1024`, 8 Turbo steps, batch 1, `--on-demand-encoder`, `prefix_cache=on`, alternating order per round, no profiling flags or tensor dumps. Clock & temperature telemetry collected strictly for throttling diagnostics (power/energy pass cancelled per direction).

| Metric | `faf_image_bridge_opt5` | `faf_image_bridge_opt6b` | Delta |
|---|---:|---:|---:|
| Active gen median (`n=5` rep) | `30.027 s` `[29.837..30.207]` | **`19.646 s` `[19.616..19.686]`** | **`−10.381 s` (`1.53×`)** |
| Process total median (incl. loads) | `36.967 s` | **`26.716 s`** | `−10.251 s` |
| Cold first image active | `29.818 s` | **`19.636 s`** | `−10.182 s` |
| DiT denoising median (`8` steps) | `23.79 s` | **`17.23 s`** | `−6.56 s` |
| VAE decode median (`1024×1024` RGBA) | `5.81 s` | **`2.00 s`** | `−3.81 s` |
| Changed prompts active (`n=3`) | `29.712–30.025 s` | **`19.495–19.598 s`** | `−10.2 s` |
| `sclk` median / edge temp max | `2831.86 MHz` / `85.0 °C` | `2788.08 MHz` / `88.0 °C` | `−44 MHz` / `+3 °C` |

Profiled stage breakdown (`irish_00`, precomputed `cond_bf16.bin`, 33 rows):
- **`DiT attn`:** `11,886.2 ms (opt5) →` **`5,399.6 ms`** (`−6.49 s`, `2.20×`)
- **`VAE conv3x3(40)`:** `5,010.4 ms (opt5) →` **`1,179.2 ms`** (`−3.83 s`, `4.25×`)
- **Combined `Attn + VAE conv3x3`:** `16.90 s →` **`6.58 s`** (meets `< 7.0 s` target by `0.42 s`)
- **`VAE conv1x1(6)`:** `290.9 ms (opt5) → 925.9 ms (opt6 regression) →` **`291.2 ms (opt6b)`** (fixed by load-time `w_sc_pad` padding `stage4.res0.sc` `Cin=288 → K_pad=320`)
- **Untouched stages:** `FFN 7,473.6 ms`, `attn_proj 3,668.9 ms`, `norm 223.4 ms`, `rope 178.4 ms`, `residual 238.3 ms`, `PNG 127.0 ms`

---

## 3. Memory Accounting (Live Shared UMA Host)

| Snapshot | `opt5` | `opt6b` | Notes |
|---|---:|---:|---|
| Start HIP used (live containers) | `88,369.3 MB` | `88,369.3 MB` | Existing fleet containers untouched |
| Post-encoder HIP used (`--on-demand-encoder`) | `96,695.6 MB` | `96,695.6 MB` | `+8.33 GB` transient (unloaded before DiT) |
| Post-DiT HIP used | `96,544.0 MB` | **`96,506.0 MB`** (`96,525.6` w/ enc) | `−38 MB` (`a_qh..a_ol` removed) |
| Post-VAE HIP used | `88,953.3 MB` | `89,451.4 MB` | `+498 MB` (`~463 MiB` packed `3×3` weights, `−~45 MiB` `VaeWs`) |
| Process `VmHWM` (precomputed cond / live enc) | `783.0 MB` / — | **`767.0 MB`** / `808.5–811.4 MB` | No double-counting with UMA/GTT |

---

## 4. Four Independent Verification Verdicts

### Verdict 1 — Repeatability (`irish_00`, `cond_bf16.bin` 33 rows, `seed=42`)
- **PASS (bit-identical).** `verify_det: latent_bit_identical=TRUE` across cold + 2 warm repeats (`17.18 / 17.25 / 17.28 s`).
- `irish_00_opt6b`, `irish_00_opt6b_det`, and `irish_00_opt6b_nc` (`--no-prefix-cache`) share identical raw SHA-256 across all outputs:
  - `final_lat_f32.bin`: `bb21628a6b14336f538d9d879abe8f5e0c878120929f803e0c0298f554b9f1a7`
  - `rgba_u8.bin`: `671b7cea6e6dc6c12d06a281c3bf718658a1def21d9375401c95dd0f8059238f`
  - `faf.png`: `e11af870ebe8ca5a4b04ac99ecb5017da86e3d294ebb951076924ea98c86b2a2`

### Verdict 2 — Numerical Accuracy (vs Scalar FP32 Reference, `test_opt6_failure_cases.hip`)
- **PASS (43 kernels, 0 spills, `SUMMARY: 0 failure(s)`).**
- `qi_flash_attn_8w_bf16x2` across all 6 standardized widths (`864, 896, 928, 992, 1024, 1056 × 1024`) + odd tails (`P=17 I=259`, `P=33 I=513`): `diffs_cac_vs_unc=0`, `nonfin=0`, guard bytes intact; FP32 ref `cos=0.99999977..0.99999987`, `rel_l2=5.02e-4..6.73e-4`.
- `vae_conv3x3_direct_pk_bf16x2_f32` (`64→1152 64×64`, `64→96 17×19`, `144→4 33×35`, `144→4 128×128`, `288→144 32×32`, `144→144 128×128`): `nonfin=0`, guard bytes intact; FP32 ref `cos=1.00000000`, `rel_l2=3.29e-6..9.93e-6`.

### Verdict 3 — Optimisation Invariance (Raw SHA-256 + Floating-Point Drift)
- **NON-IDENTICAL (expected summation-order shift; disclosed and isolated below).** `opt5` remains frozen (`36c5b9a6...` / `b83135c9...` / `1d0066d7...`). `opt6b` is preserved as its own candidate; `opt3_v1` vs `baseline` prior drift remains preserved/disclosed.

#### Raw SHA-256 (`irish_00`, `seed=42`)
| Artifact | `opt5` | `opt6` | `opt6b` |
|---|---|---|---|
| `final_lat_f32.bin` | `36c5b9a6286514d47b17549aa671fb6a2224569d915bb202f6ffa7cb79efc55f` | `bb21628a6b14336f538d9d879abe8f5e0c878120929f803e0c0298f554b9f1a7` | `bb21628a6b14336f538d9d879abe8f5e0c878120929f803e0c0298f554b9f1a7` |
| `rgba_u8.bin` | `b83135c917a14e0ffc6fb22e194c77fe68194432f98d0d8cb0fb3852989e5955` | `58a8f26909264c9fc3f622b29015f13cb3f7044bedf1a58bf904b38dfa4a2c2a` | `671b7cea6e6dc6c12d06a281c3bf718658a1def21d9375401c95dd0f8059238f` |
| `faf.png` | `1d0066d7037f2765cfbce9c227d18507eb3976368273e124fdfe68e28bd8159b` | `4c5c833ac4eb05888e6de52e709e0d0e542beca28830a5e9fc83c4165b281c5b` | `e11af870ebe8ca5a4b04ac99ecb5017da86e3d294ebb951076924ea98c86b2a2` |

#### Full-Pipeline Pairwise Drift (`irish_00`)
- **`opt6` vs `opt6b`:**
  - `final_lat`: `0 / 1,048,576` B mismatch (`max_abs=0, rel_l2=0, cos=1.000000000`).
  - `rgba_u8`: `108 / 4,194,304` B mismatch (`diff_hist={1: 108}`, all `±1` LSB); RGB `88/3,145,728` (`mae=0.000028, rel_l2=4.83e-5, cos=0.999999999`), Alpha `20/1,048,576` (`mae=0.000019, rel_l2=1.72e-5, cos=1.000000000`). Cause: `stage4.res0.sc` moved from scalar FP32 fallback (`opt6`) back to `bf16x2` WMMA (`opt6b`).
- **`opt5` vs `opt6`:**
  - `final_lat`: `727,873 / 1,048,576` B (`260,813 / 262,144` floats), `max_abs=3.22914, rel_l2=4.0508e-2, cos=0.999179287`.
  - `rgba_u8`: `1,181,204 / 4,194,304` B, `max=205`, RGB `1,173,641` (`mae=0.641854, rel_l2=3.0503e-2, cos=0.999536652`), Alpha `7,563` (`max=3, mae=0.007220, rel_l2=3.3444e-4, cos=0.999999944`).
- **`opt5` vs `opt6b`:**
  - `final_lat`: `727,873 / 1,048,576` B (`260,813 / 262,144` floats), `max_abs=3.22914, rel_l2=4.0508e-2, cos=0.999179287`.
  - `rgba_u8`: `1,181,208 / 4,194,304` B, `max=205`, RGB `1,173,649` (`mae=0.641857, rel_l2=3.0503e-2, cos=0.999536651`), Alpha `7,559` (`max=3, mae=0.007216, rel_l2=3.3435e-4, cos=0.999999944`). `988,172` diffs are `±1`, `122,099` are `±2`; the `205` outlier is a single left-corner chamfer flip on the blue signpost.
  - Block 0 drift (`opt6` vs `opt5`): `max_abs=1, rel_l2=3.1559e-4, cos=0.99999995` (FlashAttn-2 `BC=32` online softmax + `exp2f` summation order, amplified across 48 layers × 8 steps).

#### Isolated Decoder-Only Comparison (Decoding `irish_00_opt5/final_lat_f32.bin`, `[64, 64, 64]`)
| Decoder | Time | `rgba_u8.bin` SHA-256 | `faf.png` SHA-256 |
|---|---:|---|---|
| `opt5` | `5.82 s` | `b83135c917a14e0ffc6fb22e194c77fe68194432f98d0d8cb0fb3852989e5955` | `1d0066d7037f2765cfbce9c227d18507eb3976368273e124fdfe68e28bd8159b` |
| `opt6` | `2.63 s` | `a7b943cdfa3e3ade65dc4663fce7d8464f5fbc9918fbf5cebc31c35a497eaa6b` | `13621c916d153f34ca67a3c02a3db1718cd4494a3b8a28bb9bca12a17210d672` |
| `opt6b` | **`1.99 s`** | `1c80ff406f5222aaaadec09d239e7f89e155047a46a76bda6248b199c95ea4de` | `0b1ca28b892590b889ec891227e820b60d1e5287743315bc656ec0fa381a256f` |

- `iso opt6 vs opt6b`: `89 / 4,194,304` B (`hist={1: 89}`); RGB `65` (`mae=0.000021, cos=0.999999999`), Alpha `24` (`mae=0.000023, cos=1.000000000`).
- `iso opt5 vs opt6`: `1,490 / 4,194,304` B (`hist={1: 1490}`); RGB `1,297` (`mae=0.000412, cos=0.999999983`), Alpha `193` (`mae=0.000184, cos=0.999999999`).
- `iso opt5 vs opt6b`: **`1,521 / 4,194,304` B (`hist={1: 1521}`, 0 diffs ≥ 2 LSB)**; RGB `1,326` (`mae=0.000422, rel_l2=1.88e-4, cos=0.999999982`), Alpha `195` (`mae=0.000186, rel_l2=5.36e-5, cos=0.999999999`).

### Verdict 4 — Model Fidelity (7 Visual Fixtures vs Official Diffusers BF16)
All 7 cases rendered with live `Qwen3-VL-8B` encoder (`19.57–19.74 s` active each) and visually inspected side-by-side (`ref | opt3 | opt6b`):

| Case | RGB `mae` / `cos` / `corr` | Alpha `mae` / `corr` / `IoU` | Visual Check |
|---|---|---|---|
| `vis_photo_irish` | `2.32` / `0.9964` / `[0.981,0.979,0.981]` | `0.24` / `0.391` / `1.0` | Crisp `"Dún Laoghaire"`, fada exact |
| `vis_anatomy_hands` | `5.44` / `0.9945` / `[0.978,0.977,0.974]` | `0.23` / `0.401` / `1.0` | Natural portrait, 5 fingers per hand |
| `vis_typography_harbor` | `13.88` / `0.9664` / `[0.847,0.874,0.907]` | `0.06` / `0.683` / `1.0` | Crisp `"QUIET COVE HARBOR"` serif sign |
| `vis_spatial_books` | `3.49` / `0.9965` / `[0.976,0.975,0.966]` | `0.04` / `0.380` / `1.0` | 3 stacked books (R/B/G), cup right, pen below |
| `vis_multilingual_jp` | `4.59` / `0.9820` / `[0.976,0.964,0.948]` | `0.05` / `0.409` / `1.0` | Crisp `"静かな茶屋"` (beat `opt3` RGBA cos) |
| `vis_composition_cafe` | `2.98` / `0.9954` / `[0.985,0.985,0.988]` | `0.11` / `0.585` / `1.0` | Hex tiles, 2 chairs, print, rainy arch window |
| `vis_transparency_badge` | **`0.49` / `0.99997`** / `[0.9995,0.9997,0.9999]` | **`0.18` / `0.99998` / `0.99984`** | `66.60%` vs `66.59%` transparent (beat `opt3`) |

---

## 5. Provenance & Clean-Room Log
- All `opt6b` kernels (`qi_flash_attn_8w_bf16x2`, `vae_pack_conv3x3_w_bf16`, `vae_conv3x3_direct_pk_bf16x2_f32`) were authored independently from first principles against AMD `gfx1151` ISA specs and the model's published I/O definitions.
- External `diffusers` fixtures were used strictly offline outside the production runtime for Verdict 4 scoring.
- Rejected approaches retained out of runtime: `ql1` Q-reload (`42.3 ms`, tail bug), `nt=1` KV load (`38.3 ms`), `qreg_bc64` (`vspill=282`), `qreg_bc32 sep_p` (`vspill=6`), `P_STR=36` (`22.2 ms`), `8w pref=1` (`vspill=10`), attention strips `MS >= 1536` (32 MiB MALL cliff), 1-term BF16 VAE shortcut (violates `§4.8`).

## 6. Next Steps
1. **Track 2:** Execute `export_qwen4_cond` non-interference check + `1,200`-prompt / `27`-probe exports on `strixhalo3`, analyze on `ruin-ultra` (`900 fit / 100 dev / 200 untouched held-out`, post-`txt_in` evaluation, minimal pairs).
2. **Speed stretch (`~15 s` active target):** Largest remaining cost is `DiT Attn` (`5.40 s`, `33%` of `59.4 TFLOP/s` peak); pushing toward `~60%` peak (`~2.9 s`) plus DiT/VAE fusion and `conv1x1` batching puts **`~15.8 s`** (without touching FFN/proj) and **`~14.6–15.2 s`** (with modest FFN/proj tuning) in reach.
