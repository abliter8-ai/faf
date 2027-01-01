# CR-010 — `faf_image_bridge_opt14b`: Sub-15 s Active Generation (`14.945 s` `n=5` Median) with Lossless `zlib-ng level=1` PNG

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-009`](CR-009-faf-image-bridge-opt10b.md) · [`IP-003`](../b-implementation_plans/IP-003-persistent-image-worker.md)
> **Evidence:** [`paired_bench_opt11b.json`](../benchmarks/qwen-image-2.1/paired_bench_opt11b.json) · [`paired_bench_opt12.json`](../benchmarks/qwen-image-2.1/paired_bench_opt12.json) · [`paired_bench_opt13.json`](../benchmarks/qwen-image-2.1/paired_bench_opt13.json) · [`paired_bench_opt14.json`](../benchmarks/qwen-image-2.1/paired_bench_opt14.json) · [`paired_bench_opt14b.json`](../benchmarks/qwen-image-2.1/paired_bench_opt14b.json) · [`opt13_profile.json`](../benchmarks/qwen-image-2.1/opt13_profile.json) · [`opt14_profile.json`](../benchmarks/qwen-image-2.1/opt14_profile.json) · [`opt14b_profile.json`](../benchmarks/qwen-image-2.1/opt14b_profile.json) · [`opt14b_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt14b_prefix_eq.json) · [`visual_suite_opt14b_vs_opt10b.json`](../benchmarks/qwen-image-2.1/visual_suite_opt14b_vs_opt10b.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

**`faf_image_bridge_opt14b`** achieves **`14.945 s` `[14.932..14.965]`** warm `n=5` median active generation at `1024×1024`, 8 Turbo steps, **with default lossless compressed `zlib-ng level=1` PNG** — **`−0.377 s` vs frozen `opt10b:hit` (`15.322 s`)** and **`−4.484 s` vs `opt6d:hit` (`19.429 s`)** — with **cold hit `14.944 s`**, **`0` spills / `priv=0` across all 1,184 kernels**, and **100.000% byte-identical `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` vs frozen `opt10b` across all 7 visual regression cases**.

Every sample of the `n=5` alternating run landed strictly under `15.0 s`: `[14.932, 14.965, 14.945, 14.945, 14.945]`.

### Changes Shipped Across `opt11b → opt12 → opt13 → opt14b`

1. **`opt11b` (`cdfcb7e4...`, 1,155 kernels, 0 spills):**
   - **VAE `__restrict__` aliasing fixes (`kernels/qwen_image21.hip`):** Removed `__restrict__` from `b, sum_out` in `k_vae_add_rmsnorm_2d_1pass_{f32,f4_f32}` and from `a, b, out` in `k_vae_add_f32` (and in new `k_vae_add_rmsnorm_2d_2pass_f4_f32` in `opt14b`).
   - **Step-0 HKVD FlashAttention recovery (`STEP0=true`):** Dedicated contiguous-KV `STEP0=true` path in `k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2` + branchless `rm > m[r]` ternary (`exp2f` preserved), recovering the `~80 ms` step-0 regression flagged in `CR-009`.
   - **GPU `qi_bf16_to_f32` cast:** Replaced 8 blocking D2H+H2D round-trips on `norm_out_scale`.
   - **`to_o` reverted to `SW_MODE=0`; `C=144/288` `float4` 1-pass RMSNorm & fused `add+RMSNorm`.**
   - **Fused VAE `s3up + s4 + head` 2-strip tiling (`VaeFloatPool`):** Shrunk peak VAE scratch from **`4.07 GiB → 2.58 GiB`** and malloc/free churn from `55.2 → 25.3 ms`.
   - **Default `level=1` lossless compressed PNG** (`--png-level <0..9>`, stored `--png-level 0` optional).
   - **Benchmark accounting fix (`tools/qwen_image_validation/run_paired_bench.py`):** Includes both cache-miss lookup and `cond_cache=stored` overhead in `active_gen_s` / `proc_total_s`, and reports `wall_s`, `png_s`, and `cond_cache_ms` separately.

2. **`opt12` (`9c719e65...`, 1,167 kernels, 0 spills):**
   - **FA split prefix + `pref_pv` register prefetch** (`k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2`): Loop 1 `[0, p_end)` overlaps `prefix_len`; Loop 2 `[p_end, kv_full)` is zero-branch contiguous K/V with 4× `uint4` prefetched ahead of `P@V` (`exp2f` + `bf16x2` exact; profiled `attn_ms: 3,333.4 → 3,251.7 ms`).
   - **In-place lossless Q8 `RowMajor → Panel16` repack at DiT load** (`repack_to_panel16` across all 224 block weights, `0` extra disk/steady VRAM; `ffn_ms: 7,189.9 → 7,108.1 ms`).
   - **Direct streaming `zlib-ng` v2.3.3 PNG** (`-DFAF_HAVE_ZLIB_NG=1 -lz-ng`, zero 4.2 MiB filtered copy, filter=0 row streaming; `level=1` **`41 ms → 15–17 ms`**, `2.47 MiB` vs `4.20 MiB` stored).
   - **x86 SHA-NI FIPS 180-4 SHA-256** (`runtime/qwen_image21_cond.cpp`, runtime `__builtin_cpu_supports` fallback): **`cond_cache_ms: 29.3 → 8.2 ms`** with exact key identity (`babbecf4629bd8865505af94d368a844bfb272139f53ab30bde583e7a9462d87`).
   - Reverted `to_q/to_k` to `SW_MODE=0`.

3. **`opt13` (`86343d11...`, 1,169 kernels, 0 spills):**
   - **Reverted factored RoPE table (`hw_cs`) back to inline SFU `cosf/sinf`:** Microbench proved inline `cosf/sinf` beat the `28.7 KiB` table (`2.929` vs `3.001 ms`, **`−37 ms/image`** on `gfx1151`).
   - **Double-buffered `w_pk` prefetch VAE `conv3×3` kernels (`bf16x2`, exact summation order):**
     - `k_vae_conv3x3_direct_pk_v2_8w1r_pw_bf16x2_f32<9>` (`TH=8, TW=16, 256t, 158 VGPRs`) for `64 <= H <= 512`.
     - `k_vae_conv3x3_direct_pk_v2_4x2_tw32_pw_bf16x2_f32<9>` (`TH=4, TW=32, 256t, 152 VGPRs`) for `H > 512`.
     - Dropped unprofiled `vae_run_s` from **`1.18 s → 1.10 s`** (`−80 ms`).

4. **`opt14b` (`48147597...`, 1,184 kernels, 0 spills) — Current Best:**
   - **All proven `opt14` 0-ULP VAE optimizations (`1.10 s → 1.07 s` unprofiled across all 13 runs):**
     - Exact sequential `c=0..C-1` `float4` 2-pass RMSNorm (`k_vae_rmsnorm_2d_2pass_f4_f32`, `NT_OUT` when `>16 MiB`) and aliasing-safe fused `add+RMSNorm` (`k_vae_add_rmsnorm_2d_2pass_f4_f32`) for `C ∈ {576, 1152}` (`s0..s2`, `s3 ri=0`, `mid0`, `mid1→mid2`, `mid2→s0`; `0/4,194,304` diffs vs scalar ref).
     - 2D `float2` `upsample2x` (`k_vae_upsample2x_f2_f32`, zero 64-bit div/mod, single read per input pixel; `upsample_ms: 15.7 → 11.9 ms`).
     - 2D `float4` `dup_up2x_add` fallback + **fused `dup_up2x_add + RMSNorm`** (`k_vae_dup_up2x_add_rmsnorm_2d_1pass_f4_f32<8,36>` for `s3up`, `0/4M` diffs, `−2.385 ms/strip × 2`; exact sequential `2-pass` variant for `s0up..s2up`, `0/1M` diffs, `s1up −1.50 ms`, `s2up −2.05 ms`).
     - Double-buffered `w_pk` prefetch VAE `conv1×1` (`k_vae_conv1x1_direct_pk_pw_bf16x2_f32<4>`; `conv1x1_ms: 36.8 → 32.2 ms`).
     - Tight exact 8-row halo on fused `s3up + s4 + head` strips (`hs3 = 262 → 260`, `hs4 = 524 → 520`; `s3up 1 + s4 6 + head 1 = 8` rows exact).
   - **Dead `rope_p_cs_` / `rope_hw_cs_` allocations removed (`−19.3 MiB` DiT allocation).**
   - **DiT kept verbatim at `opt13`** (reverted `opt14`'s `30 MiB` down-proj `expand_ws` + 2D `expand` + `USE_CS` template after paired `n=5` proved they regressed `dit` by `+160 ms`).

---

## 2. Paired Benchmark Progression (`n=5` Alternating, `1024×1024`, 8 Steps)

*(Each row is from its paired `n=5` alternating run on `strixhalo3`; `opt14b` directly compared against `opt10b` and `opt13` in `paired_bench_opt14b.json`.)*

| Run / Config | PNG | Active gen median (`n=5`) | Proc / Wall median | DiT / VAE / PNG / `cc` | `sclk` med / max temp |
|---|---|---:|---:|---:|---:|
| `paired_bench_opt11b`: `opt11b:hit` | `lvl=1` (`stbi`) | `15.220 s` `[15.210..15.251]` | — | `13.97 / 1.18 / 0.041 / 29.1 ms` | — |
| `paired_bench_opt12`: `opt12:hit` | `lvl=1` (`z-ng`) | `15.155 s` `[15.145..15.174]` | — | `13.95 / 1.18 / 0.016 / 8.2 ms` | — |
| `paired_bench_opt13`: `opt13:hit` *(note 1)* | `lvl=1` (`z-ng`) | `15.066 s` `[14.975..15.106]` | `18.715 / 19.163 s` | `13.92 / 1.10 / 0.017 / 8.2 ms` | `2686 MHz / 93 °C` |
| `paired_bench_opt14`: `opt14:hit` *(reverted)* | `lvl=1` (`z-ng`) | `15.118 s` `[15.093..15.206]` | `18.808 / 19.371 s` | `14.01 / 1.07 / 0.020 / 8.2 ms` | `2651 MHz / 91 °C` |
| **`paired_bench_opt14b`: `opt10b:hit`** | `lvl=0` stored | `15.322 s` `[15.292..15.333]` | `18.873 / 19.293 s` | `14.06 / 1.22 / 0.013 / 29.1 ms` | `2690 MHz / 92 °C` |
| **`paired_bench_opt14b`: `opt13:hit`** | `lvl=1` (`z-ng`) | `14.984 s` `[14.975..15.074]` | `18.685 / 19.131 s` | `13.86 / 1.10 / 0.017 / 8.1 ms` | `2684 MHz / 91 °C` |
| **`paired_bench_opt14b`: `opt14b:hit`** | `lvl=1` (`z-ng`) | **`14.945 s` `[14.932..14.965]`** | **`18.635 / 19.066 s`** | **`13.85 / 1.07 / 0.017 / 8.3 ms`** | **`2685 MHz / 91 °C`** |
| **`paired_bench_opt14b`: `opt14b:miss`** | `lvl=1` (`z-ng`) | `15.234 s` `[15.223..15.344]` | `22.442 / 23.106 s` | `13.85 / 1.07 / 0.015 / 8.6 ms` | `2731 MHz / 96 °C` |

- **Note 1 (`paired_bench_opt13.json` `r3`):** Raw sample preserved; transient host stall hit `enc=5.98s`, `cond_cache=347.9ms`, `png=88ms` on `r3`.
- **Cold runs (`paired_bench_opt14b.json`):** `opt10b:hit 15.622 s` (`miss` priming), `opt13:hit 14.963 s`, **`opt14b:hit 14.944 s`** (`wall 19.044 s`), `opt14b:miss 15.212 s` (`wall 23.150 s`).
- **Changed prompts (`n=3`, `opt14b:miss`):** **`15.208 s`** `[15.158..15.259]` (`dit 13.82–13.89 s`, `vae 1.07 s`).
- **Memory (`opt14b_profile.json`, hit):** `start_hip_used 88,369.3 MiB`, `post_dit_hip_used 96,516.3 MiB` (`+8,147.0 MiB`, `−19.3 MiB` vs `opt13_profile`), `post_vae_hip_used 89,467.6 MiB`, `peak_hwm 769.6 MiB`.

---

## 3. Discarded / Negative Experiments

- **Factored `28.7 KiB` RoPE `hw_cs` table (`opt11b/opt12` → reverted in `opt13`):** `3.001` vs inline SFU `cosf/sinf` `2.929 ms` (`+37 ms/image`).
- **`opt14` DiT changes (`30 MiB` down-proj `expand_ws` + 2D `expand` + `USE_CS` template → reverted in `opt14b`):** Isolated 4-layer hot microbench favored `strip=1280` (`8.772` vs `8.821 ms`) and 2D expand (`0.588` vs `0.616 ms`), but real 32-layer paired `n=5` regressed `dit` by `+160 ms` (`13.85 → 14.01 s`, `sclk` `2684 → 2651 MHz`). Note `qi_linear_q8_gated_residual` auto-balances `30 MiB` to `4×1024` unless overridden, and overriding to `3×1280 + 256` fills `94%` of the `32 MiB` MALL.
- **`C=576` / `C=1152` 1-pass `float4` RMSNorm:** Faster (`6.66` vs `8.34 ms` on `s3 ri=0`), *but* reordered FP32 reduction caused `2.87M / 4.19M` diffs (`max_ulp=22`, `1.19e-6`); rejected in favor of exact sequential 2-pass `float4` (`0/4M` diffs).
- **VAE `conv3×3` LDS-transposed epilogue (`8w1r 17.29 → 19.67 ms`, `s2_256 16.81 → 17.20 ms`, `tw32` slower), `K_LD=32` (`20.91 ms`), `ds_read_b64` (noise-level/slower), `NT_X`/`NT_O` (slower), `FA` `bc64`/double-buffered/`vf_pipe` (all `256` regs/spilled), `GU`/`DN` `NT` cold codes, `NT_store` on `96 MiB` `x_packed_ffn_` (`+91.8 ms`), `v_exp_f32` vs `exp2f` (`0.0 ms` inside `FA` `m3`, subnormal flush breaks `vis_photo_irish`).**

---

## 4. Four Independent Verification Verdicts (`faf_image_bridge_opt14b`)

- **Binary SHA-256:** `48147597609c199acc96b5379caf12aea901e97cad71b1f8979df9dc45d14496` (**1,184 kernels, 0 spills: `linear_wmma 118..251`, `moe_experts 58..171`, `other 4..256`**).

1. **Repeatability:** PASS — `P=63` `--verify-det` returned `latent_bit_identical=TRUE`; `prefix_cache=on` ≡ `--no-prefix-cache` on `final_lat_f32.bin` and `rgba_u8.bin` across `p33`, `p48`, `p63`, `p64`, `p65` (`opt14b_prefix_eq.json`).
2. **Numerical Accuracy:** PASS — Exact `exp2f`, `bf16x2` (`P_hi + P_lo`), and sequential `c=0..C-1` FP32 RMSNorm reduction order preserved (`AGENTS.md §4.8`).
3. **Optimisation Invariance (`opt14b` vs frozen `opt10b`):** **100.000% byte-identical** across all 7 of 7 visual cases on `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` (`visual_suite_opt14b_vs_opt10b.json`), with `png_lossless=True` decoded RGBA from `zlib-ng level=1` PNGs on all 7.
4. **Model Fidelity (`opt14b` vs Official Upstream BF16):** PASS — automatically identical to `opt10b` / `opt9` / `opt8` / `opt7b` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`) by exact byte equality.

---

## 5. Next Step

Proceed to [`IP-003-persistent-image-worker.md`](../b-implementation_plans/IP-003-persistent-image-worker.md) (awaiting David's approval) to keep `QwenImage21Dit`, `QwenImage21VaeDecoder`, and `Tokenizer` resident across requests, eliminating `~4.1 s` of per-invocation load/init overhead (`wall_s: 19.07 s → ~15.0 s` cache hit, `23.11 s → ~18.7 s` cache miss).
