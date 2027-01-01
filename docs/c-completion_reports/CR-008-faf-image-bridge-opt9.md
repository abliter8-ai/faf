# CR-008 — `faf_image_bridge_opt9`: Separate-`p_lds` FlashAttention, 128 B-Coalesced `gated_residual`, Step-0 Strip Sizing, Aliased VAE Pool & Fast Lossless `zlib` PNG

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`CR-007`](CR-007-faf-image-bridge-opt8.md)
> **Evidence:** [`paired_bench_opt9.json`](../benchmarks/qwen-image-2.1/paired_bench_opt9.json) · [`opt9_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt9_prefix_eq.json) · [`visual_suite_opt9_vs_opt8.json`](../benchmarks/qwen-image-2.1/visual_suite_opt9_vs_opt8.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)

---

## 1. Summary

`faf_image_bridge_opt9` reduces active `1024×1024` 8-step generation by **`−0.522 s` (`16.062 s` → `15.540 s` cache hit; `−3.889 s` vs `opt6d:hit` `19.429 s`)** and brings full process total to **`19.102 s`**, with **`0` spills / `priv=0` across all 1,118 kernels**, and **100.000% byte-identical `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` vs `opt8` across all 7 visual regression cases** (plus 100% lossless decoded RGBA from `zlib` PNGs on all 7).

1. **Separate `p_lds` in `k_qi_flash_attn_8w_cached_fast_bf16x2` (`35,456 B <= 64 KiB`):** Eliminates 130 `lds_barrier()` calls/launch (`s_waitcnt lgkmcnt(0)` guards intra-wave `p_lds` writes before reads; zero occupancy change at `VGPR=221`, 1 CTA/CU). `attn_ms: 3,858.8 → 3,714.9 ms` (`−143.9 ms` profiled).
2. **128 B-coalesced `k_qi_wmma_4x4_gated_res` epilogue + `NT` Q8 code loads on `4k` projections:** Replaced the `32 B / 8 KiB`-stride epilogue with `out_lds[4][16][72]` coalesced `128 B` cache-line reads/writes (`8` lanes × `16 B`), and added `__builtin_nontemporal_load` (`slc dlc`) on `uint4` codes only (cached `scale`/`minv`) in `k_qi_expand_single_q8_g64` for `N*K <= 16 MiB` (`0.290 → 0.127 ms` isolated; gated off for `down` where `nt=1` measured `0.369 vs 0.360 ms`). `attn_proj_ms: 3,438.3 → 3,354.3 ms` (`−84.0 ms`).
3. **Wave-aligned step-0 (`M % 128 != 0`) `expand_ws` sizing (`runtime/qwen_image21.cpp`):** `gate_up` switches `15 → 24 MiB` (`44.77 → 50.28 TF/s`, `−65 ms`) and `down` switches `16 → 12 MiB` (`33.34 → 43.17 TF/s`, `−91 ms`) on `M % 128 != 0`. `step0_ms: 1,962.3 → 1,811.1 ms` (`−151.2 ms`).
4. **VAE `conv3×3` streamed-`wf` `NT=6` (`Cout in [288, 576]`, `Cout % 96 == 0`, `H >= 256`):** `k_vae_conv3x3_direct_pk_v2_bf16x2_f32<6, true>` (`0 / 18,874,368` mismatches vs `<4, false>`). `conv3x3_ms: 889.9 → 860.2 ms` (`−29.7 ms`).
5. **5-buffer aliased `VaeFloatPool` + zero-copy `stage_in` buffer swap (`runtime/qwen_image21_vae.cpp`):** Cuts peak VAE scratch from `6.92 → 4.07 GiB` (`−2.85 GiB`), removes `~1.0 GiB` of D2D `stage_in` copies (`~10 ms`), eliminates the duplicate unused `VaeFloatPool` declaration, and switches CPU latent denormalization to explicit `std::fmaf` for compiler-flag-independent byte parity with `opt8`. Unprofiled `vae_run_s: 1.34 → 1.23 s` (`−0.11 s`).
6. **Fast lossless PNG via `STBIW_ZLIB_COMPRESS` + `zlib` (`filter=0`, `level=1`):** `png_save_ms: 100.6 → 41.4 ms` (`−59.2 ms`; `vis_photo_irish` `1.93 → 1.84 MB`, 100% lossless decoded RGBA verified on all 7).

### Negative / Discarded Experiments
- `k_fa_deep` `V_BEHIND_QK` and `WAVES=4` (`BR=64`): slower (`14.12–19.50 ms` vs `13.66 ms`).
- VAE `conv3×3` `TH=16, TW=16, 8w`: slower across all shapes (`10–35%` regression).
- VAE `conv3×3` `TH=8, TW=16, 4w, NT=9` (both `ri` hoisted): spilled `18` VGPRs (`Private: 52 B`); `NT=8` slower on `1152/576/288`.
- VAE 1-pass RMSNorm for `C=576/1152` (`TP=16/32, NCH=36`): regressed `−5.2 / −4.9 ms` vs coalesced 2-pass.
- `NT` loads on Q8 `scale`/`minv` (`uint16_t`): hurt `gate_up`/`down` by breaking 2-byte coalescing.
- `stbi_write_force_png_filter = 0` alone (with `stb` zlib): only `124.6 → 120.7 ms`; `zlib` was the real bottleneck.

---

## 2. Frozen Binary & Paired Benchmark (`n=5` Alternating, `1024×1024`, 8 Steps)

- **`faf_image_bridge_opt9` SHA-256:** `bc9cc459e9d4bef35dbfbc336aff8d3beb4dbffc20f014d634297811c1465408` (**1,118 kernels, 0 spills, `linear_wmma 118..251`, `moe_experts 58..171`, `other 4..240`, linked with `libz.so.1`**).

| Configuration | Active gen median (`n=5`) | Process total median | DiT / VAE / PNG median | `sclk` med / max edge temp |
|---|---:|---:|---:|---:|
| `faf_image_bridge_opt8:hit` | `16.062 s` `[16.052..16.084]` | `19.662 s` | `14.59 s / 1.34 s / 0.103 s` | `2706.32 MHz / 89.0 °C` |
| `faf_image_bridge_opt9:miss` | `15.780 s` `[15.770..15.800]` | `22.920 s` | `14.23 s / 1.23 s / 0.040 s` | `2736.44 MHz / 91.0 °C` |
| **`faf_image_bridge_opt9:hit`** | **`15.540 s` `[15.520..15.543]`** | **`19.102 s`** | **`14.24 s / 1.23 s / 0.041 s`** | **`2693.52 MHz / 89.0 °C`** |

- Cold runs: `opt8:hit` `wall=20.158 s` (`active=16.032 s`), `opt9:miss` `wall=23.676 s` (`active=15.759 s`), `opt9:hit` `wall=19.670 s` (`active=15.540 s`).
- Changed prompts (`n=3` active): `opt9:miss 15.689 s [15.675..15.812]` (`dit 14.21–14.24 s`, `vae 1.23 s`).
- `profile.json` (`vis_photo_irish`, hit, pre-`std::fmaf` binary with identical kernels): `dit.total_ms = 14,424.1` (`step0 1,811.1`, `cached 12,612.9`, `attn_proj 3,354.3`, `rope 0`, `attn 3,714.9`, `ffn 7,149.4`, `residual 144.4`, `final 8.8`, `euler 0.10`), `vae.total_ms = 1,322.4` (`conv3x3 860.2`, `norm 126.8`, `add 46.4`, `conv1x1 36.4`, `dup_up 23.8`, `mid_attn 21.9`, `upsample 15.5`), `png_save_ms = 41.4`.

---

## 3. Four Independent Verification Verdicts

1. **Repeatability:** PASS — `P=63` `--verify-det` returned `latent_bit_identical=TRUE`; `prefix_cache=on` ≡ `--no-prefix-cache` on `final_lat_f32.bin` and `rgba_u8.bin` across all 7 boundary lengths (`p33`–`p65`, `opt9_prefix_eq.json`).
2. **Numerical Accuracy:** PASS — `k_vae_conv3x3_direct_pk_v2_bf16x2_f32<6, true>` matched `<4, false>` with `0 / 18,874,368` mismatches; initial `1.9e-6` `vae_in_f32` diff traced to CPU FMA contraction and fixed with explicit `std::fmaf`.
3. **Optimisation Invariance (`opt9` vs `opt8`):** **100.000% byte-identical** across all 7 of 7 visual cases on `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, and `rgba_u8.bin` (`visual_suite_opt9_vs_opt8.json`), with `png_lossless=True` decoded RGBA on all 7.
4. **Model Fidelity (`opt9` vs Official Upstream BF16):** PASS — automatically identical to `opt8` / `opt7b` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`) by exact byte equality.

---

## 4. Next Step (`opt10` → `< 15.0 s`)

Benchmarks staged in `bench_opt10.hip`:
1. `1`-row/wave (`TH=8, TW=16, 8w` and `TH=4, TW=16, 4w`) `NT=9` VAE `conv3×3` (`72` acc VGPRs, `0%` waste on `144/288/576/1152`, `3×` fewer `x` reads on `s4`).
2. Fused VAE `add + RMSNorm` across ResBlocks + moving `mid_attn` buffers into `VaeFloatPool`.
3. `BC=64` FlashAttention (half the barriers & softmax rescales; `p_lds` reused in 32-key halves).
4. Optional `zlib` `level=0` lossless PNG (`~1 ms`, `4.2 MB`) if needed to cross `< 15.0 s`.
