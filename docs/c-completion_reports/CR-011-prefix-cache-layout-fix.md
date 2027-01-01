# CR-011 — `faf_image_bridge_opt15`: Prefix-Cache Layout & Dispatch Threshold Fix (`I < 512`, `I < 64`)

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA)
> **Related:** [`CR-010`](CR-010-faf-image-bridge-opt14b-sub15s.md) · [`IP-003`](../b-implementation_plans/IP-003-persistent-image-worker.md)
> **Evidence:** [`repro_prefix_512_opt14b.json`](../benchmarks/qwen-image-2.1/repro_prefix_512_opt14b.json) · [`repro_prefix_512_opt15.json`](../benchmarks/qwen-image-2.1/repro_prefix_512_opt15.json) · [`opt15_prefix_eq.json`](../benchmarks/qwen-image-2.1/opt15_prefix_eq.json) · [`opt15_verify_summary.json`](../benchmarks/qwen-image-2.1/opt15_verify_summary.json) · [`visual_suite_opt15_vs_opt14b_opt10b.json`](../benchmarks/qwen-image-2.1/visual_suite_opt15_vs_opt14b_opt10b.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)
> **Private diagnostic archive (`ruin-ultra`, mode `0700`):** `/srv/vault/archive/qwen-image-2.1-20270101/` (raw failing `opt14b` tensors from `fixtures_faf/repro_prefix_512_opt14b_raw/`, post-fix verification dumps, matching binaries and object files, and GPU core dumps).

---

## 1. Summary

Reproduced and resolved two latent prefix-cache dispatch/layout bugs in `QwenImage21Dit::forward_velocity` (`runtime/qwen_image21.{hpp,cpp}`) where `step 0` (`M = P + I`) and cached steps `1..7` (`M = I`) crossed a row-count threshold in opposite directions:

1. **Bug #1 — `512`-row `HKVD` cache layout mismatch (`I < 512 && P + I >= 512`):**
   - On `opt14b`, `step 0` (`M = P + I >= 512`) selected the fused `HKVD` Q/K/V path and wrote `cache_k_`/`cache_v_` in **`[H, P, 128]`** layout.
   - Cached steps `1..7` (`M = I < 512`) fell back to the unfused Q/K/V path and read `cache_k_`/`cache_v_` as **`[P, H, 128]`** token-major layout.
   - Affected `64×64` (`P >= 496`), `256×256` (`P >= 256`), `320×320` (`P >= 112`), and `352×352` (`P >= 28`), corrupting both latents and RGBA outputs (`cos = 0.5416..0.7347`, `max_abs = 1.881..3.692`).
2. **Bug #2 — `64`-row `WMMA` vs `linear_q8` / attention kernel mismatch (`I < 64 && P + I >= 64`):**
   - On `opt14b` at `64×64` (`I = 16`), `P >= 48` gave `step 0` and `prefix_cache=off` `M >= 64` (FP16 `linear_q8_wmma_packed` + `qi_flash_attn_8w_pack_f16_bf16x2`), while cached steps `1..7` ran `M = 16 < 64` (BF16 `linear_q8` + scalar `qi_block_causal_attn_bf16`), causing numerical drift (`cos = 0.999052`, `max_abs = 0.2006` at `P = 48`).

**`faf_image_bridge_opt15`** fixes both root causes cleanly:

- Tracks explicit prefix-cache state on `QwenImage21Dit`: `cache_is_hkvd_`, `cache_prefix_len_`, `cache_lh_`, `cache_lw_`.
- Checks `(cache_prefix_len_ == P && cache_lh_ == lh && cache_lw_ == lw)` on `use_prefix_cache` and asserts `qkv_hkvd == cache_is_hkvd_` across all 32 blocks whenever filling or consuming prefix KV cache.
- Gates `allow_hkvd` on `use_prefix_cache ? cache_is_hkvd_ : (fill_prefix_cache ? (I >= 512) : (M >= 512))`, guaranteeing identical cache layout between fill and read across every resolution.
- Gates `use_wmma_q8` on `P + I >= 64` (passed explicitly to `linear_q8_prepacked`, Q8 packing, `qi_flash_attn_8w_pack_f16*`, and `qi_gated_res_modnorm_pack_f16_d4096`) so `step 0`, cached steps `1..7`, and `prefix_cache=off` execute the exact same arithmetic kernels.

**Frozen `faf_image_bridge_opt14b` and `faf_image_bridge_opt10b` remain preserved untouched.**

---

## 2. Before / After Matrix (`repro_prefix_512.py`, 22 Cases, 8 Steps, Seed 42)

*(Full 22-case hashes in [`repro_prefix_512_opt14b.json`](../benchmarks/qwen-image-2.1/repro_prefix_512_opt14b.json) and [`repro_prefix_512_opt15.json`](../benchmarks/qwen-image-2.1/repro_prefix_512_opt15.json); raw failure dumps in [`opt15_verify_summary.json`](../benchmarks/qwen-image-2.1/opt15_verify_summary.json).)*

| Resolution | `I` | `P` | `M0 = P+I` | `opt14b` (`on` vs `off`) | `opt14b` `cos` / `max_abs` | `opt15` (`on` vs `off`) | `opt15` `on` & `off` == `opt14b off` |
|---|---:|---:|---:|---|---:|---|---|
| `64×64` | 16 | 33, 47 | 49, 63 | PASS | — | **PASS** | **Yes (exact)** |
| `64×64` | 16 | **48** | **64** | **FAIL** (Bug #2) | `0.999052 / 0.2006` | **PASS** | **Yes (exact)** |
| `64×64` | 16 | **49, 495** | 65, 511 | **FAIL** (Bug #2) | — | **PASS** | **Yes (exact)** |
| `64×64` | 16 | **496** | **512** | **FAIL** (Bug #1+#2) | `0.562281 / 2.885` | **PASS** | **Yes (exact)** |
| `256×256` | 256 | 33, 255 | 289, 511 | PASS | — | **PASS** | **Yes (exact)** |
| `256×256` | 256 | **256** | **512** | **FAIL** (Bug #1) | `0.734708 / 2.524` | **PASS** | **Yes (exact)** |
| `320×320` | 400 | 33, 111 | 433, 511 | PASS | — | **PASS** | **Yes (exact)** |
| `320×320` | 400 | **112** | **512** | **FAIL** (Bug #1) | `0.645326 / 1.881` | **PASS** | **Yes (exact)** |
| `320×320` | 400 | **113** | 513 | **FAIL** (Bug #1) | — | **PASS** | **Yes (exact)** |
| `352×352` | 484 | 27 | 511 | PASS | — | **PASS** | **Yes (exact)** |
| `352×352` | 484 | **28** | **512** | **FAIL** (Bug #1) | `0.559508 / 2.642` | **PASS** | **Yes (exact)** |
| `352×352` | 484 | **33** | 517 | **FAIL** (Bug #1) | `0.541560 / 3.692` | **PASS** | **Yes (exact)** |
| `352×352` | 484 | **63** | 547 | **FAIL** (Bug #1) | `0.597027 / 3.117` | **PASS** | **Yes (exact)** |
| `352×352` | 484 | **64** | 548 | **FAIL** (Bug #1) | — | **PASS** | **Yes (exact)** |
| `368×368` | 529 | 1, 33 | 530, 562 | PASS | — | **PASS** | **Yes (exact)** |
| `384×384` | 576 | 33, 64 | 609, 640 | PASS | — | **PASS** | **Yes (exact)** |

- **`opt14b`: `total_fails = 11 / 22`.**
- **`opt15`: `total_fails = 0 / 22`**, and **`all_22_opt15_eq_opt14b_off = True`** (`final_lat_f32` and `rgba_u8` SHA-256 identical on both `on` and `off` against frozen `opt14b` uncached ground truth).

---

## 3. Four Independent Verification Verdicts (`faf_image_bridge_opt15`)

- **Binary SHA-256:** `de20a327f95a042fa9902f684a1fdd5bb9874214c79c4df20448981ebf3b4072` (**1,184 kernels, 0 spills: `linear_wmma 118..251`, `moe_experts 58..171`, `other 4..256`**).

1. **Repeatability:** PASS — `--verify-det` returned `latent_bit_identical=TRUE` on `64×64 P=48`, `352×352 P=63`, and `1024×1024 P=63`. `prefix_cache=on` ≡ `--no-prefix-cache` on `22/22` threshold-crossing cases (`64..384`) and `5/5` `1024×1024` cases (`p33, p48, p63, p64, p65`).
2. **Numerical Accuracy:** PASS — Zero kernel edits; exact `bf16x2`, `exp2f`, and FP32 RMSNorm reduction order preserved (`AGENTS.md §4.8`). Unfused Q/K/V + RoPE (`I < 512`) and fused HKVD Q/K/V + RoPE (`P + I >= 512` uncached) match byte-for-byte across all 22 boundary cases.
3. **Optimisation Invariance:** PASS — **100.000% byte-identical** to both frozen `opt14b` and frozen `opt10b` across all 7 of 7 `1024×1024` visual cases (`cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, `rgba_u8.bin`, `png_lossless=True` with `zlib-ng level=1`); `1024×1024` `p33..p65` `on` and `off` byte-identical to `opt14b`.
4. **Model Fidelity (`opt15` vs Official Upstream BF16):** PASS — automatically identical to `opt14b` / `opt10b` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`) by exact byte equality.

---

## 4. Next Step

Proceed directly to **Phase 2 ([`IP-003`](../b-implementation_plans/IP-003-persistent-image-worker.md))** using `faf_image_bridge_opt15` as the corrected reference binary.
