# CR-001 — Qwen-Image 2.1 Phase 0 Conditioning A/B Evaluation

> **Branch:** `feat/qwen-image-2.1` (off `upstream/main` @ `83093ab`)
> **Related IP:** [`IP-001`](../b-implementation_plans/IP-001-qwen-image-2.1.md) · **Follow-up:** [`IP-002`](../b-implementation_plans/IP-002-faf-image-bridge.md)
> **Hosts:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, `Qwen4-35B-A3B` `.faf` `P02_SweetSpot`, `source_fingerprint = 7403bf0680f2a0d0`, `prebuilt_fingerprint = 4f33d9afa1e362bb`) and `ruin-ultra` (RTX 5060 Ti 16 GiB + RTX 5070 Ti 16 GiB, `qwen-image-2.1-turbo-bare-Q8_0.gguf` `loras: []`, `qwen3vl_8b_bf16.safetensors`, `qwen3vl_8b_int8_convrot.safetensors`, `qwen_image_2.1_vae_bf16.safetensors`).

---

## 1. Determinism & Alignment Checks

- **Qwen4 `.faf` read-only tap export (`export_qwen4_cond`, `224` prompts, `661.9 MiB`):** `verify_det: argmax=248068 vs 248068, all_taps_exact=TRUE` (`31s`).
- **Native `Qwen3-VL-8B` BF16 & INT8 (`layer_norm_hidden_state=False`):** `det_max_abs_diff = 0` on both (`50s` / `56s`).
- **Frozen Turbo DiT replay check (`heldout_count_00`):** `max_latent_diff = 0`.
- **UTF-8 byte-span alignment (`Qwen4 248k → Qwen3-VL 151k`):** `98.6%–100.0%` exact 1:1 on English/Irish/unseen brands; `92.6%` exact (`100.0%` covered) on multilingual.
- **Scale mismatch discovered & fixed:** Qwen4 raw 4-stream RMS grows `23.7×` from `L7.out` (`0.084`) to `L38.out` (`1.988`). Per-tap RMS normalization was applied strictly using `calib` stats before ridge fitting (`calib`: `112` prompts, `3,748` tokens; `heldout`: `112` prompts, `3,745` tokens).

---

## 2. Full 112-Prompt Held-Out Results

| Arm | Representation vs BF16 (`cos / R² / relL2`) | DiT Update `med / mean / p10` cos | DiT `s0 / s3 / s6` cos | DiT `mean relL2` | Exact Quoted Text (`8` prompts) |
|---|---|---|---|---:|---|
| **`native_int8`** (`8.8 GB`) | **`0.9990 / 0.9976 / 0.0377`** | **`1.0000 / 1.0000 / 0.9999`** | **`0.9999 / 1.0000 / 1.0000`** | **`0.0071`** | **7/8 exact** (`8/8` usable; beat BF16 on `ВОКЗАЛ`) |
| `r1_mixed` (`L8/16/39 attn_in`) | `0.8379 / 0.6102 / 0.4782` | `0.9996 / 0.9867 / 0.9574` | `0.9730 / 0.9997 / 0.9999` | `0.0986` | `1/8` exact (`-75.0 pp`) |
| `r1_4stream` (`L7/15/38 out`) | `0.8517 / 0.6351 / 0.4563` | `0.9997 / 0.9884 / 0.9648` | `0.9764 / 0.9997 / 1.0000` | `0.0909` | — (not rendered) |
| **`r1_all` (all 7 taps norm'd)** | **`0.8547 / 0.6434 / 0.4507`** | **`0.9997 / 0.9896 / 0.9688`** | **`0.9792 / 0.9998 / 1.0000`** | **`0.0868`** | `2/8` exact (`-62.5 pp`) |
| `r1_4stream_lex` (+ token resid) | `0.8564 / 0.6481 / 0.4474` | `0.9997 / 0.9888 / 0.9669` | `0.9795 / 0.9997 / 1.0000` | `0.0892` | `2/8` exact (regression on `product_00`) |
| `r2_seq_conn` (9.45M 2L Bi-Xfmr) | `0.8366 / 0.6091 / 0.4779` | `0.9996 / 0.9869 / 0.9613` | `0.9738 / 0.9997 / 0.9999` | `0.0974` | — (overfit on 112 calib prompts) |

Raw JSON: [`tools/qwen_image_phase0/dit_metrics_112.json`](../../tools/qwen_image_phase0/dit_metrics_112.json).

---

## 3. Visual Audit (`90` Rendered `1024×1024` 8-Step Turbo PNGs, 18 Held-Out Prompts × 5 Arms)

- **Non-text scenes (`count`, `faces`, `long`, `spatial`, `product`):** `r1_all` passed **`10/10`**, matching native BF16/INT8 visually — and following prompt details better on `long_01` (B&W hex tiles + centered bench) and `spatial_01` (exact 3 green books vs native's 4).
- **Typography, Irish fadas, unseen brands, CJK & Cyrillic (`8` prompts):**
  - `native_bf16`: **7/8 exact** (`ВОКЗАЛ` → `ВОКЗАА`).
  - `native_int8`: **7/8 exact** (`Tír na nÓg` → `Tíir na nóg`, bottom label clean; nailed `ВОКЗАЛ`).
  - `r1_mixed`: **1/8 exact** (only `KALDORIN`; garbled `Dáln Laoghaire`, `BAET COVE HABBOR`, `ABUMN CAMER`, `Taltir na hiOóed`, CJK, Cyrillic).
  - `r1_all`: **2/8 exact** (fixed **`Dún Laoghaire`** + `KALDORIN`; failed `GUIET`, `ATUMN`, `BYPHORG`, `Tirir na móc`, CJK, Cyrillic).
  - `r1_4stream_lex`: **2/8 exact** + severe geometry artifact on `product_00` (analog rangefinder became a brass disk).

---

## 4. Stop-Gate Decision & Phase 1 Direction

1. **Primary conditioning route = `R4-Q8` (native `Qwen3-VL-8B` quantized to `Q8_G64`, `~7.7 GiB` text-only `.faf`).** Passes every single gate (`DiT med_cos = 1.0000`, `relL2 = 0.0071`), supports full editing + RGBA later, and works identically across all `faf` LLMs with zero per-pack refits.
2. **Linear Qwen4 bridge (`r1_all`) fails the `15 pp` typography stop gate** (`-62.5 pp` exact quoted text), driven by Step-0 (`sigma = 1.0`, `cos = 0.9792`) divergence. Keep only as an **optional experimental mode** for tight-RAM text-free scene T2I.
3. **Proceed immediately to [`IP-002`](../b-implementation_plans/IP-002-faf-image-bridge.md)** — clean-room standalone C++20/HIP `faf_image_bridge` (`0` spills verified across all 23 kernels in `kernels/qwen_image21.hip`).
