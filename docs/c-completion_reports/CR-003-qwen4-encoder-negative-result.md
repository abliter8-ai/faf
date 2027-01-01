# CR-003 — Track 2 Parked: Qwen4-35B-A3B → Qwen3-VL-8B Conditioning Adapter Negative Result

> **Status:** **PARKED (Negative Result).** Retaining native `Qwen3-VL-8B` as the production encoder with opt-in persistent lossless BF16 prompt-conditioning caching (`opt6c`).
> **Branch:** `feat/qwen-image-2.1`
> **Related:** [`CR-001`](CR-001-qwen-image-2.1-phase0.md) · [`CR-002`](CR-002-faf-image-bridge-opt6b.md)
> **Evidence:** [`qwen4_1200_report.json`](../benchmarks/qwen-image-2.1/qwen4_1200_report.json) · [`unseen_strings_eval.jsonl`](../../tools/qwen_image_phase0/unseen_strings_eval.jsonl)

---

## 1. Experiment Setup & Controls

- **Source model:** `Qwen4-35B-A3B-faf` (`strixhalo3`, `layers=40, d=2048, H=4, r=256, vocab=248320`, `ngram_in_ram=off, cache_rows=65536, capacity=2048`).
- **Read-only probe non-interference verified (`export_qwen4_cond --verify-det`):**
  `unprobed_argmax=248068, probed_argmax=248068/248068, logits_bit_identical=TRUE, all_taps_exact=TRUE` across all 3 exports (`probe_vis_27`, `prompts_1200`, `unseen_strings_eval`).
- **Target model:** Native `Qwen3-VL-8B` BF16 (`qwen3vl_8b_bf16.safetensors`, SHA-256 `68bdc82bc1b66851162ae656225e7e2068166b603db19bd5d5a3b90eb12669a9`, `layer_norm_hidden_state=False`, pre-final-RMSNorm).
- **13 captured taps:** `embed_streams`, `L0.out`, `L2.out`, `L4.out`, `L7.out`, `L8.attn_in`, `L15.out`, `L16.attn_in`, `L24.attn_in`, `L32.attn_in`, `L38.out`, `L39.attn_in`, `final_mixed`.
- **Splits:** `1,000` train prompts subdivided into `900` fit / `100` dev (architecture selected strictly on dev post-frozen-`txt_in` `R²`); `200` held-out prompts untouched until selection; plus an **independent 60-prompt strictly disjoint `UNSEEN-60` set** (`0` exact or diacritic-stripped overlap against all `453` quoted strings in `prompts_1200.jsonl` and `probe_vis_27.jsonl`).
- **Evaluation spaces:** Both raw `[kept, 4096]` space and post-frozen-DiT-`txt_in` (`ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer`, extracted from `turbo_dit_bf16.safetensors`).
- **UTF-8 byte-span alignment (`Qwen4 248k → Qwen3-VL 151k`):** `1.0000` exact 1:1 on English/spatial/anatomy/photorealism/composition/transparency; `0.9996` English typo; `0.9963` Irish; `0.9927` brands; `0.9547` EU diacritics; `0.9378` CJK/Cyrillic (`1.0000` covered across every category).

---

## 2. Architecture Sweep (`100` Dev Prompts)

| Feature Set | Dim | Raw `cos / R² / relL2` | Post-`txt_in` `cos / R² / relL2` | Minimal Pairs `ti_cos / ratio` |
|---|---:|---|---|---|
| `helgard_mean4_8_16_39` (arithmetic mean of 4 streams) | `6,144` | `0.9652 / 0.8960 / 0.2173` | `0.9944 / 0.9968 / 0.0895` | `0.423 / 4.41` |
| **`learned_mix_8_16_39`** (`faf` learned mix) | `6,144` | `0.9761 / 0.9270 / 0.1710` | **`0.9968 / 0.9990 / 0.0596`** | `0.429 / 2.50` |
| `raw4streams_8_16_39` (4 streams retained) | `24,576` | `0.9780 / 0.9333 / 0.1601` | `0.9971 / 0.9983 / 0.0550` | `0.411 / 3.04` |
| `residual_mlp(learned_mix_8_16_39)` (`234.98 MB`, ep 20) | `6,144` | `0.9763 / 0.9277 / —` | **`0.9972 / 0.9994 / —`** | `0.418 / 2.16` |

---

## 3. Decisive Negative Result: In-Distribution Held-Out vs Strictly Disjoint `UNSEEN-60`

Auditing `prompts_1200.jsonl` revealed `46` unique quoted strings overlapped between train and held-out (`61 / 122` quoted held-out prompts reused strings from fit/dev, including all `52` Irish/EU/CJK/Cyrillic prompts), and both `seen_quote` and `unseen_quote` subsets shared the same prompt-template phrasing as `fit`.

| Model | `Held-Out 200` Raw `R² / cos / relL2` | `Held-Out 200` `txt_in` `R² / cos / relL2` | **`UNSEEN-60` Raw `R² / cos / relL2`** | **`UNSEEN-60` `txt_in` `R² / cos / relL2`** |
|---|---|---|---|---|
| `ridge(helgard_mean4_8_16_39)` | `0.8951 / 0.9656 / 0.2168` | `0.9964 / 0.9949 / 0.0871` | `0.5466 / 0.8190 / 0.5328` | `0.9543 / 0.9710 / 0.2576` |
| `ridge(learned_mix_8_16_39)` | `0.9263 / 0.9767 / 0.1704` | `0.9991 / 0.9971 / 0.0584` | `0.5256 / 0.8093 / 0.5504` | `0.9589 / 0.9753 / 0.2251` |
| `ridge(raw4streams_8_16_39)` | `0.9320 / 0.9783 / 0.1603` | `0.9984 / 0.9974 / 0.0541` | `0.5562 / 0.8234 / 0.5297` | `0.9604 / 0.9770 / 0.2140` |
| **`residual_mlp(learned_mix_8_16_39)`** | `0.9269 / 0.9769 / 0.1709` | `0.9995 / 0.9975 / 0.0513` | **`0.5286 / 0.8106 / 0.5486`** | **`0.9732 / 0.9758 / 0.2126`** |

### Per-Category `UNSEEN-60` Collapse (Winner `residual_mlp`)
| Category | Raw `R² / cos / relL2` | Post-`txt_in` `R² / cos / relL2` |
|---|---|---|
| `unseen_irish` | `0.4850 / 0.7920 / 0.5762` | `0.9585 / 0.9732 / 0.2255` |
| `unseen_eu_diacritics` | `0.4959 / 0.7889 / 0.5651` | `0.9704 / 0.9725 / 0.2296` |
| `unseen_codes_numbers` | `0.5393 / 0.8329 / 0.5302` | `0.9748 / 0.9793 / 0.2022` |
| `unseen_en_typo` | `0.5438 / 0.8214 / 0.5364` | `0.9803 / 0.9782 / 0.1974` |
| `unseen_cjk_cyrillic` | `0.5547 / 0.8185 / 0.5344` | `0.9825 / 0.9760 / 0.2077` |

### Minimal Contrast Pairs (Winner `residual_mlp`, mean `raw_cos=0.353, ti_cos=0.418, ratio=2.16`)
Critical semantic distinctions failed to survive translation:
- `direction` (`"left"` vs `"right"`): **`ti_cos = -0.435`** (inverted, norm ratio `4.21×`)
- `relation`: **`ti_cos = -0.033`** (orthogonal/inverted)
- `cyrillic`: **`ti_cos = 0.001`**
- `irish_fada` (`"Dún Laoghaire"` vs `"Dun Laoghaire"`): **`ti_cos = 0.102`**
- `count` (`"two apples"` vs `"three apples"`): **`ti_cos = 0.248`**
- `cjk_char`: **`ti_cos = 0.320`**
- Preserved pairs: `color` (`0.998`), `eu_diacritic` (`0.997`), `negation` (`0.999`), `typo_order` (`0.980`).

---

## 4. Decision

**Park Track 2.** Token-wise linear and compact residual-MLP adapters (`235 MB`) fitted on `900` prompts severely overfit template/string structure (`RAW R²` drops `0.927 → 0.529`, post-`txt_in relL2` jumps `4.1×` from `0.051 → 0.213`) and invert or collapse spatial, counting, and diacritic contrasts.

**Production route:** Retain native `Qwen3-VL-8B` (`qwen3vl_text.faf`, `--on-demand-encoder`, zero resident overhead when idle) paired with **opt-in persistent lossless BF16 prompt-conditioning caching** (`faf_image_bridge_opt6c`), skipping both encoder load (`3.5 s`, `+8.33 GB` transient peak) and forward pass (`0.17–0.29 s`) on unchanged prompts across seed sweeps.
