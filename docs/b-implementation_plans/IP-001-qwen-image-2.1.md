# IP-001 — Native Qwen-Image 2.1 Investigation & Phased Plan for `faf`

> **Status:** Approved for Phase 0 (A/B investigation) on `feat/qwen-image-2.1`.
> **Target:** `abliter8-ai/faf` (AMD Strix Halo `gfx1151`, 128 GB UMA, AGPL-3.0, clean-room C++20/HIP).
> **Decisions (2026-12-31):**
> 1. Both GPUs on `ruin-ultra` (RTX 5060 Ti 16 GiB + RTX 5070 Ti 16 GiB) available for Phase 0 A/B testing.
> 2. Flexible between resident-Qwen bridge vs. quantized/on-demand native `Qwen3-VL-8B` — let evidence decide.
> 3. Turbo baseline (`qwen-image-2.1-turbo-bare-Q8_0.gguf`, verified unmodified `loras: []`) approved for Phase 0.
> 4. Phase 1 starts as a standalone companion binary (`faf_image_bridge`), designed for clean promotion into `faf-server` + `GpuArbiter`.
> 5. Conditioning stays isolated from `-ablit` refusal directions by default (prompt writer controls behavior).
> 6. Fresh branch `feat/qwen-image-2.1` off `upstream/main` (`83093ab`), leaving `pr/qwen35moe-3-tts-omni` clean.

---

## 1. Live Grounding (Fleet & Repo Facts)

- **Existing `.faf` Qwen4 packs:**
  - `ruin-strixhalo` & `ruin-strixhalo2`: `ThinkingCap-Qwen4-35B-A3B` (`weights_speedy.faf`, `24.24 GiB`, `.faf` v6, `calib_sha256_16 = 4f9580524d022813`). Both currently serve live production `faf-server` + `basalt` slots (`~12–18 GiB` RAM free).
  - `ruin-strixhalo3`: `Qwen4-35B-A3B-faf` (`weights.faf`, `24.0 GiB`, `P02_SweetSpot`, Dec 18) with `~34 GiB` RAM free and prebuilt `libfaf_*.a` libraries in `/home/abliter8/faf/fastasfuck-300/build/prod/` + `ghcr.io/cheblan/fastasfuck-ci-runner:builder` podman image.
- **Zero-change read-only probing:** `runtime/qwen4moe.cpp` already exposes `Qwen4MoeProbe` emitting `embed_streams`, `L<i>.attn_in`, `L<i>.moe`, `L<i>.out` (4 raw residual streams), and `final_mixed` with zero arithmetic changes.
- **Phase 0 test bench on `ruin-ultra`:**
  - `qwen3vl_8b_bf16.safetensors` (`17G`) and `qwen3vl_8b_int8_convrot.safetensors` (`8.8G`).
  - `qwen_image_2.1_vae_bf16.safetensors` (`645M`).
  - `qwen-image-2.1-turbo-bare-Q8_0.gguf` (`loras: []`, `merged_tensors: 0`, 297 tensors).
  - `/home/davidwallace/comfyui-qwen` (`comfy.text_encoders.qwen_image21`, `comfy.ldm.qwen_image21`, `ComfyUI-GGUF`) used strictly offline as a Phase 0 measurement harness (clean-room rule: zero code ported into `faf`).
  - `Qwen/Qwen4-35B-A3B` BF16 source staged at `/srv/vault/model-archive/staging/Qwen__Qwen4-35B-A3B/`.

---

## 2. Conditioning Routes Under Evaluation

| Route | Mechanism | Extra Static RAM (above Qwen4 `24.2 GiB` + DiT `~7.1–14.2 GiB` + VAE `0.7 GiB`) | Exact Typography | Editing | Works Across All `faf` LLMs |
|---|---|---:|---|---|---|
| **R1** | Linear/ridge bridge (`L8/L16/L39` `attn_in` or 4-stream `out`) | `~0.1 GiB` | Weak in prior art | No | No (per `.faf` pack) |
| **R2** | R1 + lexical residual / compact bidirectional seq connector | `~0.1–0.6 GiB` | Medium–High | Needs vision connector | No (per `.faf` pack) |
| **R3** | DiT-distilled adapter (frozen Qwen4 + frozen DiT) | `~0.1–0.6 GiB` | Medium–High | Needs vision training | No (per pack + DiT) |
| **R4** | Native `Qwen3-VL-8B` (on-demand or INT8/Q4 resident) | `0 GiB` idle / `+6.3–8.8 GiB` resident | Exact | Full native + RGBA | Yes |
| **R5** | Smaller standalone VLM encoder + adapter | `~1–4 GiB` | Weak–Medium | Yes | Yes |
| **R6** | Prompt-rewriter only (orthogonal) | Same as R4 | Exact w/ R4 | Full w/ R4 | Yes |

---

## 3. Phase 0 — Zero-HIP-Kernel Decisive A/B Experiment

1. Build standalone read-only `export_qwen4_cond` wrapping `Qwen4MoeProbe` (zero changes to `runtime/qwen4moe.cpp`). Verify `P1–P6` unaffected.
2. Author 240-prompt suite (`120` calibration + `120` concept/byte-level held-out: short, long, faces, products, diagrams, counts, spatial, quoted typography, unseen brands, Irish names, EN/GA/ZH/RU).
3. Export `Qwen4-35B-A3B` `.faf` activations (`attn_in` `{8,16,39}`, raw 4-stream `L{7,15,38}.out`, `final_mixed`) on `strixhalo3` (`gfx1151`).
4. On `ruin-ultra`, run:
   - **Arm 1:** Native-live `Qwen3-VL-8B` BF16 (control).
   - **Arm 2:** Native-replay saved `Qwen3-VL-8B` BF16 (harness check).
   - **Arm 3:** Native `Qwen3-VL-8B` INT8 (`int8_convrot`).
   - **Arm 4:** Bridge R1-mixed (`L8/L16/L39` `attn_in` → ridge, UTF-8 byte-span aligned).
   - **Arm 5:** Bridge R1-4stream (`L7/L15/L38` raw 4-stream → ridge).
   - **Arm 6 (conditional):** Bridge R2/R3 if Arms 4–5 show partial promise without catastrophic collapse.
5. Evaluate representation metrics (cos, R², per-category RMSE), **matched-state DiT-update cosine** (median `≥ 0.98`, tail `≥ 0.95`), and **4-seed rendered images** (typography, counts, spatial, Irish/multilingual, blind pairwise).
6. Report findings in `docs/c-completion_reports/CR-001-qwen-image-2.1-phase0.md` and propose Phase 1 native C++20/HIP architecture (`faf_image_bridge` → `faf-server` + `GpuArbiter`).

---

## 4. Phase 1+ (Gated on Phase 0 Report)

Clean-room C++20/HIP (`gfx1151`, `0` spills, Wave32, `dlc` MALL policy, LDS padding, AGPL-3.0):
- `.faf` converter for DiT + 64-ch RGBA VAE + winning conditioning frontend.
- 32-block single-stream 7B DiT, block-causal attention + prefix KV reuse, 3-axis RoPE `(16,56,56)`, 8-step FlowMatch Euler, 64-ch RGBA VAE decoder, PNG export via already-vendored `stb_image_write.h`.
- Bring-up in standalone `faf_image_bridge` designed around a clean `ConditioningTensor` + `ImageJob` interface for promotion into `faf-server` + `GpuArbiter`.
- Separate subsequent milestones: 40-step full 2.1, RGBA alpha validation, reference-image editing, `Qwen3.8-Flash-Next` / `Mistral 5` support.
