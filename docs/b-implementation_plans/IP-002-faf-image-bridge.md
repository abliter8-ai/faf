# IP-002 — Clean-Room `faf_image_bridge` (Qwen-Image 2.1 Turbo, `gfx1151`)

> **Status:** Approved by David (2026-12-31) — Phase 1 standalone build designed for Phase 2 `faf-server` + `GpuArbiter` integration.
> **Branch:** `feat/qwen-image-2.1` (off `upstream/main` @ `83093ab`).
> **Phase 0 Evidence:** `CR-001` (pending final 112-prompt `dit_eval` append; 90-image visual matrix + 18-prompt DiT cosine complete).
> - Native `Qwen3-VL-8B` INT8 (`8.8 GB`): `DiT med_cos = 1.0000`, `relL2 = 0.0078`, `7/8` exact typography/Irish/CJK/Cyrillic (matching BF16).
> - Qwen4 `r1_all` 7-tap 4-stream bridge (`~0.2 GiB`): `10/10` non-text scenes pass, `2/8` exact text (`-62.5 pp`, fails 15 pp typography stop gate). Kept as optional experimental frontend only.

---

## 1. Architecture (Clean-Room AGPL-3.0, C++20/HIP)

Zero external inference-engine code copied (`diffusers`, `ComfyUI`, `stable-diffusion.cpp` used only as mathematical/spec references). Reuses existing `faf` primitives:
- `formats/faf.hpp`, `formats/q8.hpp`, `formats/safetensors.hpp`, `runtime/faf_loader.hpp`
- `kernels/linear_q8.hpp`, `kernels/linear_wmma.hpp` (`linear_q8_wmma_packed` strip-expand FP16 4×4 WMMA!)
- `kernels/norm.hpp` (`rmsnorm_zc`, `rmsnorm_standard`), `kernels/swiglu.hpp`
- `serve/tokenizer.hpp` (Qwen3-VL `tokenizer.json` byte-level BPE)
- `third_party/stb/stb_image_write.h` (already vendored per `THIRD_PARTY.md`, zero new deps)

### Integration-Ready Interfaces (Phase 2 `faf-server` + `GpuArbiter`)
- `struct ConditioningTensor`: `{ DeviceBuffer<uint16_t> bf16; int64_t rows, cols; std::vector<uint8_t> valid_mask; std::vector<int64_t> img_slots; }`
- `struct ConditioningFrontend`: virtual interface supporting:
  1. **Primary (`R4-Q8`):** `Qwen3VlTextModel` (`qwen3vl_text.faf`, `Q8_G64`, `~7.7 GiB`, supports resident OR `--on-demand-encoder` load/unload).
  2. **Optional Experimental (`R1-all`):** `LinearBridgeFrontend` (pack-fingerprinted matmul consuming resident Qwen4 7-tap states).
- `struct ImageJob`: `{ prompt, width, height, steps, seed, mu, cancel_flag, yield_cb }` — invokes `yield_cb(step)` at each of the 8 Turbo denoiser step boundaries so `GpuArbiter` can interleave chat decode in Phase 2.

---

## 2. `.faf` v7 Pack Schemas (Produced by `tools/convert_qwen_image`)

| Pack File | Contents | Encoding | Est. Size |
|---|---|---|---:|
| **`qwen3vl_text.faf`** | 36 GQA text layers (`d=4096, q=32, kv=8, hd=128, inter=12288`) + `embed_tokens` (`151936×4096`); drops unused `visual.*`, `lm_head`, and final RMSNorm | `Q8_G64` linears, `BF16` embed, `F32` norms | `~7.7 GiB` |
| **`qwen_image_turbo_dit.faf`** | 32 single-stream blocks (`297` tensors, `d=4096, heads=32, hd=128, inter=12288, in/out=64`) | `Q8_G64` block/mod/time/out linears, `BF16` `img_in`/`txt_in`, `F32` norms | `~7.4 GiB` |
| **`qwen_image_vae_dec.faf`** | 64-ch RGBA VAE decoder (`decoder.*` + `conv2`, pure 2D Conv + Norm + SiLU + Upsample + 1 mid-attn) | `BF16` conv/proj weights, `F32` norms/biases | `~0.4 GiB` |

Total static footprint on Strix Halo (`gfx1151`, 128 GB UMA):
- **Resident encoder:** `~15.5 GiB` (+ ~1–2 GiB scratch at `1024×1024`).
- **On-demand encoder (`--on-demand-encoder`):** `~7.8 GiB` idle (encoder freed before DiT sampling).

---

## 3. Clean-Room Source Files

- `tools/convert_qwen_image.cpp` — C++20 `.faf` converter (`dit`, `vae`, `qwen3vl` subcommands).
- `kernels/qwen_image21.hpp` / `kernels/qwen_image21.hip` — `gelu_tanh`, `timestep_embed_256`, `modulated_rmsnorm`, `gated_residual`, `rope_3axis_qk_norm`, `block_causal_attn_bf16` (with prefix KV caching), `vae_rmsnorm_2d_silu`, `vae_conv2d_bf16`, `vae_upsample2x`, `vae_mid_attn`, `qwen3vl_rope_1d_qk_norm`, `qwen3vl_causal_gqa_bf16`.
- `runtime/qwen3vl_text.hpp` / `.cpp` — `Qwen3VlTextModel` (`pre-final-RMSNorm`, exact T2I template, strips system turn).
- `runtime/qwen_image21.hpp` / `.cpp` — `QwenImage21Dit` (32 blocks, prefix KV cache, FlowMatch Euler 8-step scheduler).
- `runtime/qwen_image21_vae.hpp` / `.cpp` — `QwenImage21VaeDecoder` (64-ch → 4-ch RGBA `[H, W, 4]`, PNG export via `stb_image_write.h`).
- `tools/faf_image_bridge.cpp` — standalone CLI + minimal HTTP `/v1/images/generations` server + parity dump/replay mode.

---

## 4. Verification & Parity Gates (Before Phase 2)

1. `tools/audit_kernels.py --max-spills 0` on every new kernel.
2. **Qwen3-VL-8B parity:** `qwen3vl_text.faf` hidden states vs `ruin-ultra` `qwen3vl_bf16` (`cos ≥ 0.998`, `relL2 ≤ 0.05` on held-out sample prompts).
3. **DiT parity:** Step 0 velocity & final latent vs `ruin-ultra` `turbo-bare-Q8_0` under identical conditioning & initial noise (`cos ≥ 0.995`).
4. **End-to-end RGBA PNG visual check** on `count_00`, `faces_00`, `irish_00` (`"Dún Laoghaire"`), `typography_00` (`"QUIET COVE HARBOR"`), `multilingual_00` (`"静かな茶屋"`), `long_01`.
5. **Determinism:** Two identical runs produce bit-identical latent & PNG SHA-256.
6. **Zero chat impact:** `faf_image_bridge` touches zero files in `runtime/qwen4*.cpp`, `runtime/mistral5.cpp`, or `serve/engine.cpp`.
