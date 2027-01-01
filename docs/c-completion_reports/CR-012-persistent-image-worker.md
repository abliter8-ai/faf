# CR-012 — `faf_image_bridge_opt16b`: Persistent Image-Generation Worker (`IP-003`)

> **Branch:** `feat/qwen-image-2.1`
> **Host:** `ruin-strixhalo3` (AMD Strix Halo `gfx1151`, 40 CUs, 128 GB UMA, `power_dpm_force_performance_level=auto`)
> **Related:** [`IP-003`](../b-implementation_plans/IP-003-persistent-image-worker.md) · [`CR-011`](CR-011-prefix-cache-layout-fix.md) · [`CR-010`](CR-010-faf-image-bridge-opt14b-sub15s.md)
> **Evidence:** [`opt16b_worker_verify_bench.json`](../benchmarks/qwen-image-2.1/opt16b_worker_verify_bench.json) · [`opt16_worker_verify.json`](../benchmarks/qwen-image-2.1/opt16_worker_verify.json) · [`opt16_worker_bench.json`](../benchmarks/qwen-image-2.1/opt16_worker_bench.json) · [`BINARIES_SHA256SUMS`](../benchmarks/qwen-image-2.1/BINARIES_SHA256SUMS)
> **Private diagnostic archive (`ruin-ultra`, mode `0700`):** `/srv/vault/archive/qwen-image-2.1-20270101/` (matching binaries `opt16`/`opt16b`, object files, scripts, raw verification outputs, GPU core dumps, and SHA-256 manifests).

---

## 1. Summary

Implemented **`IP-003`** in **`faf_image_bridge_opt16b`** (`runtime/qwen_image21_vae.{hpp,cpp}`, `tools/faf_image_bridge.cpp`), keeping `QwenImage21Dit`, `QwenImage21VaeDecoder`, and `Tokenizer` resident across requests with **zero edits to `serve/engine.cpp`, `runtime/qwen4*.cpp`, or `runtime/mistral5.cpp`** and **zero new external dependencies**:

- **Transports (shared `PersistentWorker::generate` handler, single-threaded `poll()`):**
  - `--serve-jsonl`: flushed newline-delimited JSON on `stdin`/`stdout` (`generate`, `ping`, `stats`, `release_pool`, `shutdown`; emits `ready` and `idle_unload` events; all logs on `stderr`).
  - `--listen 127.0.0.1:PORT`: optional loopback-only HTTP server (`GET /healthz`, `POST /v1/images/generations` supporting `b64_json` and `path`, rejects non-loopback binds, survives malformed `400` requests).
- **Reusable `VaeFloatPool` (`--keep-vae-pool`, default on in persistent mode):**
  - Retains the **`2,619.0 MiB`** pool across cache hits (`vae_ms`: `1.07 s → 1.003–1.024 s` interactive).
  - **Safety invariant enforced:** explicitly calls `vae_->release_pool()` before constructing `Qwen3VlTextModel` on every cache miss so `VaeFloatPool` and `Qwen3-VL-8B` never overlap in GPU memory.
  - **Fixed in `opt16b` (caught by `opt16` 20-request leak audit):** `decode_rgba` executes `std::swap(pool.x_stage, ...)` across stages `0..3`, which rotated smaller stage buffers into the `585 MiB` `s3up` slot on calls 2–3 in `opt16` (`2,619 → 2,916 → 2,925 MiB`, `+306 MiB`). Canonicalizing `(x_stage <= x1 <= x0)` on entry when `keep_pool=true` locks pool size at **`2,619.0 MiB`** with **`0.000 MiB` drift across all 20 consecutive mixed requests**.
- **Configurable idle unloading (`--idle-unload-s <sec>`, default `0` = disabled):**
  - Smoke-tested at `--idle-unload-s 2`: freed **`11,708.0 MiB`** (`100,165.6 → 88,457.6 MiB`) and transparently reloaded (`dit 3,463 ms`, `vae 348 ms`) with exact PNG SHA-256 identity.
- **In-memory PNG helper:** Added `QwenImage21VaeDecoder::encode_png` (`zlib-ng level=1` default, lossless filter=0) reused by both `save_png` and HTTP `b64_json`.
- **JSON reuse:** Reuses existing `faf::json` from `libfaf_serve.a` plus a minimal self-contained RFC 4648 base64 encoder.

**Client-observed end-to-end latency (`1024×1024`, 8 steps, lossless `zlib-ng level=1` PNG):**
- **Paced interactive (`5 s` gap) cache hit:** **`14.941 s`** `[14.847..14.960]` (**`−4.152 s`** vs same-session one-shot `opt15` **`19.093 s`**; beats `15.0 s` target).
- **Paced interactive cache miss:** **`18.760 s`** `[18.660..18.810]` (on `18.7 s` target).
- **Sustained back-to-back burst (`0 s` gap):** **`15.487 s`** `[14.832..15.590]` repeated / **`15.549 s`** `[15.546..15.612]` changed seed / **`18.919 s`** `[18.918..19.022]` miss — slower solely due to APU sustained package power/thermal throttling (`sclk` dropped **`2,669 → 2,516 MHz`**, `−153 MHz`) without inter-image cool-down; `miss` immediately recovered to **`2,664–2,672 MHz`** after the `3.6 s` CPU encoder load pause.

---

## 2. Client-Observed Latency Benchmark (`opt16b` vs One-Shot `opt15`)

*(All runs `1024×1024`, 8 Turbo steps, `png_level=1` lossless `zlib-ng`, measured from client submit to response + PNG confirmed on disk; live `hwmon2` `freq1_input` / `temp1_input` sampled at `250 ms`.)*

| Configuration | Gap | `n` | Median | Range | Mean ± stdev | Active `sclk` / max temp |
|---|---:|---:|---:|---:|---:|---:|
| One-shot `opt15` hit | `0 s` | 3 | `19.093 s` | `[19.033..19.128]` | `19.085 ± 0.048 s` | `2,683–2,701 MHz / 97 °C` |
| Worker `opt16b` **paced hit (repeated)** | `5 s` | 5 | **`14.941 s`** | **`[14.847..14.960]`** | `14.915 ± 0.053 s` | `2,647–2,667 MHz / 96 °C` |
| Worker `opt16b` **paced miss (unseen)** | `5 s` | 3 | **`18.760 s`** | **`[18.660..18.810]`** | `18.743 ± 0.076 s` | `2,714 MHz / 94 °C` |
| Worker `opt16b` burst hit (repeated) | `0 s` | 5 | `15.487 s` | `[14.832..15.590]` | `15.296 ± 0.350 s` | `2,516–2,669 MHz / 97 °C` |
| Worker `opt16b` burst hit (changed seed) | `0 s` | 5 | `15.549 s` | `[15.546..15.612]` | `15.563 ± 0.028 s` | `2,513–2,526 MHz / 91 °C` |
| Worker `opt16b` burst miss (unseen) | `0 s` | 3 | `18.919 s` | `[18.918..19.022]` | `18.953 ± 0.060 s` | `2,664–2,672 MHz / 93 °C` |

- **Worker startup (`ready`):** **`4.01 s`** (`dit 3,310 ms`, `vae 337 ms`, `tok 177 ms`).
- **GPU residency (`strixhalo3`, `124 GiB` GTT, `~88.4 GiB` live chat occupied):**
  - Idle (DiT + VAE + Tokenizer): **`97,530.1 MiB`** (`+9.1 GiB` over live baseline).
  - Active steady (with retained `VaeFloatPool`): **`100,165.8 MiB`** (`pool = 2,619.0 MiB` locked; **`−306 MiB` vs superseded `opt16`**).
  - Unloaded (`--idle-unload-s 2`): **`88,457.6 MiB`** (`−11,708.0 MiB` freed).
  - Host RSS: **`340.9–341.5 MiB`** (`0.590 MiB` drift across 20 requests).

### Superseded Candidate (`opt16`, `48efe33e...`, preserved in vault)
- Passed all parity, 7/7 visual, HTTP, and idle-unload checks (`opt16_worker_verify.json`), and recorded `warmup_hit = 14.933 s`, `burst_hit_repeated = 15.590 s`, `burst_hit_changed_seed = 15.581 s`, `burst_miss_changed_prompt = 18.955 s` (`opt16_worker_bench.json`).
- Superseded solely for the `VaeFloatPool` slot-swap permutation (`2,619 → 2,925 MiB`, `+306 MiB`), resolved cleanly in `opt16b`.

---

## 3. Four Independent Verification Verdicts (`faf_image_bridge_opt16b`)

- **Binary SHA-256:** `c7f644c23c2519282c2424b17856cb293b523a3efa761f4c97858583bc2a160e` (**1,184 kernels, 0 spills: `linear_wmma 118..251`, `moe_experts 58..171`, `other 4..256`**).

1. **Repeatability & Residency:** PASS — Across 20 consecutive mixed-prompt/mixed-seed/mixed-res (`352`, `512`, `1024`) requests with misses and `prefix_cache=on/off`: **`pool_drift = 0.000 MiB`**, **`hip_drift = 0.000 MiB`**, **`rss_drift = 0.590 MiB`**. HTTP `400` survival and non-loopback bind rejection verified (`opt16_worker_verify.json` + `opt16b_worker_verify_bench.json`).
2. **Numerical Accuracy:** PASS — Zero kernel edits; exact `bf16x2`, `exp2f`, and FP32 RMSNorm reduction order preserved (`AGENTS.md §4.8`).
3. **Optimisation Invariance:** PASS — **100.000% byte-identical** (`cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, `rgba_u8.bin`, and lossless `zlib-ng level=1` PNG SHA-256) against one-shot `faf_image_bridge_opt15` on all 8 mixed-sequence cases (including `r1==r4==r7==r8` and `352×352` `on==off`), HTTP `b64_json`/`path`, idle-unload reload, and all 7 of 7 visual regression cases inside a single persistent worker session (and byte-identical to frozen `opt10b` on the 4 raw tensors).
4. **Model Fidelity (`opt16b` vs Official Upstream BF16):** PASS — automatically identical to `opt15` / `opt14b` / `opt10b` (`26.56 / 24.74 / 16.10 / 27.52 / 22.61 / 23.13 / 40.37 dB`, `alpha_mask_iou = 0.99915`) by exact byte equality.

---

## 4. Next Step

Complete the vault archive integrity pass on `ruin-ultra:/srv/vault/archive/qwen-image-2.1-20270101/` (sync `opt16`/`opt16b` artifacts and `CR-012`, create `by-cr/` index and `MANIFEST.md`, cross-verify SHA-256 manifests against `strixhalo3`).
