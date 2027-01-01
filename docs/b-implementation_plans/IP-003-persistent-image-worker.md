# IP-003 — Persistent Image-Generation Worker (`faf_image_bridge`)

> **Status:** Approved & Implemented (`faf_image_bridge_opt16b`, [`CR-012`](../c-completion_reports/CR-012-persistent-image-worker.md)).
> **Branch:** `feat/qwen-image-2.1`
> **Prerequisite:** `opt15` ([`CR-011`](../c-completion_reports/CR-011-prefix-cache-layout-fix.md), commit `2790acb`).
> **Goal:** Eliminate **`~3.6–3.7 s`** of per-invocation model load, `Panel16` repack, VAE weight pack, tokenizer parse, and pool allocation overhead by keeping `QwenImage21Dit`, `QwenImage21VaeDecoder`, and `Tokenizer` resident across requests.

---

## 1. Problem & Measured Load Overhead (`opt13` / `opt14`)

Per-invocation CLI execution currently pays the following fixed cost on **every** image, even on a prompt-conditioning cache hit:

| Phase | Measured cost (`opt13`/`opt14`) | Eliminated by persistent worker? |
|---|---:|---|
| Process / container / HIP runtime init | `~0.44 s` (`wall_s − proc_total_s`) | Yes |
| `QwenImage21Dit` load + in-place Q8 `Panel16` repack | `~3.28–3.31 s` | Yes |
| `QwenImage21VaeDecoder` load + `w3x3`/`w1x1` GPU pack | `~0.32–0.37 s` | Yes |
| `tokenizer.json` parse (11.4 MB) | `~0.08 s` | Yes (cache misses benefit too) |
| `VaeFloatPool` `hipMalloc`/`hipFree` (`2.58 GiB`) | `~0.025 s` | Optional (retain on hit; free on miss before Qwen3-VL load) |
| **Total removable overhead** | **`~4.1–4.2 s`** | **Cache hit: `~19.2 s → ~15.0 s` end-to-end wall** |

Cache-miss requests keep **on-demand Qwen3-VL-8B** (`~3.47 s` load + `~0.18 s` fwd, immediately unloaded after writing lossless BF16 `.qic`), dropping miss wall latency from **`~23.1 s → ~18.7 s`**.

---

## 2. Memory Budget (`strixhalo3`, `124 GiB` GTT, `88.4 GiB` Live Chat Occupied)

Measured baseline residency from `opt14_profile.json` (`start_hip_used = 88,369.3 MiB`):

| State | Worker Delta | Total `hip_used` (est.) | Headroom vs `124 GiB` (`126,976 MiB`) |
|---|---:|---:|---:|
| Idle (DiT + VAE weights + Tokenizer) | `+~8.6 GiB` (`+8.15` DiT, `+0.45` VAE) | **`~97.0 GiB`** | `~27.0 GiB` |
| Active decode (pooled `VaeFloatPool` retained) | `+~2.58 GiB` | **`~99.6 GiB`** | `~24.4 GiB` |
| Peak cache miss (`Qwen3-VL-8B` loaded on demand, pool released first) | `+~8.33 GiB` over idle | **`~105.3 GiB`** | `~18.7 GiB` |

Host RSS stays **`~280–310 MiB`** (`+~11 MiB` tokenizer).

*Safety invariant:* Before loading `Qwen3-VL-8B` on a cache miss, explicitly release the retained `VaeFloatPool` (if enabled) so peak GPU residency never stacks `VaeFloatPool` + `Qwen3-VL-8B` simultaneously (`~105.3 GiB` vs `~107.9 GiB`).

---

## 3. Architecture (Clean-Room, Zero Chat-Engine Edits)

Zero modifications to `serve/engine.cpp`, `runtime/qwen4*.cpp`, or `runtime/mistral5.cpp`. Reuse existing `faf_image_bridge` runtime classes (`QwenImage21Dit`, `QwenImage21VaeDecoder`, `Qwen3VlTextModel`, `Tokenizer`, `cond_cache`):

1. **JSONL stdio worker (`--serve-jsonl`):**
   - Startup loads `QwenImage21Dit` (with lossless in-place `Panel16` repack once), `QwenImage21VaeDecoder` (with `pack_w3x3`/`pack_w1x1` once), `Tokenizer` (once), and creates a persistent `hipStream_t`.
   - Emits `{"event":"ready","dit_load_ms":...,"vae_load_ms":...,"tok_load_ms":...,"hip_used_mb":...}\n` (flushed).
   - Reads one JSON request per line on `stdin`, processes serially on the resident stream (zero GPU race conditions), emits one JSON response per line on `stdout` (flushed):
     - Commands: `generate` (default), `ping`, `stats`, `release_pool`, `shutdown`.
     - Fields: `id`, `prompt`, `out`, `res` (default `1024`), `steps` (default `8`), `seed`, `mu`, `prefix_cache`, `png_level` (default `1`), optional `cond_bin`/`cond_rows`/`noise_bin`/`dump_*` for regression parity.
     - Response: `ok`, `id`, `out`, `cond_cache_status`, `cond_cache_key`, `cond_cache_ms`, `enc_load_ms`, `enc_fwd_ms`, `dit_ms`, `vae_ms`, `png_ms`, `total_ms`, `hip_used_mb`, `rss_mb`, `error`.
   - Handles `SIGTERM`/`SIGINT` cleanly (finish in-flight image, drain stream, exit `0`).
2. **Optional loopback HTTP endpoint (`--listen 127.0.0.1:PORT`, single-threaded queue):**
   - `GET /healthz` → `{"status":"ok","hip_used_mb":...,"requests":...}`
   - `POST /v1/images/generations` → accepts OpenAI-shaped JSON (`prompt`, `size`, `seed`, `steps`, `response_format`: `b64_json` or `path`, `png_level`), executes through the exact same `generate` handler as JSONL.
   - Kept behind `--listen` so stdio JSONL stays dependency-free and minimal.
3. **Reusable `VaeFloatPool` ownership:**
   - Move `VaeFloatPool` to an optional member (`std::unique_ptr<VaeFloatPool>` or `keep_pool` parameter on `decode_rgba` + `release_pool()` method) so single-shot CLI behavior is unchanged and persistent worker avoids `~25 ms` `hipMalloc`/`hipFree` churn on cache hits.
4. **Cross-request state hygiene:**
   - `QwenImage21Dit`: `forward_velocity` already keys `pos3_` cache on `(last_rope_P_, last_rope_lh_, last_rope_lw_)` and overwrites `cache_k_`/`cache_v_` on `step 0` (`fill_prefix_cache=true`). Audit and add an explicit unit check verifying no stale values survive when `P`, `res`, or `prefix_cache` changes between requests.
   - `QwenImage21VaeDecoder`: `decode_rgba` overwrites every valid element of `pool` buffers before read; `release_pool()` frees cleanly before on-demand encoder load.
   - Zero `std::mt19937_64` shared state (seeded fresh per request from `job.seed`).
5. **Future Stage B (out of scope here):**
   - Integrating image scheduling directly into `faf-server` via `GpuArbiter` using `ImageJob::yield_cb(step, total)` for step-boundary interleaving with chat decode.

---

## 4. Verification Plan

1. **Zero spills:** `tools/audit_kernels.py --max-spills 0` on the rebuilt binary (expect identical `1,186` kernels or documented delta if only host code changes).
2. **One-shot vs Persistent Parity (exact byte identity):**
   - Compare request #1, #2 (same prompt, new seed), #3 (new prompt, miss), #4 (back to prompt #1, hit), #5 (different resolution `512`, then back to `1024`), and #6 (`prefix_cache=false`, then `true`) against one-shot `faf_image_bridge_opt14`.
   - Assert **100.000% byte-identical** `cond_bf16.bin`, `final_lat_f32.bin`, `vae_in_f32.bin`, `rgba_u8.bin`, and PNG SHA-256 on every request.
3. **7/7 Visual Regression:** Run all 7 visual cases inside a single persistent worker session and verify 7/7 byte-identity vs frozen `opt10b`.
4. **Leak & Residency Audit:** Run 20 consecutive mixed-prompt/mixed-seed/mixed-res requests; assert `hip_used_mb` and `rss_mb` drift **`<= 1.0 MiB`** after warmup (requests #3..#20).
5. **Latency Benchmark (`n=5`):** Measure client-observed end-to-end wall latency (JSONL submit → response + PNG flushed) across:
   - Cache-hit repeated prompt (`n=5`, target **`~15.0 s`** vs `~19.2 s` one-shot).
   - Cache-hit changed seed (`n=5`, target **`~15.0 s`**).
   - Cache-miss changed prompt (`n=3`, target **`~18.7 s`** vs `~23.1 s` one-shot).

---

## 5. Open Decisions for David

1. **Transport:** JSONL stdio only, or JSONL + optional loopback HTTP `POST /v1/images/generations` in the same binary? *(Recommend: both behind `--serve-jsonl` / `--listen`, sharing one handler.)*
2. **VAE pool retention:** Retain `2.58 GiB` `VaeFloatPool` across cache hits and free automatically before loading Qwen3-VL on cache miss *(recommended: `~99.6 GiB` steady, `~105.3 GiB` miss peak, `~−25 ms`)*, or free after every image *(`~97.0 GiB` steady)*?
3. **Idle unload:** Keep DiT+VAE resident indefinitely, or add optional `--idle-unload-s <sec>`?
