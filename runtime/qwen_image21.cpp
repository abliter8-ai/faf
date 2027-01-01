#include "runtime/qwen_image21.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"

#include <cmath>
#include <cstring>
#include <string>

namespace faf {

using kernels::Act;

namespace {

constexpr size_t kExpandWsBytes = 32ull << 20;      // 32 MiB backing buffer (1 strip for 4096x4096)
constexpr size_t kExpandWsQkvO = 32ull << 20;       // 1 strip (47.5 TF/s vs 42.9 TF/s at 24 MiB)
constexpr size_t kExpandWsGateUp = 15ull << 20;     // 13x960 for M=4096 (51.19 TF/s)
constexpr size_t kExpandWsGateUpTail = 24ull << 20; // 8x1536 for M%128!=0 step 0 (50.28 vs 44.77 TF/s, -65 ms)
constexpr size_t kExpandWsDown = 16ull << 20;       // 7x640, exact 160 CTAs for M=4096 (45.33 TF/s)
constexpr size_t kExpandWsDownTail = 12ull << 20;   // 8x512 for M%128!=0 step 0 (43.17 vs 33.34 TF/s, -91 ms)

void linear_bf16_wmma(const uint16_t *x, const uint16_t *w, uint16_t *y,
                      int64_t M, int64_t N, int64_t K, hipStream_t stream) {
    kernels::linear_bf16w_wmma(x, w, y, M, N, K, Act::BF16, Act::BF16, stream);
}

void linear_q8_pack(const uint16_t *x, uint16_t *x_packed, const QWeightView &w, uint16_t *y,
                    int64_t M, uint16_t *expand_ws, hipStream_t stream) {
    FAF_CHECK(w.bits == 8, "QwenImage21Dit: expected Q8 weight, got bits=", w.bits);
    if (M >= 64) {
        kernels::linear_pack_x_f16(x, x_packed, M, w.K(), Act::BF16, stream);
        kernels::linear_q8_wmma_packed(x_packed, w.q8, y, M, Act::BF16, stream, expand_ws, kExpandWsBytes);
    } else {
        kernels::linear_q8(x, w.q8, y, M, Act::BF16, Act::BF16, stream);
    }
}

struct ScopedGpuTimer {
    double *acc = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    ScopedGpuTimer(double *target, hipStream_t s) : acc(target), stream(s) {
        if (!acc) return;
        FAF_HIP_CHECK(hipEventCreate(&e0), "evt create 0");
        FAF_HIP_CHECK(hipEventCreate(&e1), "evt create 1");
        FAF_HIP_CHECK(hipEventRecord(e0, stream), "evt rec 0");
    }
    ~ScopedGpuTimer() {
        if (!acc) return;
        float ms = 0.0f;
        (void)hipEventRecord(e1, stream);
        (void)hipEventSynchronize(e1);
        (void)hipEventElapsedTime(&ms, e0, e1);
        *acc += (double)ms;
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);
    }
};

void linear_q8_prepacked(const uint16_t *x_packed, const uint16_t *x_raw, const QWeightView &w,
                         uint16_t *y, int64_t M, uint16_t *expand_ws, hipStream_t stream,
                         size_t ws_bytes = kExpandWsBytes, bool use_wmma = true) {
    if (use_wmma) {
        kernels::linear_q8_wmma_packed(x_packed, w.q8, y, M, Act::BF16, stream, expand_ws, ws_bytes);
    } else {
        kernels::linear_q8(x_raw, w.q8, y, M, Act::BF16, Act::BF16, stream);
    }
}

}  // namespace

std::vector<float> QwenImage21Dit::build_sigmas(int64_t steps, float mu) {
    // Official Qwen/Qwen-Image-2.1-Turbo model_index.json distilled 8-step sample_sigmas (+ terminal 0.0).
    if (steps == 8) {
        return {1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0.0f};
    }
    std::vector<float> s((size_t)steps + 1, 0.0f);
    const float em = std::exp(mu);
    for (int64_t i = 0; i < steps; ++i) {
        float t = 1.0f - (float)i / (float)steps;
        s[(size_t)i] = em / (em + (1.0f / t - 1.0f));
    }
    s[(size_t)steps] = 0.0f;
    return s;
}

QwenImage21Dit::QwenImage21Dit(const std::string &faf_path, int64_t max_prefix,
                               int64_t max_img_h, int64_t max_img_w)
    : w_(std::make_unique<FafDevice>(faf_path)),
      max_prefix_(max_prefix),
      max_img_(max_img_h * max_img_w),
      max_seq_(max_prefix_ + max_img_) {
    FAF_CHECK(w_->file().meta("kind") == "qwen_image21_dit",
              "QwenImage21Dit: expected kind=qwen_image21_dit in ", faf_path);

    img_in_ = w_->bf16("img_in.weight", {kD, kLatentCh});
    txt_norm_ = w_->f32("txt_in.text_norm.weight", {kD});
    txt_in_l1_ = w_->bf16("txt_in.in_layer.weight", {kD, kD});
    txt_in_l2_ = w_->bf16("txt_in.out_layer.weight", {kD, kD});
    time_l1_ = w_->qw("time_text_embed.timestep_embedder.linear_1.weight", {kD, 256});
    time_l2_ = w_->qw("time_text_embed.timestep_embedder.linear_2.weight", {kD, kD});
    mod_w_ = w_->qw("modulation.1.weight", {4 * kD, kD});
    norm_out_w_ = w_->qw("norm_out.linear.weight", {kD, kD});
    proj_out_w_ = w_->qw("proj_out.weight", {kLatentCh, kD});

    blocks_.resize(kLayers);
    for (int64_t i = 0; i < kLayers; ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        Block &b = blocks_[(size_t)i];
        b.norm_q = w_->f32(p + "attn.norm_q.weight", {kHeadDim});
        b.norm_k = w_->f32(p + "attn.norm_k.weight", {kHeadDim});
        b.to_q = w_->qw(p + "attn.to_q.weight", {kD, kD});
        b.to_k = w_->qw(p + "attn.to_k.weight", {kD, kD});
        b.to_v = w_->qw(p + "attn.to_v.weight", {kD, kD});
        b.to_out = w_->qw(p + "attn.to_out.0.weight", {kD, kD});
        b.gate_layer = w_->qw(p + "img_mlp.gate_layer.weight", {kInter, kD});
        b.proj = w_->qw(p + "img_mlp.proj.weight", {kInter, kD});
        b.out = w_->qw(p + "img_mlp.out.weight", {kD, kInter});
    }
    // Lossless in-place Q8 RowMajor -> Panel16 reorder (-44 ms/image across expand_q8; 0-ULP exact, 0 extra steady VRAM).
    {
        std::vector<QWeightView *> p16_list;
        p16_list.reserve((size_t)kLayers * 7);
        for (auto &b : blocks_) {
            p16_list.push_back(&b.to_q);
            p16_list.push_back(&b.to_k);
            p16_list.push_back(&b.to_v);
            p16_list.push_back(&b.to_out);
            p16_list.push_back(&b.gate_layer);
            p16_list.push_back(&b.proj);
            p16_list.push_back(&b.out);
        }
        repack_to_panel16(p16_list, "qwen_image21_dit");
    }

    txt_norm_buf_ = DeviceBuffer<uint16_t>((size_t)(max_prefix_ * kD), "dit txt_norm");
    txt_h1_ = DeviceBuffer<uint16_t>((size_t)(max_prefix_ * kD), "dit txt_h1");
    txt_proj_ = DeviceBuffer<uint16_t>((size_t)(max_prefix_ * kD), "dit txt_proj");
    img_tok_ = DeviceBuffer<uint16_t>((size_t)(max_img_ * kLatentCh), "dit img_tok");
    img_proj_ = DeviceBuffer<uint16_t>((size_t)(max_img_ * kD), "dit img_proj");

    x_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit x");
    xn_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit xn");
    q_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit q");
    k_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit k");
    v_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit v");
    attn_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit attn_out");
    proj_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit proj_out");
    // Tiny 512-row fallback only; M>=512 uses fused qi_gate_up_swiglu_pack_q8_f16 (saves ~324 MiB!)
    gate_ = DeviceBuffer<uint16_t>((size_t)(512 * kInter), "dit gate");
    up_ = DeviceBuffer<uint16_t>((size_t)(512 * kInter), "dit up");
    act_ = DeviceBuffer<uint16_t>((size_t)(512 * kInter), "dit act");
    mlp_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "dit mlp_out");

    const int64_t r_pad = (max_seq_ + 15) & ~15LL;
    x_packed_ = DeviceBuffer<uint16_t>((size_t)(r_pad * kD), "dit x_packed");
    x_packed_ffn_ = DeviceBuffer<uint16_t>((size_t)(r_pad * kInter), "dit x_packed_ffn");
    expand_ws_ = DeviceBuffer<uint16_t>(kExpandWsBytes / 2, "dit expand_ws");

    t_freq_ = DeviceBuffer<uint16_t>(2 * 256, "dit t_freq");
    t_h1_ = DeviceBuffer<uint16_t>(2 * kD, "dit t_h1");
    t_emb_ = DeviceBuffer<uint16_t>(2 * kD, "dit t_emb");
    t_silu_ = DeviceBuffer<uint16_t>(2 * kD, "dit t_silu");
    mod_raw_ = DeviceBuffer<uint16_t>(2 * 4 * kD, "dit mod_raw");
    final_norm_buf_ = DeviceBuffer<uint16_t>((size_t)(max_img_ * kD), "dit final_norm");
    final_proj_buf_ = DeviceBuffer<uint16_t>((size_t)(max_img_ * kLatentCh), "dit final_proj");
    out_norm_in_ = DeviceBuffer<uint16_t>(kD, "dit out_norm_in");

    pos3_ = DeviceBuffer<float>((size_t)(max_seq_ * 3), "dit pos3");
    rope_freqs_ = DeviceBuffer<float>(64, "dit rope_freqs");
    kernels::qi_init_rope_freqs_3axis(rope_freqs_.get(), kRopeTheta, nullptr);
    FAF_HIP_CHECK(hipDeviceSynchronize(), "rope_freqs init");
    s1i_ = DeviceBuffer<float>(kD, "s1i"); g1i_ = DeviceBuffer<float>(kD, "g1i");
    s2i_ = DeviceBuffer<float>(kD, "s2i"); g2i_ = DeviceBuffer<float>(kD, "g2i");
    s1p_ = DeviceBuffer<float>(kD, "s1p"); g1p_ = DeviceBuffer<float>(kD, "g1p");
    s2p_ = DeviceBuffer<float>(kD, "s2p"); g2p_ = DeviceBuffer<float>(kD, "g2p");
    norm_out_mod_ = DeviceBuffer<float>(kD, "norm_out_mod");
    norm_out_scale_ = DeviceBuffer<float>(kD, "norm_out_scale");
    norm_out_zero_ = DeviceBuffer<float>(kD, "norm_out_zero");
    FAF_HIP_CHECK(hipMemset(norm_out_zero_.get(), 0, kD * sizeof(float)), "zero buf");

    cache_k_.resize(kLayers);
    cache_v_.resize(kLayers);
    for (int64_t i = 0; i < kLayers; ++i) {
        cache_k_[(size_t)i] = DeviceBuffer<uint16_t>((size_t)(max_prefix_ * kD), "dit ck");
        cache_v_[(size_t)i] = DeviceBuffer<uint16_t>((size_t)(max_prefix_ * kD), "dit cv");
    }
}

void QwenImage21Dit::forward_velocity(const ConditioningInput &cond, const float *z_nchw_dev,
                                      float sigma, int64_t lh, int64_t lw, bool use_prefix_cache,
                                      bool fill_prefix_cache, float *v_out_nchw_dev, hipStream_t stream,
                                      DitProfile *profile,
                                      std::vector<uint16_t> *block0_out_host,
                                      int64_t step_idx,
                                      int64_t block_yield_group,
                                      const std::function<void(int64_t step, int64_t block_end, int64_t total_blocks)> *block_yield_cb,
                                      hipEvent_t yield_event,
                                      const std::atomic<bool> *cancel) {
    const int64_t P = cond.rows;
    const int64_t I = lh * lw;
    FAF_CHECK(cond.cols == kD, "DiT: expected conditioning dim ", kD, ", got ", cond.cols);
    FAF_CHECK(P >= 1 && P <= max_prefix_, "DiT: prefix len ", P, " out of 1..", max_prefix_);
    FAF_CHECK(I >= 1 && I <= max_img_, "DiT: img tokens ", I, " out of 1..", max_img_);

    // Build 3-axis RoPE positions & cos/sin tables once per (P, lh, lw); cached steps reuse rows [P, P+I).
    const int64_t M = use_prefix_cache ? I : (P + I);
    {
        ScopedGpuTimer tm(profile ? &profile->embed_pack_ms : nullptr, stream);
        if (last_rope_P_ != P || last_rope_lh_ != lh || last_rope_lw_ != lw) {
            const int64_t full_M = P + I;
            std::vector<float> pos_h((size_t)(full_M * 3));
            for (int64_t p = 0; p < P; ++p) {
                pos_h[(size_t)(p * 3 + 0)] = (float)p;
                pos_h[(size_t)(p * 3 + 1)] = (float)p;
                pos_h[(size_t)(p * 3 + 2)] = (float)p;
            }
            const float h_ctr = (float)(lh - lh / 2);
            const float w_ctr = (float)(lw - lw / 2);
            for (int64_t y = 0; y < lh; ++y) {
                for (int64_t x = 0; x < lw; ++x) {
                    int64_t idx = (P + y * lw + x) * 3;
                    pos_h[(size_t)(idx + 0)] = (float)P;
                    pos_h[(size_t)(idx + 1)] = (float)y - h_ctr;
                    pos_h[(size_t)(idx + 2)] = (float)x - w_ctr;
                }
            }
            FAF_HIP_CHECK(hipMemcpyAsync(pos3_.get(), pos_h.data(), (size_t)(full_M * 3) * sizeof(float),
                                         hipMemcpyHostToDevice, stream), "dit pos3 H2D");
            last_rope_P_ = P;
            last_rope_lh_ = lh;
            last_rope_lw_ = lw;
        }

        // Pack latent -> img_in
        kernels::qi_pack_latent_bf16(z_nchw_dev, img_tok_.get(), kLatentCh, lh, lw, stream);
        linear_bf16_wmma(img_tok_.get(), img_in_, img_proj_.get(), I, kD, kLatentCh, stream);

        if (use_prefix_cache) {
            FAF_HIP_CHECK(hipMemcpyAsync(x_.get(), img_proj_.get(), (size_t)(I * kD) * 2,
                                         hipMemcpyDeviceToDevice, stream), "dit x=img");
        } else {
            // txt_in: ZeroCenteredRMSNorm -> in_layer -> GELU(tanh) -> out_layer
            kernels::qi_rmsnorm_zc_bf16(cond.bf16.get(), txt_norm_, txt_norm_buf_.get(), P, kD, kRmsEps, stream);
            linear_bf16_wmma(txt_norm_buf_.get(), txt_in_l1_, txt_h1_.get(), P, kD, kD, stream);
            kernels::qi_gelu_tanh_bf16(txt_h1_.get(), txt_h1_.get(), P * kD, stream);
            linear_bf16_wmma(txt_h1_.get(), txt_in_l2_, txt_proj_.get(), P, kD, kD, stream);
            FAF_HIP_CHECK(hipMemcpyAsync(x_.get(), txt_proj_.get(), (size_t)(P * kD) * 2,
                                         hipMemcpyDeviceToDevice, stream), "dit x=txt");
            FAF_HIP_CHECK(hipMemcpyAsync(x_.get() + P * kD, img_proj_.get(), (size_t)(I * kD) * 2,
                                         hipMemcpyDeviceToDevice, stream), "dit x=img");
        }

        // Timestep embedding + shared modulation (row 0 = sigma*1000, row 1 = 0)
        const float t_scaled = sigma * 1000.0f;
        kernels::qi_timestep_embed_256(t_scaled, t_freq_.get(), stream);
        kernels::linear_q8(t_freq_.get(), time_l1_.q8, t_h1_.get(), 2, Act::BF16, Act::BF16, stream);
        kernels::qi_silu_bf16(t_h1_.get(), t_h1_.get(), 2 * kD, stream);
        kernels::linear_q8(t_h1_.get(), time_l2_.q8, t_emb_.get(), 2, Act::BF16, Act::BF16, stream);
        kernels::qi_silu_bf16(t_emb_.get(), t_silu_.get(), 2 * kD, stream);
        kernels::linear_q8(t_silu_.get(), mod_w_.q8, mod_raw_.get(), 2, Act::BF16, Act::BF16, stream);
        kernels::qi_unpack_mod_f32(mod_raw_.get(), kD,
                                   s1i_.get(), g1i_.get(), s2i_.get(), g2i_.get(),
                                   s1p_.get(), g1p_.get(), s2p_.get(), g2p_.get(), stream);
    }

    const int64_t pref_rows = use_prefix_cache ? 0 : P;
    // Unified dispatch & prefix-cache layout contract across all resolutions:
    //  - HKVD ([H, P, 128]) vs token-major ([P, H, 128]): fill and use must match, so when prefix caching is active
    //    gate HKVD on image tokens I>=512 (keeps I<512 resolutions like 256/320/352 consistent even when P+I>=512).
    //  - WMMA Q8 (FP16) vs linear_q8 (BF16) and FlashAttention vs scalar block_causal: gate on total sequence P+I>=64
    //    so step 0 (M=P+I), cached steps (M=I), and prefix_cache=off share identical arithmetic kernels.
    if (use_prefix_cache) {
        FAF_CHECK(cache_prefix_len_ == P && cache_lh_ == lh && cache_lw_ == lw,
                  "DiT: prefix cache shape mismatch (have P=", cache_prefix_len_, " lh=", cache_lh_, " lw=", cache_lw_,
                  ", need P=", P, " lh=", lh, " lw=", lw, ")");
    }
    const bool allow_hkvd = use_prefix_cache ? cache_is_hkvd_ : (fill_prefix_cache ? (I >= 512) : (M >= 512));
    const bool use_wmma_q8 = (P + I >= 64);

    // 32 single-stream transformer blocks
    bool prepacked_qkv = false;
    for (int64_t i = 0; i < kLayers; ++i) {
        const Block &b = blocks_[(size_t)i];
        if (!prepacked_qkv) {
            ScopedGpuTimer tm(profile ? &profile->norm_ms : nullptr, stream);
            kernels::qi_modulated_rmsnorm_bf16(x_.get(), s1p_.get(), s1i_.get(), xn_.get(),
                                               M, pref_rows, kD, kRmsEps, stream);
        }
        bool qk_roped = false;
        bool qkv_hkvd = false;
        {
            ScopedGpuTimer tm(profile ? &profile->attn_proj_ms : nullptr, stream);
            if (!prepacked_qkv && use_wmma_q8) {
                ScopedGpuTimer tp(profile ? &profile->qkv_pack_ms : nullptr, stream);
                kernels::linear_pack_x_f16(xn_.get(), x_packed_.get(), M, kD, Act::BF16, stream);
            }
            const bool save_ckv = fill_prefix_cache && !use_prefix_cache;
            if (allow_hkvd && M >= 512 && b.to_q.bits == 8 && b.to_k.bits == 8 && b.to_v.bits == 8 &&
                b.to_q.q8.G == 64 && b.to_k.q8.G == 64 && b.to_v.q8.G == 64) {
                bool fq = false, fk = false, fv = false;
                const float *pos_cur = pos3_.get() + (use_prefix_cache ? P * 3 : 0);
                // Inline SFU cosf/sinf beat factored 28.7 KiB RoPE table on gfx1151 (2.929 vs 3.001 ms, -37 ms/image).
                { ScopedGpuTimer tq(profile ? &profile->q_proj_ms : nullptr, stream);
                  fq = kernels::qi_linear_q8_norm_rope_3axis(
                      x_packed_.get(), b.to_q.q8.q, b.to_q.q8.scale, b.to_q.q8.minv,
                      b.norm_q, pos_cur, rope_freqs_.get(), q_.get(), nullptr,
                      expand_ws_.get(), kExpandWsQkvO, M, kD, kD, pref_rows, kRmsEps,
                      b.to_q.q8.layout == WeightLayout::Panel16, stream, /*hkvd=*/true,
                      nullptr, nullptr, lh, lw); }
                { ScopedGpuTimer tk(profile ? &profile->k_proj_ms : nullptr, stream);
                  fk = kernels::qi_linear_q8_norm_rope_3axis(
                      x_packed_.get(), b.to_k.q8.q, b.to_k.q8.scale, b.to_k.q8.minv,
                      b.norm_k, pos_cur, rope_freqs_.get(), k_.get(),
                      save_ckv ? cache_k_[(size_t)i].get() : nullptr,
                      expand_ws_.get(), kExpandWsQkvO, M, kD, kD, pref_rows, kRmsEps,
                      b.to_k.q8.layout == WeightLayout::Panel16, stream, /*hkvd=*/true,
                      nullptr, nullptr, lh, lw); }
                { ScopedGpuTimer tv(profile ? &profile->v_proj_ms : nullptr, stream);
                  fv = kernels::qi_linear_q8_store_hkvd(
                      x_packed_.get(), b.to_v.q8.q, b.to_v.q8.scale, b.to_v.q8.minv,
                      v_.get(), save_ckv ? cache_v_[(size_t)i].get() : nullptr,
                      expand_ws_.get(), kExpandWsQkvO, M, kD, kD, pref_rows,
                      b.to_v.q8.layout == WeightLayout::Panel16, stream); }
                qk_roped = fq && fk;
                qkv_hkvd = fq && fk && fv;
            }
            if (!qkv_hkvd) {
                { ScopedGpuTimer tq(profile ? &profile->q_proj_ms : nullptr, stream); linear_q8_prepacked(x_packed_.get(), xn_.get(), b.to_q, q_.get(), M, expand_ws_.get(), stream, kExpandWsQkvO, use_wmma_q8); }
                { ScopedGpuTimer tk(profile ? &profile->k_proj_ms : nullptr, stream); linear_q8_prepacked(x_packed_.get(), xn_.get(), b.to_k, k_.get(), M, expand_ws_.get(), stream, kExpandWsQkvO, use_wmma_q8); }
                { ScopedGpuTimer tv(profile ? &profile->v_proj_ms : nullptr, stream); linear_q8_prepacked(x_packed_.get(), xn_.get(), b.to_v, v_.get(), M, expand_ws_.get(), stream, kExpandWsQkvO, use_wmma_q8); }
                qk_roped = false;
            }
            if (save_ckv && i == 0) {
                cache_is_hkvd_ = qkv_hkvd;
                cache_prefix_len_ = P;
                cache_lh_ = lh;
                cache_lw_ = lw;
            } else if (save_ckv || use_prefix_cache) {
                FAF_CHECK(qkv_hkvd == cache_is_hkvd_,
                          "DiT: prefix cache HKVD layout mismatch at layer ", i,
                          " (cache=", cache_is_hkvd_, ", cur=", qkv_hkvd, ")");
            }
        }
        if (!qk_roped) {
            ScopedGpuTimer tm(profile ? &profile->rope_ms : nullptr, stream);
            kernels::qi_qk_norm_rope_3axis_bf16(q_.get(), k_.get(), b.norm_q, b.norm_k,
                                                pos3_.get() + (use_prefix_cache ? P * 3 : 0),
                                                M, kHeads, kRmsEps, kRopeTheta, stream);
        }
        if (fill_prefix_cache && !use_prefix_cache && !qkv_hkvd) {
            FAF_HIP_CHECK(hipMemcpyAsync(cache_k_[(size_t)i].get(), k_.get(), (size_t)(P * kD) * 2,
                                         hipMemcpyDeviceToDevice, stream), "dit save ck");
            FAF_HIP_CHECK(hipMemcpyAsync(cache_v_[(size_t)i].get(), v_.get(), (size_t)(P * kD) * 2,
                                         hipMemcpyDeviceToDevice, stream), "dit save cv");
        }
        bool attn_prepacked = false;
        {
            ScopedGpuTimer tm(profile ? &profile->attn_ms : nullptr, stream);
            const uint16_t *ckp = use_prefix_cache ? cache_k_[(size_t)i].get() : nullptr;
            const uint16_t *cvp = use_prefix_cache ? cache_v_[(size_t)i].get() : nullptr;
            if (use_wmma_q8) {
                if (qkv_hkvd) {
                    kernels::qi_flash_attn_8w_pack_f16_hkvd_bf16x2(q_.get(), k_.get(), v_.get(), ckp, cvp,
                                                                   attn_out_.get(), x_packed_.get(),
                                                                   P, I, kHeads, use_prefix_cache, stream);
                    attn_prepacked = true;
                } else {
                    kernels::qi_flash_attn_8w_pack_f16_bf16x2(q_.get(), k_.get(), v_.get(), ckp, cvp,
                                                              attn_out_.get(), x_packed_.get(),
                                                              P, I, kHeads, use_prefix_cache, stream);
                    attn_prepacked = true;
                }
            } else {
                kernels::qi_block_causal_attn_bf16(q_.get(), k_.get(), v_.get(), ckp, cvp,
                                                   attn_out_.get(), P, I, kHeads, use_prefix_cache, stream);
            }
        }
        bool o_res_fused = false;
        {
            ScopedGpuTimer tm(profile ? &profile->attn_proj_ms : nullptr, stream);
            if (!attn_prepacked && use_wmma_q8) {
                ScopedGpuTimer tp(profile ? &profile->out_pack_ms : nullptr, stream);
                kernels::linear_pack_x_f16(attn_out_.get(), x_packed_.get(), M, kD, Act::BF16, stream);
            }
            if (M >= 512 && b.to_out.bits == 8 && b.to_out.q8.G == 64 && kD == 4096) {
                ScopedGpuTimer to(profile ? &profile->o_proj_ms : nullptr, stream);
                o_res_fused = kernels::qi_linear_q8_gated_residual(
                    x_packed_.get(), b.to_out.q8.q, b.to_out.q8.scale, b.to_out.q8.minv,
                    x_.get(), g1p_.get(), g1i_.get(), expand_ws_.get(), kExpandWsQkvO,
                    M, kD, kD, pref_rows, b.to_out.q8.layout == WeightLayout::Panel16, stream);
            }
            if (!o_res_fused) {
                ScopedGpuTimer to(profile ? &profile->o_proj_ms : nullptr, stream);
                linear_q8_prepacked(x_packed_.get(), attn_out_.get(), b.to_out, proj_out_.get(), M, expand_ws_.get(), stream, kExpandWsQkvO, use_wmma_q8);
            }
        }
        bool prepacked_ffn = false;
        if (o_res_fused) {
            ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
            kernels::qi_modnorm_pack_f16_d4096(x_.get(), s2p_.get(), s2i_.get(),
                                               x_packed_.get(), M, pref_rows, kRmsEps, stream);
            prepacked_ffn = true;
        } else if (use_wmma_q8 && kD == 4096) {
            ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
            kernels::qi_gated_res_modnorm_pack_f16_d4096(x_.get(), proj_out_.get(),
                                                         g1p_.get(), g1i_.get(),
                                                         s2p_.get(), s2i_.get(),
                                                         x_packed_.get(), M, pref_rows, kRmsEps, stream);
            prepacked_ffn = true;
        } else {
            {
                ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
                kernels::qi_gated_residual_bf16(x_.get(), proj_out_.get(), g1p_.get(), g1i_.get(), M, pref_rows, kD, stream);
            }
            {
                ScopedGpuTimer tm(profile ? &profile->norm_ms : nullptr, stream);
                kernels::qi_modulated_rmsnorm_bf16(x_.get(), s2p_.get(), s2i_.get(), xn_.get(),
                                                   M, pref_rows, kD, kRmsEps, stream);
            }
        }
        bool d_res_fused = false;
        {
            ScopedGpuTimer tm(profile ? &profile->ffn_ms : nullptr, stream);
            if (!prepacked_ffn && use_wmma_q8) {
                ScopedGpuTimer tp(profile ? &profile->ffn_pack_in_ms : nullptr, stream);
                kernels::linear_pack_x_f16(xn_.get(), x_packed_.get(), M, kD, Act::BF16, stream);
            }
            bool fused_gu = false;
            const uint16_t *down_packed = x_packed_ffn_.get();
            const size_t ws_gu = (M % 128 == 0) ? kExpandWsGateUp : kExpandWsGateUpTail;
            const size_t ws_dn = (M % 128 == 0) ? kExpandWsDown : kExpandWsDownTail;
            if (M >= 512 && b.gate_layer.bits == 8 && b.proj.bits == 8 &&
                b.gate_layer.q8.G == 64 && b.proj.q8.G == 64 &&
                b.gate_layer.q8.layout == b.proj.q8.layout) {
                ScopedGpuTimer tgu(profile ? &profile->ffn_gate_ms : nullptr, stream);
                fused_gu = kernels::qi_gate_up_swiglu_pack_q8_f16(
                    x_packed_.get(),
                    b.gate_layer.q8.q, b.gate_layer.q8.scale, b.gate_layer.q8.minv,
                    b.proj.q8.q, b.proj.q8.scale, b.proj.q8.minv,
                    x_packed_ffn_.get(), expand_ws_.get(), ws_gu,
                    M, kInter, kD, b.gate_layer.q8.layout == WeightLayout::Panel16, stream);
            }
            if (!fused_gu) {
                FAF_CHECK(M <= 512, "DiT: unfused FFN fallback only sized for M<=512, got ", M);
                { ScopedGpuTimer tg(profile ? &profile->ffn_gate_ms : nullptr, stream); linear_q8_prepacked(x_packed_.get(), xn_.get(), b.gate_layer, gate_.get(), M, expand_ws_.get(), stream, kExpandWsBytes, use_wmma_q8); }
                { ScopedGpuTimer tu(profile ? &profile->ffn_up_ms : nullptr, stream); linear_q8_prepacked(x_packed_.get(), xn_.get(), b.proj, up_.get(), M, expand_ws_.get(), stream, kExpandWsBytes, use_wmma_q8); }
                { ScopedGpuTimer ts(profile ? &profile->ffn_swiglu_ms : nullptr, stream); kernels::qi_swiglu_sep_bf16(gate_.get(), up_.get(), act_.get(), M * kInter, stream); }
                if (use_wmma_q8) {
                    ScopedGpuTimer tpa(profile ? &profile->ffn_pack_act_ms : nullptr, stream);
                    kernels::linear_pack_x_f16(act_.get(), x_packed_ffn_.get(), M, kInter, Act::BF16, stream);
                }
            }
            if (M >= 512 && b.out.bits == 8 && b.out.q8.G == 64 && kD == 4096 && fused_gu) {
                ScopedGpuTimer td(profile ? &profile->ffn_down_ms : nullptr, stream);
                d_res_fused = kernels::qi_linear_q8_gated_residual(
                    down_packed, b.out.q8.q, b.out.q8.scale, b.out.q8.minv,
                    x_.get(), g2p_.get(), g2i_.get(), expand_ws_.get(), ws_dn,
                    M, kD, kInter, pref_rows, b.out.q8.layout == WeightLayout::Panel16, stream);
            }
            if (!d_res_fused) {
                ScopedGpuTimer td(profile ? &profile->ffn_down_ms : nullptr, stream);
                linear_q8_prepacked(down_packed, act_.get(), b.out, mlp_out_.get(), M, expand_ws_.get(), stream, ws_dn, use_wmma_q8);
            }
        }
        if (d_res_fused) {
            if (i + 1 < kLayers) {
                ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
                kernels::qi_modnorm_pack_f16_d4096(x_.get(), s1p_.get(), s1i_.get(),
                                                   x_packed_.get(), M, pref_rows, kRmsEps, stream);
                prepacked_qkv = true;
            } else {
                prepacked_qkv = false;
            }
        } else if (use_wmma_q8 && kD == 4096 && i + 1 < kLayers) {
            ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
            kernels::qi_gated_res_modnorm_pack_f16_d4096(x_.get(), mlp_out_.get(),
                                                         g2p_.get(), g2i_.get(),
                                                         s1p_.get(), s1i_.get(),
                                                         x_packed_.get(), M, pref_rows, kRmsEps, stream);
            prepacked_qkv = true;
        } else {
            ScopedGpuTimer tm(profile ? &profile->residual_ms : nullptr, stream);
            kernels::qi_gated_residual_bf16(x_.get(), mlp_out_.get(), g2p_.get(), g2i_.get(), M, pref_rows, kD, stream);
            prepacked_qkv = false;
        }
        if (i == 0 && block0_out_host) {
            block0_out_host->resize((size_t)(M * kD));
            FAF_HIP_CHECK(hipMemcpyAsync(block0_out_host->data(), x_.get(),
                                         (size_t)(M * kD) * sizeof(uint16_t),
                                         hipMemcpyDeviceToHost, stream), "block0 D2H");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "block0 sync");
        }
        if (block_yield_group > 0 && block_yield_cb && *block_yield_cb &&
            (((i + 1) % block_yield_group) == 0) && (i + 1 < kLayers)) {
            if (yield_event != nullptr) {
                FAF_HIP_CHECK(hipEventRecord(yield_event, stream), "block yield event record");
                FAF_HIP_CHECK(hipEventSynchronize(yield_event), "block yield event sync");
            } else {
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "block yield stream sync");
            }
            (*block_yield_cb)(step_idx, i + 1, kLayers);
            if (cancel && cancel->load()) return;
        }
    }

    // LastLayer (scale only, no shift): silu(temb[0]) -> norm_out.linear -> scale -> proj_out
    {
        ScopedGpuTimer tm(profile ? &profile->final_proj_ms : nullptr, stream);
        kernels::linear_q8(t_silu_.get(), norm_out_w_.q8, out_norm_in_.get(), 1, Act::BF16, Act::BF16, stream);
        kernels::qi_bf16_to_f32(out_norm_in_.get(), norm_out_scale_.get(), kD, stream);

        const uint16_t *img_final = x_.get() + pref_rows * kD;
        kernels::qi_modulated_rmsnorm_bf16(img_final, norm_out_zero_.get(), norm_out_scale_.get(),
                                           final_norm_buf_.get(), I, 0, kD, kRmsEps, stream);
        linear_q8_pack(final_norm_buf_.get(), x_packed_.get(), proj_out_w_, final_proj_buf_.get(), I, expand_ws_.get(), stream);
        kernels::qi_unpack_latent_f32(final_proj_buf_.get(), v_out_nchw_dev, kLatentCh, lh, lw, stream);
    }
}

DeviceBuffer<float> QwenImage21Dit::sample(const ConditioningInput &cond, const DeviceBuffer<float> &z0_nchw,
                                           const ImageJob &job, hipStream_t stream,
                                           std::vector<float> *step0_vel_host,
                                           DitProfile *profile,
                                           DitTrace *trace,
                                           const std::vector<float> *sigmas_override,
                                           bool *cancelled_out) {
    if (cancelled_out) *cancelled_out = false;
    const int64_t lh = job.height / 16;
    const int64_t lw = job.width / 16;
    const int64_t n = kLatentCh * lh * lw;
    DeviceBuffer<float> z((size_t)n, "dit z");
    DeviceBuffer<float> v((size_t)n, "dit v");
    FAF_HIP_CHECK(hipMemcpyAsync(z.get(), z0_nchw.get(), (size_t)n * 4, hipMemcpyDeviceToDevice, stream), "init z");

    std::vector<float> sigmas;
    if (sigmas_override && !sigmas_override->empty()) {
        FAF_CHECK((int64_t)sigmas_override->size() == job.steps + 1, "DiT: sigmas_override size mismatch");
        sigmas = *sigmas_override;
    } else {
        sigmas = build_sigmas(job.steps, job.mu);
    }
    if (trace) trace->sigmas = sigmas;
    if (profile) profile->steps = job.steps;

    hipEvent_t yield_ev = nullptr;
    if (job.block_yield_group > 0 && job.block_yield_cb) {
        FAF_HIP_CHECK(hipEventCreateWithFlags(&yield_ev, hipEventDisableTiming), "yield event create");
    }
    struct YieldEvGuard {
        hipEvent_t ev = nullptr;
        ~YieldEvGuard() { if (ev != nullptr) (void)hipEventDestroy(ev); }
    } yield_ev_guard{yield_ev};

    double t_all = 0.0;
    {
        ScopedGpuTimer tm_all(profile ? &t_all : nullptr, stream);
        for (int64_t s = 0; s < job.steps; ++s) {
            if (job.cancel && job.cancel->load()) {
                (void)hipStreamSynchronize(stream);
                if (cancelled_out) *cancelled_out = true;
                if (profile) profile->total_ms = t_all;
                return DeviceBuffer<float>();
            }
            const bool cached = job.use_prefix_cache && (s > 0);
            const bool fill = job.use_prefix_cache && (s == 0);
            double step_ms = 0.0;
            {
                ScopedGpuTimer tm_step(profile ? &step_ms : nullptr, stream);
                std::vector<uint16_t> *b0_ptr = (s == 0 && trace) ? &trace->block0_out_bf16 : nullptr;
                forward_velocity(cond, z.get(), sigmas[(size_t)s], lh, lw,
                                 /*use_prefix_cache=*/cached, /*fill_prefix_cache=*/fill,
                                 v.get(), stream, profile, b0_ptr,
                                 s, job.block_yield_group,
                                 job.block_yield_cb ? &job.block_yield_cb : nullptr,
                                 yield_ev, job.cancel);
                if (job.cancel && job.cancel->load()) {
                    (void)hipStreamSynchronize(stream);
                    if (cancelled_out) *cancelled_out = true;
                    if (profile) profile->total_ms = t_all;
                    return DeviceBuffer<float>();
                }
                if (s == 0 && trace) {
                    trace->block0_rows = cond.rows + lh * lw;
                    trace->step0_vel_f32.resize((size_t)n);
                    FAF_HIP_CHECK(hipMemcpyAsync(trace->step0_vel_f32.data(), v.get(), (size_t)n * 4,
                                                 hipMemcpyDeviceToHost, stream), "trace s0 vel");
                    FAF_HIP_CHECK(hipStreamSynchronize(stream), "trace s0 vel sync");
                }
                if (s == 0 && step0_vel_host) {
                    step0_vel_host->resize((size_t)n);
                    FAF_HIP_CHECK(hipMemcpyAsync(step0_vel_host->data(), v.get(), (size_t)n * 4,
                                                 hipMemcpyDeviceToHost, stream), "step0 vel");
                    FAF_HIP_CHECK(hipStreamSynchronize(stream), "sync step0");
                }
                float dt = sigmas[(size_t)s + 1] - sigmas[(size_t)s];
                {
                    ScopedGpuTimer tm_eul(profile ? &profile->euler_ms : nullptr, stream);
                    kernels::qi_euler_step_f32(z.get(), v.get(), dt, n, stream);
                }
                if (s == 0 && trace) {
                    trace->step0_lat_f32.resize((size_t)n);
                    FAF_HIP_CHECK(hipMemcpyAsync(trace->step0_lat_f32.data(), z.get(), (size_t)n * 4,
                                                 hipMemcpyDeviceToHost, stream), "trace s0 lat");
                    FAF_HIP_CHECK(hipStreamSynchronize(stream), "trace s0 lat sync");
                }
            }
            if (profile) {
                if (s == 0) profile->step0_ms = step_ms;
                else profile->cached_steps_ms += step_ms;
            }
            if (job.yield_cb) {
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "yield sync");
                job.yield_cb(s, job.steps);
                if (job.cancel && job.cancel->load()) {
                    (void)hipStreamSynchronize(stream);
                    if (cancelled_out) *cancelled_out = true;
                    if (profile) profile->total_ms = t_all;
                    return DeviceBuffer<float>();
                }
            }
        }
    }
    if (profile) profile->total_ms = t_all;
    return z;
}

}  // namespace faf
