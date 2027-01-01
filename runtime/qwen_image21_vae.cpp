#include "runtime/qwen_image21_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"

#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

static unsigned char *faf_zlib_compress(unsigned char *data, int data_len, int *out_len, int quality) {
    uLongf cap = compressBound((uLong)data_len);
    auto *out = static_cast<unsigned char *>(std::malloc((size_t)cap));
    if (!out) return nullptr;
    if (compress2(out, &cap, data, (uLong)data_len, quality) != Z_OK) {
        std::free(out);
        return nullptr;
    }
    *out_len = (int)cap;
    return out;
}

#define STBIW_ZLIB_COMPRESS faf_zlib_compress
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

namespace faf {

namespace {

struct ScopedGpuTimer {
    double *acc = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t e0 = nullptr, e1 = nullptr;
    ScopedGpuTimer(double *target, hipStream_t s) : acc(target), stream(s) {
        if (!acc) return;
        FAF_HIP_CHECK(hipEventCreate(&e0), "vae evt create 0");
        FAF_HIP_CHECK(hipEventCreate(&e1), "vae evt create 1");
        FAF_HIP_CHECK(hipEventRecord(e0, stream), "vae evt rec 0");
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

DeviceBuffer<uint16_t> pack_w3x3(const uint16_t *w_src, int64_t Cin, int64_t Cout, hipStream_t stream) {
    int64_t n = ((Cout + 15) >> 4) * (Cin >> 4) * 9 * 256;
    DeviceBuffer<uint16_t> buf((size_t)n, "vae w3x3_pk");
    kernels::vae_pack_conv3x3_w_bf16(w_src, buf.get(), Cin, Cout, stream);
    return buf;
}

DeviceBuffer<uint16_t> pack_w1x1(const uint16_t *w_src, int64_t Cin, int64_t Cout, hipStream_t stream) {
    int64_t n = ((Cout + 15) >> 4) * (Cin >> 4) * 256;
    DeviceBuffer<uint16_t> buf((size_t)n, "vae w1x1_pk");
    kernels::vae_pack_conv1x1_w_bf16(w_src, buf.get(), Cin, Cout, stream);
    return buf;
}

void timed_conv3x3_pk(const float *x, const uint16_t *w_pk, const float *b, float *y,
                      int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                      hipStream_t stream, VaeProfile *p) {
    if (p) ++p->conv3x3_calls;
    ScopedGpuTimer tm(p ? &p->conv3x3_ms : nullptr, stream);
    kernels::vae_conv3x3_direct_pk_bf16x2_f32(x, w_pk, b, y, Cin, Cout, H, W, stream);
}

void timed_conv1x1_pk(const float *x, const uint16_t *w_pk, const float *b, float *y,
                      int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                      hipStream_t stream, VaeProfile *p) {
    if (p) ++p->conv1x1_calls;
    ScopedGpuTimer tm(p ? &p->conv1x1_ms : nullptr, stream);
    kernels::vae_conv1x1_direct_pk_bf16x2_f32(x, w_pk, b, y, Cin, Cout, H, W, stream);
}

void run_mid_attn_fast(const float *qkv, float *out, int64_t C, int64_t HW, hipStream_t stream,
                       DeviceBuffer<float> &arena) {
    if (C % 64 != 0 || HW % 64 != 0 || C < 64 || HW < 64) {
        kernels::vae_mid_attn_f32(qkv, out, C, HW, stream);
        return;
    }
    constexpr int64_t kStrip = 512;
    const int64_t n = C * HW;
    const int64_t s_max = std::min<int64_t>(kStrip, HW);
    // Carve 256-byte-aligned sub-slices from pool.x_stage (already free during mid_attn; 0 extra peak VRAM!).
    auto align256 = [](size_t b) { return (b + 255u) & ~size_t(255u); };
    const size_t bn_u16 = align256((size_t)n * 2);
    const size_t bs_f32 = align256((size_t)(s_max * HW) * 4);
    const size_t bp_u16 = align256((size_t)(s_max * HW) * 2);
    const size_t bo_f32 = align256((size_t)(s_max * C) * 4);
    const size_t total_b = 6 * bn_u16 + 3 * bs_f32 + 2 * bp_u16 + 3 * bo_f32;
    const size_t need_f32 = (total_b + 3) / 4;
    if (arena.size() < need_f32) arena = DeviceBuffer<float>(need_f32, "vae pool x_stage/mid");
    uint8_t *base = reinterpret_cast<uint8_t *>(arena.get());
    auto take = [&](size_t sz) -> uint8_t * { uint8_t *r = base; base += sz; return r; };
    auto *q_hi = reinterpret_cast<uint16_t *>(take(bn_u16)), *q_lo = reinterpret_cast<uint16_t *>(take(bn_u16));
    auto *k_hi = reinterpret_cast<uint16_t *>(take(bn_u16)), *k_lo = reinterpret_cast<uint16_t *>(take(bn_u16));
    auto *vt_hi = reinterpret_cast<uint16_t *>(take(bn_u16)), *vt_lo = reinterpret_cast<uint16_t *>(take(bn_u16));
    auto *s1 = reinterpret_cast<float *>(take(bs_f32)), *s2 = reinterpret_cast<float *>(take(bs_f32)), *s3 = reinterpret_cast<float *>(take(bs_f32));
    auto *p_hi = reinterpret_cast<uint16_t *>(take(bp_u16)), *p_lo = reinterpret_cast<uint16_t *>(take(bp_u16));
    auto *o1 = reinterpret_cast<float *>(take(bo_f32)), *o2 = reinterpret_cast<float *>(take(bo_f32)), *o3 = reinterpret_cast<float *>(take(bo_f32));
    kernels::vae_qkv_split_bf16x2(qkv, q_hi, q_lo, k_hi, k_lo, vt_hi, vt_lo, C, HW, stream);
    const float scale = 1.0f / std::sqrt((float)C);

    for (int64_t m0 = 0; m0 < HW; m0 += kStrip) {
        const int64_t ms = std::min<int64_t>(kStrip, HW - m0);
        kernels::linear_bf16w_wmma(q_hi + m0 * C, k_hi, s1, ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(q_lo + m0 * C, k_hi, s2, ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(q_hi + m0 * C, k_lo, s3, ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::vae_softmax_sum3_bf16x2(s1, s2, s3, p_hi, p_lo, ms, HW, scale, stream);
        kernels::linear_bf16w_wmma(p_hi, vt_hi, o1, ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(p_lo, vt_hi, o2, ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(p_hi, vt_lo, o3, ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::vae_scatter_sum3_f32(o1, o2, o3, out, C, HW, m0, ms, stream);
    }
}

// Per-decode 5-buffer aliased float pool (x0, x1, x_stage, tmpA, tmpB; ~4.07 GiB peak vs 6.92 GiB).
// Keeps zero persistent VRAM between images while eliminating both per-block hipMalloc churn and stage_in D2D copies.
struct VaeFloatPool {
    DeviceBuffer<float> tmpA, tmpB, x0, x1, x_stage;
    static float *ensure(DeviceBuffer<float> &b, size_t n, const char *tag) {
        if (b.size() < n) b = DeviceBuffer<float>(n, tag);
        return b.get();
    }
};

}  // namespace

QwenImage21VaeDecoder::ResBlock QwenImage21VaeDecoder::load_res(const std::string &p, int64_t cin, int64_t cout) {
    ResBlock r;
    r.cin = cin;
    r.cout = cout;
    r.g0 = w_->f32(p + "residual.0.gamma", {cin, 1, 1, 1});
    r.w2 = w_->bf16(p + "residual.2.weight", {cout, cin, 1, 3, 3});
    r.w2_pk = pack_w3x3(r.w2, cin, cout, nullptr);
    r.b2 = w_->f32(p + "residual.2.bias", {cout});
    r.g3 = w_->f32(p + "residual.3.gamma", {cout, 1, 1, 1});
    r.w6 = w_->bf16(p + "residual.6.weight", {cout, cout, 1, 3, 3});
    r.w6_pk = pack_w3x3(r.w6, cout, cout, nullptr);
    r.b6 = w_->f32(p + "residual.6.bias", {cout});
    if (cin != cout) {
        r.w_sc = w_->bf16(p + "shortcut.weight", {cout, cin, 1, 1, 1});
        r.w_sc_pk = pack_w1x1(r.w_sc, cin, cout, nullptr);
        r.b_sc = w_->f32(p + "shortcut.bias", {cout});
    }
    return r;
}

QwenImage21VaeDecoder::QwenImage21VaeDecoder(const std::string &faf_path)
    : w_(std::make_unique<FafDevice>(faf_path)) {
    FAF_CHECK(w_->file().meta("kind") == "qwen_image21_vae_dec",
              "QwenImage21VaeDecoder: expected kind=qwen_image21_vae_dec in ", faf_path);

    conv2_w_ = w_->bf16("conv2.weight", {64, 64, 1, 1, 1});
    conv2_w_pk_ = pack_w1x1(conv2_w_, 64, 64, nullptr);
    conv2_b_ = w_->f32("conv2.bias", {64});
    d_conv1_w_ = w_->bf16("decoder.conv1.weight", {1152, 64, 1, 3, 3});
    d_conv1_w_pk_ = pack_w3x3(d_conv1_w_, 64, 1152, nullptr);
    d_conv1_b_ = w_->f32("decoder.conv1.bias", {1152});

    mid0_ = load_res("decoder.middle.0.", 1152, 1152);
    mid_norm_g_ = w_->f32("decoder.middle.1.norm.gamma", {1152, 1, 1});
    mid_qkv_w_ = w_->bf16("decoder.middle.1.to_qkv.weight", {3456, 1152, 1, 1});
    mid_qkv_w_pk_ = pack_w1x1(mid_qkv_w_, 1152, 3456, nullptr);
    mid_qkv_b_ = w_->f32("decoder.middle.1.to_qkv.bias", {3456});
    mid_proj_w_ = w_->bf16("decoder.middle.1.proj.weight", {1152, 1152, 1, 1});
    mid_proj_w_pk_ = pack_w1x1(mid_proj_w_, 1152, 1152, nullptr);
    mid_proj_b_ = w_->f32("decoder.middle.1.proj.bias", {1152});
    mid2_ = load_res("decoder.middle.2.", 1152, 1152);

    // 5 upsample stages: (cin -> cout, has_upsample, DupUp3D factor_t):
    //   temperal_downsample = [False, True, True, True] -> temperal_upsample = [True, True, True, False]
    //   0: 1152 -> 1152 (x2, ft=2)
    //   1: 1152 -> 1152 (x2, ft=2)
    //   2: 1152 -> 576  (x2, ft=2)
    //   3: 576  -> 288  (x2, ft=1)
    //   4: 288  -> 144  (no upsample)
    struct StageSpec { int64_t cin, cout; bool up; int64_t ft; };
    const StageSpec specs[5] = {
        {1152, 1152, true, 2},
        {1152, 1152, true, 2},
        {1152, 576, true, 2},
        {576, 288, true, 1},
        {288, 144, false, 1},
    };
    stages_.resize(5);
    for (int s = 0; s < 5; ++s) {
        const std::string sp = "decoder.upsamples." + std::to_string(s) + ".upsamples.";
        UpStage &st = stages_[(size_t)s];
        st.in_c = specs[s].cin;
        st.up_c = specs[s].cout;
        st.factor_t = specs[s].ft;
        st.res.push_back(load_res(sp + "0.", specs[s].cin, specs[s].cout));
        st.res.push_back(load_res(sp + "1.", specs[s].cout, specs[s].cout));
        st.res.push_back(load_res(sp + "2.", specs[s].cout, specs[s].cout));
        st.has_upsample = specs[s].up;
        if (st.has_upsample) {
            st.up_w = w_->bf16(sp + "3.resample.1.weight", {st.up_c, st.up_c, 3, 3});
            st.up_w_pk = pack_w3x3(st.up_w, st.up_c, st.up_c, nullptr);
            st.up_b = w_->f32(sp + "3.resample.1.bias", {st.up_c});
        }
    }
    head_g_ = w_->f32("decoder.head.0.gamma", {144, 1, 1, 1});
    head_w_ = w_->bf16("decoder.head.2.weight", {4, 144, 1, 3, 3});
    head_w_pk_ = pack_w3x3(head_w_, 144, 4, nullptr);
    head_b_ = w_->f32("decoder.head.2.bias", {4});
    FAF_HIP_CHECK(hipDeviceSynchronize(), "vae pack_w3x3 sync");
}

void QwenImage21VaeDecoder::run_res_into(const ResBlock &rb, const float *x, float *out,
                                         int64_t H, int64_t W, hipStream_t stream,
                                         VaeProfile *p, void *pool_ptr) {
    auto *pool = static_cast<VaeFloatPool *>(pool_ptr);
    const int64_t hw = H * W;
    // tmpA holds t1 -> t2 -> sc sequentially; tmpB holds h. x and out must not alias tmpA/tmpB.
    const int64_t c_max = std::max(rb.cin, rb.cout);
    float *t1 = VaeFloatPool::ensure(pool->tmpA, (size_t)(c_max * hw), "vae pool tmpA");
    float *h  = VaeFloatPool::ensure(pool->tmpB, (size_t)(rb.cout * hw), "vae pool tmpB");

    { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(x, rb.g0, t1, rb.cin, H, W, kRmsEps, true, stream); }
    timed_conv3x3_pk(t1, rb.w2_pk.get(), rb.b2, h, rb.cin, rb.cout, H, W, stream, p);
    { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(h, rb.g3, t1, rb.cout, H, W, kRmsEps, true, stream); }
    timed_conv3x3_pk(t1, rb.w6_pk.get(), rb.b6, out, rb.cout, rb.cout, H, W, stream, p);

    if (rb.cin != rb.cout) {
        timed_conv1x1_pk(x, rb.w_sc_pk.get(), rb.b_sc, t1, rb.cin, rb.cout, H, W, stream, p);
        ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
        kernels::vae_add_f32(t1, out, out, rb.cout * hw, stream);
    } else {
        ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
        kernels::vae_add_f32(x, out, out, rb.cout * hw, stream);
    }
}

// Helper: supports skipping leading RMSNorm (when already computed by previous fused add+rmsnorm)
// and fusing trailing residual add with next block's RMSNorm when C in {144, 288}.
static void run_res_fused(const auto &rb, const float *x, float *out,
                          int64_t H, int64_t W, hipStream_t stream,
                          VaeProfile *p, VaeFloatPool *pool,
                          bool skip_in_norm, const float *next_norm_g, bool next_norm_silu,
                          float eps) {
    const int64_t hw = H * W;
    const int64_t c_max = std::max(rb.cin, rb.cout);
    float *t1 = VaeFloatPool::ensure(pool->tmpA, (size_t)(c_max * hw), "vae pool tmpA");
    float *h  = VaeFloatPool::ensure(pool->tmpB, (size_t)(rb.cout * hw), "vae pool tmpB");

    if (!skip_in_norm) {
        ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream);
        kernels::vae_rmsnorm_2d_f32(x, rb.g0, t1, rb.cin, H, W, eps, true, stream);
    }
    timed_conv3x3_pk(t1, rb.w2_pk.get(), rb.b2, h, rb.cin, rb.cout, H, W, stream, p);
    { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(h, rb.g3, t1, rb.cout, H, W, eps, true, stream); }
    timed_conv3x3_pk(t1, rb.w6_pk.get(), rb.b6, out, rb.cout, rb.cout, H, W, stream, p);

    const float *add_lhs = x;
    if (rb.cin != rb.cout) {
        timed_conv1x1_pk(x, rb.w_sc_pk.get(), rb.b_sc, t1, rb.cin, rb.cout, H, W, stream, p);
        add_lhs = t1;
    }
    if (next_norm_g && (rb.cout == 144 || rb.cout == 288)) {
        // Note: if add_lhs == t1, wait — a and norm_out MUST not overlap! Use h (dead after conv3x3 w6) when add_lhs == t1?
        // Actually next block reads tmpA as t1 -> write norm_out into h only when add_lhs == t1; wait, caller expects tmpA!
        // Here cin != cout only happens on ri==0 (where we also only fuse if next_norm_g != nullptr),
        // so write sc into h (dead!) when next_norm_g != nullptr && rb.cin != rb.cout!
        float *sc_dst = (rb.cin != rb.cout) ? h : nullptr;
        if (sc_dst) {
            // Re-run into h? Better: caller handles cin != cout by calling add_norm with norm_out=t1!
            // Actually we already wrote sc into t1 above! Write a tiny safe swap if cin != cout:
            ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
            kernels::vae_add_f32(add_lhs, out, out, rb.cout * hw, stream);
            kernels::vae_rmsnorm_2d_f32(out, next_norm_g, t1, rb.cout, H, W, eps, next_norm_silu, stream);
        } else {
            ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
            kernels::vae_add_rmsnorm_2d_f32(add_lhs, out, out, next_norm_g, t1, rb.cout, H, W, eps, next_norm_silu, stream);
        }
    } else {
        ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
        kernels::vae_add_f32(add_lhs, out, out, rb.cout * hw, stream);
    }
}

DeviceBuffer<float> QwenImage21VaeDecoder::run_res(const ResBlock &rb, const float *x,
                                                   int64_t H, int64_t W, hipStream_t stream,
                                                   VaeProfile *p, void *ws_ptr) {
    (void)ws_ptr;
    DeviceBuffer<float> out((size_t)(rb.cout * H * W), "vae rb out");
    VaeFloatPool pool;
    run_res_into(rb, x, out.get(), H, W, stream, p, &pool);
    return out;
}

std::vector<uint8_t> QwenImage21VaeDecoder::decode_rgba(const float *z_nchw_dev,
                                                        int64_t lh, int64_t lw, hipStream_t stream,
                                                        VaeProfile *p,
                                                        std::vector<float> *denorm_out_host) {
    int64_t H = lh, W = lw;
    const int64_t HW = H * W;
    double total_ms = 0.0;
    std::vector<uint8_t> host;
    {
        ScopedGpuTimer tm_all(p ? &total_ms : nullptr, stream);
        // Qwen-Image 2.1 latent_format.process_out: z = z * latents_std + latents_mean (64 channels)
        static const float kLatentsMean[64] = {
             0.5126f,  0.7721f, -0.0631f,  1.3506f, -0.7855f, -2.1025f, -0.3458f,  1.3722f,
             1.8873f, -1.7177f, -0.6510f,  0.2732f,  0.7562f, -0.6163f, -1.0277f,  3.8363f,
             2.0210f,  0.0472f,  0.9320f,  2.0087f,  2.4954f, -0.1391f, -1.4249f,  1.8464f,
            -0.5236f,  1.2826f,  3.7046f, -1.3035f,  2.7286f, -1.4518f, -1.9036f, -1.9955f,
            -0.0342f, -1.0265f, -0.7636f,  3.0555f,  0.0746f, -3.0751f, -0.1076f,  1.7376f,
            -1.0914f, -1.9435f, -0.2784f, -1.3680f,  0.4809f, -0.4433f,  0.3764f,  0.5729f,
            -2.0595f,  1.0960f, -1.3260f, -2.0211f, -5.0179f,  0.5275f,  4.0162f,  1.8505f,
             0.3026f,  1.9373f,  1.4937f,  0.2632f,  0.5547f, -1.7121f, -0.1562f,  0.0304f,
        };
        static const float kLatentsStd[64] = {
            3.2001f, 3.2936f, 3.4321f, 3.0091f, 3.1061f, 4.0379f, 4.0705f, 3.7910f,
            3.0785f, 3.6500f, 3.9308f, 3.0904f, 2.8778f, 3.7675f, 3.7320f, 5.0756f,
            3.2864f, 4.0397f, 3.1317f, 4.0443f, 2.9249f, 3.9454f, 3.0988f, 4.2489f,
            3.4896f, 3.8513f, 3.9323f, 3.4719f, 3.7498f, 4.2830f, 3.5694f, 4.2467f,
            3.9037f, 3.2947f, 5.0770f, 3.5075f, 3.2700f, 3.4767f, 2.8063f, 5.1125f,
            3.5327f, 4.7833f, 3.1286f, 4.1819f, 3.8527f, 3.8312f, 3.5605f, 4.3875f,
            3.9624f, 4.0168f, 3.5643f, 4.0550f, 5.5614f, 4.2963f, 4.4080f, 3.4959f,
            3.8747f, 3.7608f, 3.5735f, 3.1490f, 3.7662f, 3.6746f, 3.4563f, 3.8161f,
        };
        DeviceBuffer<float> z_un((size_t)(64 * HW), "vae z_un");
        {
            ScopedGpuTimer tm(p ? &p->denorm_ms : nullptr, stream);
            std::vector<float> zh((size_t)(64 * HW));
            FAF_HIP_CHECK(hipMemcpyAsync(zh.data(), z_nchw_dev, zh.size() * 4, hipMemcpyDeviceToHost, stream), "vae z D2H");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "vae z sync");
            for (int64_t c = 0; c < 64; ++c) {
                const float st = kLatentsStd[c], mn = kLatentsMean[c];
                for (int64_t i = 0; i < HW; ++i) zh[(size_t)(c * HW + i)] = std::fmaf(zh[(size_t)(c * HW + i)], st, mn);
            }
            if (denorm_out_host) *denorm_out_host = zh;
            FAF_HIP_CHECK(hipMemcpyAsync(z_un.get(), zh.data(), zh.size() * 4, hipMemcpyHostToDevice, stream), "vae z_un H2D");
        }

        VaeFloatPool pool;
        float *x0_p = VaeFloatPool::ensure(pool.x0, (size_t)(1152 * H * W), "vae pool x0");
        float *x1_p = VaeFloatPool::ensure(pool.x1, (size_t)(1152 * H * W), "vae pool x1");
        float *z1_p = VaeFloatPool::ensure(pool.tmpA, (size_t)(64 * H * W), "vae pool tmpA");
        timed_conv1x1_pk(z_un.get(), conv2_w_pk_.get(), conv2_b_, z1_p, 64, 64, H, W, stream, p);
        timed_conv3x3_pk(z1_p, d_conv1_w_pk_.get(), d_conv1_b_, x0_p, 64, 1152, H, W, stream, p);

        // middle.0 -> middle.1 (self-attn) -> middle.2
        int cur_slot = 0;  // 0 -> pool.x0, 1 -> pool.x1
        run_res_into(mid0_, x0_p, x1_p, H, W, stream, p, &pool);
        cur_slot = 1;
        {
            float *cur_x = pool.x1.get();
            float *ap = pool.x0.get();
            float *xn = VaeFloatPool::ensure(pool.tmpA, (size_t)(1152 * H * W), "vae pool tmpA");
            float *qkv = VaeFloatPool::ensure(pool.tmpB, (size_t)(3456 * H * W), "vae pool tmpB");
            { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(cur_x, mid_norm_g_, xn, 1152, H, W, kRmsEps, false, stream); }
            timed_conv1x1_pk(xn, mid_qkv_w_pk_.get(), mid_qkv_b_, qkv, 1152, 3456, H, W, stream, p);
            { ScopedGpuTimer tm(p ? &p->mid_attn_ms : nullptr, stream); run_mid_attn_fast(qkv, xn, 1152, H * W, stream, pool.x_stage); }
            timed_conv1x1_pk(xn, mid_proj_w_pk_.get(), mid_proj_b_, ap, 1152, 1152, H, W, stream, p);
            { ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream); kernels::vae_add_f32(cur_x, ap, cur_x, 1152 * H * W, stream); }
        }
        run_res_into(mid2_, pool.x1.get(), pool.x0.get(), H, W, stream, p, &pool);
        cur_slot = 0;

        // 5 upsample stages (stages 0..3 include parameter-free DupUp3D residual shortcut; zero-copy buffer swap!)
        for (size_t s = 0; s < stages_.size(); ++s) {
            const UpStage &st = stages_[s];
            const float *stage_in = nullptr;
            if (st.has_upsample) {
                std::swap(pool.x_stage, cur_slot == 0 ? pool.x0 : pool.x1);
                stage_in = pool.x_stage.get();
                // Pre-size ping-pong pair cleanly; ri=0 reads stage_in into x0, ri=1 x0->x1, ri=2 x1->x0.
                float *b0 = VaeFloatPool::ensure(pool.x0, (size_t)(st.up_c * H * W), "vae pool x0");
                float *b1 = VaeFloatPool::ensure(pool.x1, (size_t)(st.up_c * H * W), "vae pool x1");
                const bool fuse_stage = (st.up_c == 288);
                run_res_fused(st.res[0], stage_in, b0, H, W, stream, p, &pool, false, fuse_stage ? st.res[1].g0 : nullptr, true, kRmsEps);
                run_res_fused(st.res[1], b0, b1, H, W, stream, p, &pool, fuse_stage, fuse_stage ? st.res[2].g0 : nullptr, true, kRmsEps);
                run_res_fused(st.res[2], b1, b0, H, W, stream, p, &pool, fuse_stage, nullptr, false, kRmsEps);
                int64_t H2 = H * 2, W2 = W * 2;
                float *up = VaeFloatPool::ensure(pool.tmpA, (size_t)(st.up_c * H2 * W2), "vae pool tmpA");
                float *upc = VaeFloatPool::ensure(pool.x1, (size_t)(st.up_c * H2 * W2), "vae pool x1");
                { ScopedGpuTimer tm(p ? &p->upsample_ms : nullptr, stream); kernels::vae_upsample2x_f32(b0, up, st.up_c, H, W, stream); }
                timed_conv3x3_pk(up, st.up_w_pk.get(), st.up_b, upc, st.up_c, st.up_c, H2, W2, stream, p);
                { ScopedGpuTimer tm(p ? &p->dup_up_ms : nullptr, stream); kernels::vae_dup_up2x_add_f32(stage_in, upc, st.in_c, st.up_c, H, W, st.factor_t, stream); }
                cur_slot = 1;
                H = H2;
                W = W2;
            } else {
                // Stage 4 (no upsample, C=144): fuse add+rmsnorm across ri=0->1, ri=1->2, ri=2->head!
                const bool fuse_stage = (st.up_c == 144);
                for (size_t ri = 0; ri < st.res.size(); ++ri) {
                    int nxt_slot = 1 - cur_slot;
                    float *nxt_p = VaeFloatPool::ensure(nxt_slot == 0 ? pool.x0 : pool.x1, (size_t)(st.up_c * H * W),
                                                        nxt_slot == 0 ? "vae pool x0" : "vae pool x1");
                    const float *cur_p = (cur_slot == 0 ? pool.x0 : pool.x1).get();
                    const float *next_g = nullptr;
                    if (fuse_stage) next_g = (ri + 1 < st.res.size()) ? st.res[ri + 1].g0 : head_g_;
                    run_res_fused(st.res[ri], cur_p, nxt_p, H, W, stream, p, &pool, fuse_stage && ri > 0, next_g, true, kRmsEps);
                    cur_slot = nxt_slot;
                }
            }
        }

        // head: RMSNorm + SiLU (already computed by Stage 4 ri=2 when up_c==144) -> 3x3 Conv(144 -> 4 RGBA)
        const float *cur_x = (cur_slot == 0 ? pool.x0 : pool.x1).get();
        float *hn = VaeFloatPool::ensure(pool.tmpA, (size_t)(144 * H * W), "vae pool tmpA");
        float *rgba_f = VaeFloatPool::ensure(pool.tmpB, (size_t)(4 * H * W), "vae pool tmpB");
        DeviceBuffer<uint8_t> rgba_u8((size_t)(4 * H * W), "vae rgba_u8");
        if (stages_.back().up_c != 144) {
            ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream);
            kernels::vae_rmsnorm_2d_f32(cur_x, head_g_, hn, 144, H, W, kRmsEps, true, stream);
        }
        timed_conv3x3_pk(hn, head_w_pk_.get(), head_b_, rgba_f, 144, 4, H, W, stream, p);
        { ScopedGpuTimer tm(p ? &p->rgba_pack_ms : nullptr, stream); kernels::vae_nchw_to_rgba_u8(rgba_f, rgba_u8.get(), H, W, stream); }

        host.resize((size_t)(4 * H * W));
        FAF_HIP_CHECK(hipMemcpyAsync(host.data(), rgba_u8.get(), host.size(), hipMemcpyDeviceToHost, stream),
                      "vae rgba D2H");
        FAF_HIP_CHECK(hipStreamSynchronize(stream), "vae sync");
    }
    if (p) p->total_ms = total_ms;
    return host;
}

bool QwenImage21VaeDecoder::save_png(const std::string &path, const uint8_t *rgba, int width, int height) {
    // zlib-ng stored blocks (level=0, filter=0): ~1 ms vs 41 ms, 100% lossless byte-exact RGBA PNG.
    stbi_write_png_compression_level = 0;
    stbi_write_force_png_filter = 0;
    return stbi_write_png(path.c_str(), width, height, 4, rgba, width * 4) != 0;
}

}  // namespace faf
