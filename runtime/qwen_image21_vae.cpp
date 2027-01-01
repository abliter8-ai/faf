#include "runtime/qwen_image21_vae.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "third_party/stb/stb_image_write.h"

#include <algorithm>
#include <cmath>
#include <string>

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

void run_mid_attn_fast(const float *qkv, float *out, int64_t C, int64_t HW, hipStream_t stream) {
    if (C % 64 != 0 || HW % 64 != 0 || C < 64 || HW < 64) {
        kernels::vae_mid_attn_f32(qkv, out, C, HW, stream);
        return;
    }
    constexpr int64_t kStrip = 512;
    const int64_t n = C * HW;
    DeviceBuffer<uint16_t> q_hi((size_t)n, "ma qh"), q_lo((size_t)n, "ma ql");
    DeviceBuffer<uint16_t> k_hi((size_t)n, "ma kh"), k_lo((size_t)n, "ma kl");
    DeviceBuffer<uint16_t> vt_hi((size_t)n, "ma vh"), vt_lo((size_t)n, "ma vl");
    kernels::vae_qkv_split_bf16x2(qkv, q_hi.get(), q_lo.get(), k_hi.get(), k_lo.get(),
                                  vt_hi.get(), vt_lo.get(), C, HW, stream);

    const int64_t s_max = std::min<int64_t>(kStrip, HW);
    DeviceBuffer<float> s1((size_t)(s_max * HW), "ma s1"), s2((size_t)(s_max * HW), "ma s2"), s3((size_t)(s_max * HW), "ma s3");
    DeviceBuffer<uint16_t> p_hi((size_t)(s_max * HW), "ma ph"), p_lo((size_t)(s_max * HW), "ma pl");
    DeviceBuffer<float> o1((size_t)(s_max * C), "ma o1"), o2((size_t)(s_max * C), "ma o2"), o3((size_t)(s_max * C), "ma o3");
    const float scale = 1.0f / std::sqrt((float)C);

    for (int64_t m0 = 0; m0 < HW; m0 += kStrip) {
        const int64_t ms = std::min<int64_t>(kStrip, HW - m0);
        kernels::linear_bf16w_wmma(q_hi.get() + m0 * C, k_hi.get(), s1.get(), ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(q_lo.get() + m0 * C, k_hi.get(), s2.get(), ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(q_hi.get() + m0 * C, k_lo.get(), s3.get(), ms, HW, C, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::vae_softmax_sum3_bf16x2(s1.get(), s2.get(), s3.get(), p_hi.get(), p_lo.get(), ms, HW, scale, stream);
        kernels::linear_bf16w_wmma(p_hi.get(), vt_hi.get(), o1.get(), ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(p_lo.get(), vt_hi.get(), o2.get(), ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::linear_bf16w_wmma(p_hi.get(), vt_lo.get(), o3.get(), ms, C, HW, kernels::Act::BF16, kernels::Act::F32, stream);
        kernels::vae_scatter_sum3_f32(o1.get(), o2.get(), o3.get(), out, C, HW, m0, ms, stream);
    }
}

// Per-decode grow-on-demand float buffer pool: eliminates ~325 ms of hipMalloc/hipFree GTT churn
// across 17 ResBlocks + 4 upsamples + head while keeping zero persistent VRAM between images.
struct VaeFloatPool {
    DeviceBuffer<float> t1, h, t2, sc, x0, x1, x_stage, up;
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
    float *t1 = VaeFloatPool::ensure(pool->t1, (size_t)(rb.cin * hw), "vae pool t1");
    float *h  = VaeFloatPool::ensure(pool->h,  (size_t)(rb.cout * hw), "vae pool h");
    float *t2 = VaeFloatPool::ensure(pool->t2, (size_t)(rb.cout * hw), "vae pool t2");

    { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(x, rb.g0, t1, rb.cin, H, W, kRmsEps, true, stream); }
    timed_conv3x3_pk(t1, rb.w2_pk.get(), rb.b2, h, rb.cin, rb.cout, H, W, stream, p);
    { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(h, rb.g3, t2, rb.cout, H, W, kRmsEps, true, stream); }
    timed_conv3x3_pk(t2, rb.w6_pk.get(), rb.b6, out, rb.cout, rb.cout, H, W, stream, p);

    if (rb.cin != rb.cout) {
        float *sc = VaeFloatPool::ensure(pool->sc, (size_t)(rb.cout * hw), "vae pool sc");
        timed_conv1x1_pk(x, rb.w_sc_pk.get(), rb.b_sc, sc, rb.cin, rb.cout, H, W, stream, p);
        ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
        kernels::vae_add_f32(sc, out, out, rb.cout * hw, stream);
    } else {
        ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream);
        kernels::vae_add_f32(x, out, out, rb.cout * hw, stream);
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
                for (int64_t i = 0; i < HW; ++i) zh[(size_t)(c * HW + i)] = zh[(size_t)(c * HW + i)] * st + mn;
            }
            if (denorm_out_host) *denorm_out_host = zh;
            FAF_HIP_CHECK(hipMemcpyAsync(z_un.get(), zh.data(), zh.size() * 4, hipMemcpyHostToDevice, stream), "vae z_un H2D");
        }

        VaeFloatPool pool;
        float *x0_p = VaeFloatPool::ensure(pool.x0, (size_t)(1152 * H * W), "vae pool x0");
        float *x1_p = VaeFloatPool::ensure(pool.x1, (size_t)(1152 * H * W), "vae pool x1");
        float *z1_p = VaeFloatPool::ensure(pool.t1, (size_t)(64 * H * W), "vae pool z1");
        timed_conv1x1_pk(z_un.get(), conv2_w_pk_.get(), conv2_b_, z1_p, 64, 64, H, W, stream, p);
        timed_conv3x3_pk(z1_p, d_conv1_w_pk_.get(), d_conv1_b_, x0_p, 64, 1152, H, W, stream, p);

        // middle.0 -> middle.1 (self-attn) -> middle.2
        float *cur_x = x0_p, *nxt_x = x1_p;
        run_res_into(mid0_, cur_x, nxt_x, H, W, stream, p, &pool);
        std::swap(cur_x, nxt_x);
        {
            float *xn = VaeFloatPool::ensure(pool.t1, (size_t)(1152 * H * W), "vae pool xn");
            float *qkv = VaeFloatPool::ensure(pool.h, (size_t)(3456 * H * W), "vae pool qkv");
            float *ao = VaeFloatPool::ensure(pool.t2, (size_t)(1152 * H * W), "vae pool ao");
            float *ap = VaeFloatPool::ensure(pool.sc, (size_t)(1152 * H * W), "vae pool ap");
            { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(cur_x, mid_norm_g_, xn, 1152, H, W, kRmsEps, false, stream); }
            timed_conv1x1_pk(xn, mid_qkv_w_pk_.get(), mid_qkv_b_, qkv, 1152, 3456, H, W, stream, p);
            { ScopedGpuTimer tm(p ? &p->mid_attn_ms : nullptr, stream); run_mid_attn_fast(qkv, ao, 1152, H * W, stream); }
            timed_conv1x1_pk(ao, mid_proj_w_pk_.get(), mid_proj_b_, ap, 1152, 1152, H, W, stream, p);
            { ScopedGpuTimer tm(p ? &p->add_ms : nullptr, stream); kernels::vae_add_f32(cur_x, ap, cur_x, 1152 * H * W, stream); }
        }
        run_res_into(mid2_, cur_x, nxt_x, H, W, stream, p, &pool);
        std::swap(cur_x, nxt_x);

        // 5 upsample stages (stages 0..3 include parameter-free DupUp3D residual shortcut)
        for (size_t s = 0; s < stages_.size(); ++s) {
            const UpStage &st = stages_[s];
            const float *stage_in = cur_x;
            if (st.has_upsample) {
                float *si = VaeFloatPool::ensure(pool.x_stage, (size_t)(st.in_c * H * W), "vae pool stage_in");
                FAF_HIP_CHECK(hipMemcpyAsync(si, cur_x, (size_t)(st.in_c * H * W) * 4, hipMemcpyDeviceToDevice, stream), "vae save stage_in");
                stage_in = si;
            }
            for (size_t ri = 0; ri < st.res.size(); ++ri) {
                nxt_x = (cur_x == VaeFloatPool::ensure(pool.x0, (size_t)(st.up_c * H * W), "vae pool x0"))
                        ? VaeFloatPool::ensure(pool.x1, (size_t)(st.up_c * H * W), "vae pool x1")
                        : VaeFloatPool::ensure(pool.x0, (size_t)(st.up_c * H * W), "vae pool x0");
                // Guard: if ensure() reallocated pool.x0/x1 above, stage_in was already saved in pool.x_stage (when has_upsample).
                // On ri == 0 when has_upsample, read from stage_in (never invalidated by x0/x1 grow)!
                const float *in_p = (ri == 0 && st.has_upsample) ? stage_in : cur_x;
                // Note: ensure both x0/x1 BEFORE reading cur_x if ri > 0 (they were already >= st.up_c*H*W from ri == 0!)
                run_res_into(st.res[ri], in_p, nxt_x, H, W, stream, p, &pool);
                cur_x = nxt_x;
            }
            if (st.has_upsample) {
                int64_t H2 = H * 2, W2 = W * 2;
                float *up = VaeFloatPool::ensure(pool.up, (size_t)(st.up_c * H2 * W2), "vae pool up");
                float *upc = (cur_x == pool.x0.get())
                             ? VaeFloatPool::ensure(pool.x1, (size_t)(st.up_c * H2 * W2), "vae pool x1")
                             : VaeFloatPool::ensure(pool.x0, (size_t)(st.up_c * H2 * W2), "vae pool x0");
                // Re-read cur_x safely: if upc grew the OTHER slot, cur_x is still valid!
                { ScopedGpuTimer tm(p ? &p->upsample_ms : nullptr, stream); kernels::vae_upsample2x_f32(cur_x, up, st.up_c, H, W, stream); }
                timed_conv3x3_pk(up, st.up_w_pk.get(), st.up_b, upc, st.up_c, st.up_c, H2, W2, stream, p);
                { ScopedGpuTimer tm(p ? &p->dup_up_ms : nullptr, stream); kernels::vae_dup_up2x_add_f32(stage_in, upc, st.in_c, st.up_c, H, W, st.factor_t, stream); }
                cur_x = upc;
                H = H2;
                W = W2;
            }
        }

        // head: RMSNorm + SiLU -> 3x3 Conv(144 -> 4 RGBA)
        float *hn = VaeFloatPool::ensure(pool.t1, (size_t)(144 * H * W), "vae pool hn");
        float *rgba_f = VaeFloatPool::ensure(pool.h, (size_t)(4 * H * W), "vae pool rgba_f");
        DeviceBuffer<uint8_t> rgba_u8((size_t)(4 * H * W), "vae rgba_u8");
        { ScopedGpuTimer tm(p ? &p->norm_ms : nullptr, stream); kernels::vae_rmsnorm_2d_f32(cur_x, head_g_, hn, 144, H, W, kRmsEps, true, stream); }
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
    stbi_write_png_compression_level = 1;
    return stbi_write_png(path.c_str(), width, height, 4, rgba, width * 4) != 0;
}

// Per-decode grow-on-demand float buffer pool: eliminates ~325 ms of hipMalloc/hipFree GTT churn
// across 17 ResBlocks + 4 upsamples + head while keeping zero persistent VRAM between images.
struct VaeFloatPool {
    DeviceBuffer<float> t1, h, t2, sc, x0, x1, x_stage, up;
    static float *ensure(DeviceBuffer<float> &b, size_t n, const char *tag) {
        if (b.size() < n) b = DeviceBuffer<float>(n, tag);
        return b.get();
    }
};

}  // namespace faf
