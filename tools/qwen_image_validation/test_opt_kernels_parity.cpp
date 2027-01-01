// Standalone offline kernel numerical parity test (outside production runtime).
// Verifies exactness of bf16x2 (hi+lo) WMMA replacements vs scalar FP32 reference kernels
// across: (1) DiT block-causal attention (uncached + cached prefix),
//         (2) VAE 3x3 conv (1-term BF16 vs 2-term bf16x2 vs scalar FP32),
//         (3) VAE middle self-attention (bf16x2 WMMA vs scalar FP32).

#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"
#include "runtime/device_buffer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

void report(const char *name, const std::vector<float> &ref, const std::vector<float> &tst) {
    double max_abs = 0.0, dot = 0.0, rn = 0.0, tn = 0.0, dn = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double r = ref[i], t = tst[i], d = t - r;
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        dot += r * t;
        rn += r * r;
        tn += t * t;
        dn += d * d;
    }
    double rel_l2 = std::sqrt(dn) / (std::sqrt(rn) + 1e-30);
    double cos = dot / (std::sqrt(rn * tn) + 1e-30);
    std::printf("%-42s max_abs=%-11.6g rel_l2=%-11.6g cos=%.8f\n", name, max_abs, rel_l2, cos);
}

std::vector<float> bf16_vec_to_f32(const std::vector<uint16_t> &v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32(v[i]);
    return o;
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    hipStream_t s = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&s), "stream");

    // 1. DiT block-causal attention (P=33 non-aligned, I=144 non-16-aligned edge test, H=4, D=128)
    {
        const int64_t P = 33, I = 144, H = 4, D = 128, N = P + I;
        std::vector<uint16_t> qh(N * H * D), kh(N * H * D), vh(N * H * D);
        for (size_t i = 0; i < qh.size(); ++i) {
            qh[i] = f32_to_bf16(nd(rng) * 0.8f);
            kh[i] = f32_to_bf16(nd(rng) * 0.8f);
            vh[i] = f32_to_bf16(nd(rng) * 0.5f);
        }
        faf::DeviceBuffer<uint16_t> q(qh.size(), "q"), k(kh.size(), "k"), v(vh.size(), "v");
        faf::DeviceBuffer<uint16_t> o_ref(qh.size(), "or"), o_opt(qh.size(), "oo");
        FAF_HIP_CHECK(hipMemcpy(q.get(), qh.data(), qh.size() * 2, hipMemcpyHostToDevice), "q");
        FAF_HIP_CHECK(hipMemcpy(k.get(), kh.data(), kh.size() * 2, hipMemcpyHostToDevice), "k");
        FAF_HIP_CHECK(hipMemcpy(v.get(), vh.data(), vh.size() * 2, hipMemcpyHostToDevice), "v");

        // Uncached: causal text + bidirectional image
        faf::kernels::qi_block_causal_attn_bf16_ref(q.get(), k.get(), v.get(), nullptr, nullptr, o_ref.get(), P, I, H, false, s);
        faf::kernels::qi_block_causal_attn_bf16(q.get(), k.get(), v.get(), nullptr, nullptr, o_opt.get(), P, I, H, false, s);
        FAF_HIP_CHECK(hipStreamSynchronize(s), "attn uncached sync");
        std::vector<uint16_t> hr(qh.size()), ho(qh.size());
        FAF_HIP_CHECK(hipMemcpy(hr.data(), o_ref.get(), hr.size() * 2, hipMemcpyDeviceToHost), "hr");
        FAF_HIP_CHECK(hipMemcpy(ho.data(), o_opt.get(), ho.size() * 2, hipMemcpyDeviceToHost), "ho");
        report("DiT attn uncached (P=33,I=144,bf16x2)", bf16_vec_to_f32(hr), bf16_vec_to_f32(ho));

        // Cached: prefix KV separate + image only
        faf::DeviceBuffer<uint16_t> ck(P * H * D, "ck"), cv(P * H * D, "cv");
        faf::DeviceBuffer<uint16_t> qi(I * H * D, "qi"), ki(I * H * D, "ki"), vi(I * H * D, "vi");
        faf::DeviceBuffer<uint16_t> ocr(I * H * D, "ocr"), oco(I * H * D, "oco");
        FAF_HIP_CHECK(hipMemcpy(ck.get(), k.get(), P * H * D * 2, hipMemcpyDeviceToDevice), "ck");
        FAF_HIP_CHECK(hipMemcpy(cv.get(), v.get(), P * H * D * 2, hipMemcpyDeviceToDevice), "cv");
        FAF_HIP_CHECK(hipMemcpy(qi.get(), q.get() + P * H * D, I * H * D * 2, hipMemcpyDeviceToDevice), "qi");
        FAF_HIP_CHECK(hipMemcpy(ki.get(), k.get() + P * H * D, I * H * D * 2, hipMemcpyDeviceToDevice), "ki");
        FAF_HIP_CHECK(hipMemcpy(vi.get(), v.get() + P * H * D, I * H * D * 2, hipMemcpyDeviceToDevice), "vi");
        faf::kernels::qi_block_causal_attn_bf16_ref(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ocr.get(), P, I, H, true, s);
        faf::kernels::qi_block_causal_attn_bf16(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), oco.get(), P, I, H, true, s);
        FAF_HIP_CHECK(hipStreamSynchronize(s), "attn cached sync");
        std::vector<uint16_t> hcr(I * H * D), hco(I * H * D);
        FAF_HIP_CHECK(hipMemcpy(hcr.data(), ocr.get(), hcr.size() * 2, hipMemcpyDeviceToHost), "hcr");
        FAF_HIP_CHECK(hipMemcpy(hco.data(), oco.get(), hco.size() * 2, hipMemcpyDeviceToHost), "hco");
        report("DiT attn cached   (P=33,I=144,bf16x2)", bf16_vec_to_f32(hcr), bf16_vec_to_f32(hco));

        // Cache invariance + slice-matched FP32 reference check:
        std::vector<float> ref_all = bf16_vec_to_f32(hr);
        std::vector<float> opt_all = bf16_vec_to_f32(ho);
        std::vector<float> ref_txt(ref_all.begin(), ref_all.begin() + P * H * D);
        std::vector<float> opt_txt(opt_all.begin(), opt_all.begin() + P * H * D);
        std::vector<float> ref_img(ref_all.begin() + P * H * D, ref_all.end());
        std::vector<float> opt_img(opt_all.begin() + P * H * D, opt_all.end());
        std::vector<float> cref_img = bf16_vec_to_f32(hcr);
        std::vector<float> copt_img = bf16_vec_to_f32(hco);
        report("DiT attn uncached[0:P] text (vs ref)", ref_txt, opt_txt);
        report("DiT attn uncached[P:]  img  (vs ref)", ref_img, opt_img);
        report("DiT attn cached        img  (vs ref)", cref_img, copt_img);
        report("DiT attn ref  cache on vs off (img)", ref_img, cref_img);
        report("DiT attn WMMA cache on vs off (img)", opt_img, copt_img);
    }

    // 2. VAE 3x3 conv (Cin=144 non-64-aligned K_raw=1296 -> K_pad=1344, Cout=144, H=W=16)
    {
        const int64_t Cin = 144, Cout = 144, H = 16, W = 16, kh = 3, kw = 3, pad = 1;
        const int64_t K_raw = Cin * 9, K_pad = (K_raw + 63) & ~63LL, M = H * W;
        std::vector<float> xh(Cin * H * W), bh(Cout);
        std::vector<uint16_t> wh(Cout * K_raw);
        for (auto &v : xh) v = nd(rng) * 2.0f;
        for (auto &v : bh) v = nd(rng) * 0.1f;
        for (auto &v : wh) v = f32_to_bf16(nd(rng) * 0.05f);

        faf::DeviceBuffer<float> x(xh.size(), "x"), b(bh.size(), "b"), y_ref(Cout * M, "yr");
        faf::DeviceBuffer<uint16_t> w(wh.size(), "w"), w_pad(Cout * K_pad, "wp");
        faf::DeviceBuffer<uint16_t> ch(M * K_pad, "ch"), cl(M * K_pad, "cl");
        faf::DeviceBuffer<float> yh(M * Cout, "yh"), yl(M * Cout, "yl"), z0(M * Cout, "z0");
        faf::DeviceBuffer<float> y1(Cout * M, "y1"), y2(Cout * M, "y2");
        FAF_HIP_CHECK(hipMemcpy(x.get(), xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "x");
        FAF_HIP_CHECK(hipMemcpy(b.get(), bh.data(), bh.size() * 4, hipMemcpyHostToDevice), "b");
        FAF_HIP_CHECK(hipMemcpy(w.get(), wh.data(), wh.size() * 2, hipMemcpyHostToDevice), "w");
        FAF_HIP_CHECK(hipMemset(z0.get(), 0, z0.size() * 4), "z0");

        faf::kernels::vae_conv2d_bf16w_f32(x.get(), w.get(), b.get(), y_ref.get(), Cin, Cout, H, W, kh, kw, pad, s);
        faf::kernels::vae_pad_w_bf16(w.get(), w_pad.get(), Cout, K_raw, K_pad, s);
        faf::kernels::vae_im2col_f32_to_bf16x2(x.get(), ch.get(), cl.get(), Cin, H, W, kh, kw, pad, 0, H, K_pad, s);
        faf::kernels::linear_bf16w_wmma(ch.get(), w_pad.get(), yh.get(), M, Cout, K_pad, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::linear_bf16w_wmma(cl.get(), w_pad.get(), yl.get(), M, Cout, K_pad, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::vae_scatter_sum_bias_f32(yh.get(), z0.get(), b.get(), y1.get(), Cout, H, W, 0, H, s);
        faf::kernels::vae_scatter_sum_bias_f32(yh.get(), yl.get(), b.get(), y2.get(), Cout, H, W, 0, H, s);
        FAF_HIP_CHECK(hipStreamSynchronize(s), "conv sync");

        std::vector<float> hr(Cout * M), h1(Cout * M), h2(Cout * M);
        FAF_HIP_CHECK(hipMemcpy(hr.data(), y_ref.get(), hr.size() * 4, hipMemcpyDeviceToHost), "hr");
        FAF_HIP_CHECK(hipMemcpy(h1.data(), y1.get(), h1.size() * 4, hipMemcpyDeviceToHost), "h1");
        FAF_HIP_CHECK(hipMemcpy(h2.data(), y2.get(), h2.size() * 4, hipMemcpyDeviceToHost), "h2");
        report("VAE conv3x3 1-term BF16 (vs FP32 ref)", hr, h1);
        report("VAE conv3x3 2-term bf16x2 (vs FP32 ref)", hr, h2);
    }

    // 3. VAE mid_attn (C=128, HW=128 for fast unit test vs scalar FP32)
    {
        const int64_t C = 128, HW = 128;
        std::vector<float> qkvh(3 * C * HW);
        for (auto &v : qkvh) v = nd(rng) * 0.5f;
        faf::DeviceBuffer<float> qkv(qkvh.size(), "qkv"), oref(C * HW, "or"), oopt(C * HW, "oo");
        FAF_HIP_CHECK(hipMemcpy(qkv.get(), qkvh.data(), qkvh.size() * 4, hipMemcpyHostToDevice), "qkv");
        faf::kernels::vae_mid_attn_f32(qkv.get(), oref.get(), C, HW, s);

        faf::DeviceBuffer<uint16_t> qh(C * HW, "qh"), ql(C * HW, "ql"), kh(C * HW, "kh"), kl(C * HW, "kl"), vh(C * HW, "vh"), vl(C * HW, "vl");
        faf::DeviceBuffer<float> s1(HW * HW, "s1"), s2(HW * HW, "s2"), s3(HW * HW, "s3");
        faf::DeviceBuffer<uint16_t> ph(HW * HW, "ph"), pl(HW * HW, "pl");
        faf::DeviceBuffer<float> o1(HW * C, "o1"), o2(HW * C, "o2"), o3(HW * C, "o3");
        faf::kernels::vae_qkv_split_bf16x2(qkv.get(), qh.get(), ql.get(), kh.get(), kl.get(), vh.get(), vl.get(), C, HW, s);
        faf::kernels::linear_bf16w_wmma(qh.get(), kh.get(), s1.get(), HW, HW, C, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::linear_bf16w_wmma(ql.get(), kh.get(), s2.get(), HW, HW, C, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::linear_bf16w_wmma(qh.get(), kl.get(), s3.get(), HW, HW, C, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::vae_softmax_sum3_bf16x2(s1.get(), s2.get(), s3.get(), ph.get(), pl.get(), HW, HW, 1.0f / std::sqrt((float)C), s);
        faf::kernels::linear_bf16w_wmma(ph.get(), vh.get(), o1.get(), HW, C, HW, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::linear_bf16w_wmma(pl.get(), vh.get(), o2.get(), HW, C, HW, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::linear_bf16w_wmma(ph.get(), vl.get(), o3.get(), HW, C, HW, faf::kernels::Act::BF16, faf::kernels::Act::F32, s);
        faf::kernels::vae_scatter_sum3_f32(o1.get(), o2.get(), o3.get(), oopt.get(), C, HW, 0, HW, s);
        FAF_HIP_CHECK(hipStreamSynchronize(s), "ma sync");

        std::vector<float> hr(C * HW), ho(C * HW);
        FAF_HIP_CHECK(hipMemcpy(hr.data(), oref.get(), hr.size() * 4, hipMemcpyDeviceToHost), "hr");
        FAF_HIP_CHECK(hipMemcpy(ho.data(), oopt.get(), ho.size() * 4, hipMemcpyDeviceToHost), "ho");
        report("VAE mid_attn bf16x2 (vs FP32 ref)", hr, ho);
    }
    FAF_HIP_CHECK(hipStreamDestroy(s), "destroy");
    return 0;
}
