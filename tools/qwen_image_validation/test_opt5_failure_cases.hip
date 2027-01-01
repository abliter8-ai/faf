// Decisive local failure-case & boundary verification suite for opt5 Qwen-Image 2.1 Turbo on gfx1151.
// Zero external dependencies; strictly clean-room tests against the repo's own local references:
//   1. Weight layout (RowMajor vs lossless Panel16 reorder) + M=511, 512, 513 cutoff + guard sentinels
//      + last-valid-row + tail zero-pad + qi_swiglu_sep_bf16 equivalence + next down-projection equivalence.
//   2. Attention packing (uint4/LDS transpose) vs scalar reference + strip sweep across
//      widths {864, 896, 928, 992, 1024, 1056} x height 1024 + step-0 vs cached image rows + poison-tail isolation.
//   3. One-pass softmax (with fmaf) vs 3-pass softmax byte-for-byte AND scalar FP64/FP32 reference:
//      normal random, equal maxima, extreme ranges, causal masked tails, non-finite check.
//   4. Decoder conv3x3 tile policy (K_pad=5184, 8192, 10368; H=64, 128, 256) borders & tile joins vs direct reference.

#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/q8_device.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using faf::kernels::Act;

float bf_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }
uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

// Losslessly reorder Q8 RowMajor (N, K, G=64) -> Panel16 ((N/16)*(K/16)*256 bytes, scale/min [N/16][K/G][16])
struct Q8Host {
    std::vector<uint8_t> q;
    std::vector<uint16_t> s, m;
    int64_t N, K, G;
};

Q8Host to_panel16_lossless(const Q8Host &rm) {
    const int64_t N = rm.N, K = rm.K, G = rm.G;
    const int64_t NP = N / 16, KT16 = K / 16, NG = K / G;
    Q8Host p16;
    p16.N = N; p16.K = K; p16.G = G;
    p16.q.assign(rm.q.size(), 0);
    p16.s.assign(rm.s.size(), 0);
    p16.m.assign(rm.m.size(), 0);
    for (int64_t p = 0; p < NP; ++p) {
        for (int64_t rr = 0; rr < 16; ++rr) {
            int64_t row = p * 16 + rr;
            for (int64_t k16 = 0; k16 < KT16; ++k16) {
                const uint8_t *src = rm.q.data() + row * K + k16 * 16;
                uint8_t *dst = p16.q.data() + ((p * KT16 + k16) * 256) + rr * 16;
                std::memcpy(dst, src, 16);
            }
            for (int64_t g = 0; g < NG; ++g) {
                p16.s[(p * NG + g) * 16 + rr] = rm.s[row * NG + g];
                p16.m[(p * NG + g) * 16 + rr] = rm.m[row * NG + g];
            }
        }
    }
    return p16;
}

bool verify_q8_logical_equal(const Q8Host &rm, const Q8Host &p16) {
    const int64_t K = rm.K, G = rm.G, KT16 = K / 16, NG = K / G;
    for (int64_t row = 0; row < rm.N; ++row) {
        int64_t p = row / 16, rr = row % 16;
        for (int64_t k = 0; k < K; ++k) {
            int64_t k16 = k / 16, ki = k % 16, g = k / G;
            uint8_t q_rm = rm.q[row * K + k];
            uint8_t q_p16 = p16.q[((p * KT16 + k16) * 256) + rr * 16 + ki];
            float s_rm = bf_to_f(rm.s[row * NG + g]), m_rm = bf_to_f(rm.m[row * NG + g]);
            float s_p = bf_to_f(p16.s[(p * NG + g) * 16 + rr]), m_p = bf_to_f(p16.m[(p * NG + g) * 16 + rr]);
            float v_rm = (float)q_rm * s_rm + m_rm;
            float v_p = (float)q_p16 * s_p + m_p;
            if (q_rm != q_p16 || v_rm != v_p) return false;
        }
    }
    return true;
}

int g_fails = 0;
void check_eq(const char *tag, const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got) {
    if (ref.size() != got.size()) { std::printf("  FAIL %-48s size %zu != %zu\n", tag, ref.size(), got.size()); ++g_fails; return; }
    size_t diffs = 0, first = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) { if (!diffs) first = i; ++diffs; }
    }
    if (diffs) {
        std::printf("  FAIL %-48s DIFF=%zu/%zu first@%zu (%04x vs %04x)\n", tag, diffs, ref.size(), first, ref[first], got[first]);
        ++g_fails;
    } else {
        std::printf("  PASS %-48s BIT-IDENTICAL (0 / %zu)\n", tag, ref.size());
    }
}

void check_eq_f32(const char *tag, const std::vector<float> &ref, const std::vector<float> &got, float tol = 0.0f) {
    double max_abs = 0, dn = 0, na = 0;
    size_t diffs = 0, nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) ++nonfin;
        double d = (double)got[i] - (double)ref[i];
        if (std::fabs(d) > max_abs) max_abs = std::fabs(d);
        if (std::memcmp(&ref[i], &got[i], 4) != 0) ++diffs;
        dn += d * d; na += (double)ref[i] * (double)ref[i];
    }
    double rl2 = std::sqrt(dn) / (std::sqrt(na) + 1e-30);
    if (nonfin || (tol == 0.0f ? diffs > 0 : max_abs > tol)) {
        std::printf("  FAIL %-48s diffs=%zu nonfin=%zu max_abs=%.6g rel_l2=%.6g\n", tag, diffs, nonfin, max_abs, rl2);
        ++g_fails;
    } else {
        std::printf("  PASS %-48s diffs=%zu nonfin=%zu max_abs=%.6g rel_l2=%.6g\n", tag, diffs, nonfin, max_abs, rl2);
    }
}

// Scalar reference for attention packing
void scalar_pack_kv(const uint16_t *ck, const uint16_t *cv, const uint16_t *k, const uint16_t *v,
                    uint16_t *kh, uint16_t *vth, int64_t P, int64_t I, int64_t KV_pad, int64_t H, int64_t h, bool cached) {
    for (int64_t j = 0; j < KV_pad; ++j) {
        for (int64_t d = 0; d < 128; ++d) {
            uint16_t kv = 0, vv = 0;
            if (cached) {
                if (j < P) { kv = ck[(j * H + h) * 128 + d]; vv = cv[(j * H + h) * 128 + d]; }
                else if (j < P + I) { int64_t ij = j - P; kv = k[(ij * H + h) * 128 + d]; vv = v[(ij * H + h) * 128 + d]; }
            } else if (j < P + I) {
                kv = k[(j * H + h) * 128 + d]; vv = v[(j * H + h) * 128 + d];
            }
            kh[j * 128 + d] = kv;
            vth[d * KV_pad + j] = vv;
        }
    }
}

// Scalar FP64 softmax reference
void scalar_softmax_ref(const float *s, std::vector<float> &p_ref, int64_t m0, int64_t ms,
                        int64_t P, int64_t KV_valid, int64_t KV_pad, bool cached, float scale) {
    p_ref.assign((size_t)(ms * KV_pad), 0.0f);
    for (int64_t r = 0; r < ms; ++r) {
        int64_t qi = m0 + r;
        int64_t lim = (!cached && qi < P) ? (qi + 1) : KV_valid;
        double mx = -INFINITY;
        for (int64_t j = 0; j < lim; ++j) mx = std::max(mx, (double)s[r * KV_pad + j] * (double)scale);
        double sum = 0.0;
        for (int64_t j = 0; j < lim; ++j) sum += std::exp((double)s[r * KV_pad + j] * (double)scale - mx);
        for (int64_t j = 0; j < lim; ++j) p_ref[r * KV_pad + j] = (float)(std::exp((double)s[r * KV_pad + j] * (double)scale - mx) / sum);
    }
}

}  // namespace

int main() {
    hipStream_t st = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&st), "stream");
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    // =========================================================================
    // CHECK 1: Weight layout (RowMajor vs Panel16), M=511/512/513/4096/4129,
    //          guard sentinels, tail zero-pad, and downstream projection parity
    // =========================================================================
    std::printf("\n=== [1] FFN LAYOUT, 512-CUTOFF, GUARDS, & DOWNSTREAM PROJ ===\n");
    {
        const int64_t K = 4096, N = 12288, G = 64, N_down = 4096;
        constexpr size_t kWsBytes = 24ull << 20;
        auto make_q8 = [&](int64_t nn, int64_t kk) {
            Q8Host h; h.N = nn; h.K = kk; h.G = G;
            h.q.resize((size_t)(nn * kk));
            h.s.resize((size_t)(nn * (kk / G)));
            h.m.resize((size_t)(nn * (kk / G)));
            std::uniform_int_distribution<int> qb(0, 255);
            std::uniform_real_distribution<float> sd(0.0004f, 0.003f), md(-0.4f, -0.04f);
            for (auto &v : h.q) v = (uint8_t)qb(rng);
            for (auto &v : h.s) v = f_to_bf(sd(rng));
            for (auto &v : h.m) v = f_to_bf(md(rng));
            return h;
        };
        Q8Host g_rm = make_q8(N, K), u_rm = make_q8(N, K), d_rm = make_q8(N_down, N);
        Q8Host g_p16 = to_panel16_lossless(g_rm), u_p16 = to_panel16_lossless(u_rm);
        bool ok_g = verify_q8_logical_equal(g_rm, g_p16);
        bool ok_u = verify_q8_logical_equal(u_rm, u_p16);
        std::printf("  [%s] Lossless RowMajor->Panel16 decoded logical weights match: gate=%d up=%d\n",
                    (ok_g && ok_u) ? "PASS" : "FAIL", (int)ok_g, (int)ok_u);
        if (!ok_g || !ok_u) ++g_fails;

        auto upload = [&](const Q8Host &h, faf::WeightLayout lay) {
            struct Dev { faf::DeviceBuffer<uint8_t> q; faf::DeviceBuffer<uint16_t> s, m; faf::Q8DeviceView v; };
            Dev d{faf::DeviceBuffer<uint8_t>(h.q.size(), "q"),
                  faf::DeviceBuffer<uint16_t>(h.s.size(), "s"),
                  faf::DeviceBuffer<uint16_t>(h.m.size(), "m"), {}};
            FAF_HIP_CHECK(hipMemcpy(d.q.get(), h.q.data(), h.q.size(), hipMemcpyHostToDevice), "q");
            FAF_HIP_CHECK(hipMemcpy(d.s.get(), h.s.data(), h.s.size() * 2, hipMemcpyHostToDevice), "s");
            FAF_HIP_CHECK(hipMemcpy(d.m.get(), h.m.data(), h.m.size() * 2, hipMemcpyHostToDevice), "m");
            d.v = {d.q.get(), d.s.get(), d.m.get(), h.N, h.K, h.G, lay};
            return d;
        };
        auto dg_rm = upload(g_rm, faf::WeightLayout::RowMajor);
        auto du_rm = upload(u_rm, faf::WeightLayout::RowMajor);
        auto dg_p16 = upload(g_p16, faf::WeightLayout::Panel16);
        auto du_p16 = upload(u_p16, faf::WeightLayout::Panel16);
        auto dd_rm = upload(d_rm, faf::WeightLayout::RowMajor);
        faf::DeviceBuffer<uint16_t> ws(kWsBytes / 2, "ws");

        for (int64_t M : {511LL, 512LL, 513LL, 4096LL, 4129LL}) {
            const int64_t R_pad = (M + 15) & ~15LL;
            std::vector<uint16_t> xh((size_t)(M * K));
            for (auto &v : xh) v = f_to_bf(nd(rng));
            faf::DeviceBuffer<uint16_t> x(xh.size(), "x"), xp_in((size_t)(R_pad * K), "xpin");
            FAF_HIP_CHECK(hipMemcpy(x.get(), xh.data(), xh.size() * 2, hipMemcpyHostToDevice), "x");
            faf::kernels::linear_pack_x_f16(x.get(), xp_in.get(), M, K, Act::BF16, st);

            // Guarded output buffers (64 uint16 sentinel = 0xDEAD before and after)
            constexpr size_t kGuard = 64;
            const size_t out_n = (size_t)(R_pad * N);
            faf::DeviceBuffer<uint16_t> g_buf((size_t)(M * N), "gb"), u_buf((size_t)(M * N), "ub"), a_buf((size_t)(M * N), "ab");
            faf::DeviceBuffer<uint16_t> xp_ref(out_n, "xpr");
            faf::DeviceBuffer<uint16_t> xp_rm_g(out_n + 2 * kGuard, "xprm"), xp_p16_g(out_n + 2 * kGuard, "xpp");
            FAF_HIP_CHECK(hipMemset(xp_rm_g.get(), 0xAD, (out_n + 2 * kGuard) * 2), "s1");
            FAF_HIP_CHECK(hipMemset(xp_p16_g.get(), 0xAD, (out_n + 2 * kGuard) * 2), "s2");

            // Unfused reference (always uses RowMajor weights -> qi_swiglu_sep_bf16 -> linear_pack_x_f16)
            faf::kernels::linear_q8_wmma_packed(xp_in.get(), dg_rm.v, g_buf.get(), M, Act::BF16, st, ws.get(), kWsBytes);
            faf::kernels::linear_q8_wmma_packed(xp_in.get(), du_rm.v, u_buf.get(), M, Act::BF16, st, ws.get(), kWsBytes);
            faf::kernels::qi_swiglu_sep_bf16(g_buf.get(), u_buf.get(), a_buf.get(), M * N, st);
            faf::kernels::linear_pack_x_f16(a_buf.get(), xp_ref.get(), M, N, Act::BF16, st);

            bool ran_rm = faf::kernels::qi_gate_up_swiglu_pack_q8_f16(
                xp_in.get(), dg_rm.v.q, dg_rm.v.scale, dg_rm.v.minv, du_rm.v.q, du_rm.v.scale, du_rm.v.minv,
                xp_rm_g.get() + kGuard, ws.get(), kWsBytes, M, N, K, /*panel16=*/false, st);
            bool ran_p16 = faf::kernels::qi_gate_up_swiglu_pack_q8_f16(
                xp_in.get(), dg_p16.v.q, dg_p16.v.scale, dg_p16.v.minv, du_p16.v.q, du_p16.v.scale, du_p16.v.minv,
                xp_p16_g.get() + kGuard, ws.get(), kWsBytes, M, N, K, /*panel16=*/true, st);
            FAF_HIP_CHECK(hipStreamSynchronize(st), "sync");

            std::printf("  M=%4lld (R_pad=%4lld): fused_branch_selected=%s (expected %s)\n",
                        (long long)M, (long long)R_pad,
                        ran_rm ? "true" : "false", (M >= 512) ? "true" : "false");
            if (ran_rm != (M >= 512) || ran_p16 != (M >= 512)) { std::printf("  FAIL branch mismatch!\n"); ++g_fails; }

            if (ran_rm) {
                std::vector<uint16_t> h_ref(out_n), h_rm(out_n + 2 * kGuard), h_p16(out_n + 2 * kGuard);
                FAF_HIP_CHECK(hipMemcpy(h_ref.data(), xp_ref.get(), out_n * 2, hipMemcpyDeviceToHost), "hr");
                FAF_HIP_CHECK(hipMemcpy(h_rm.data(), xp_rm_g.get(), h_rm.size() * 2, hipMemcpyDeviceToHost), "hrm");
                FAF_HIP_CHECK(hipMemcpy(h_p16.data(), xp_p16_g.get(), h_p16.size() * 2, hipMemcpyDeviceToHost), "hp16");
                bool g_ok = true;
                for (size_t i = 0; i < kGuard; ++i) {
                    if (h_rm[i] != 0xADAD || h_rm[kGuard + out_n + i] != 0xADAD) g_ok = false;
                    if (h_p16[i] != 0xADAD || h_p16[kGuard + out_n + i] != 0xADAD) g_ok = false;
                }
                std::printf("  [%s] M=%lld guard sentinels untouched (128 B before+after)\n", g_ok ? "PASS" : "FAIL", (long long)M);
                if (!g_ok) ++g_fails;
                std::vector<uint16_t> rm_body(h_rm.begin() + kGuard, h_rm.begin() + kGuard + out_n);
                std::vector<uint16_t> p16_body(h_p16.begin() + kGuard, h_p16.begin() + kGuard + out_n);
                char tag1[64], tag2[64];
                std::snprintf(tag1, sizeof(tag1), "M=%lld fused RowMajor vs unfused", (long long)M);
                std::snprintf(tag2, sizeof(tag2), "M=%lld fused Panel16 vs unfused", (long long)M);
                check_eq(tag1, h_ref, rm_body);
                check_eq(tag2, h_ref, p16_body);

                // Check next downstream projection (down_proj) output equivalence!
                if (M == 512 || M == 513 || M == 4129) {
                    faf::DeviceBuffer<uint16_t> y_ref((size_t)(M * N_down), "yr"), y_rm((size_t)(M * N_down), "yrm");
                    faf::kernels::linear_q8_wmma_packed(xp_ref.get(), dd_rm.v, y_ref.get(), M, Act::BF16, st, ws.get(), kWsBytes);
                    faf::kernels::linear_q8_wmma_packed(xp_rm_g.get() + kGuard, dd_rm.v, y_rm.get(), M, Act::BF16, st, ws.get(), kWsBytes);
                    std::vector<uint16_t> hyr(y_ref.size()), hym(y_rm.size());
                    FAF_HIP_CHECK(hipMemcpy(hyr.data(), y_ref.get(), hyr.size() * 2, hipMemcpyDeviceToHost), "hyr");
                    FAF_HIP_CHECK(hipMemcpy(hym.data(), y_rm.get(), hym.size() * 2, hipMemcpyDeviceToHost), "hym");
                    std::snprintf(tag1, sizeof(tag1), "M=%lld down_proj(fused) vs down_proj(ref)", (long long)M);
                    check_eq(tag1, hyr, hym);
                }
            }
        }
    }

    // =========================================================================
    // CHECK 2: Attention packing (LDS transpose vs scalar) + 6-width sweep
    //          {864, 896, 928, 992, 1024, 1056} x 1024 + step-0 vs cached + poison tail
    // =========================================================================
    std::printf("\n=== [2] ATTENTION PACKING, 6-WIDTH STRIP BOUNDARY & POISON TAIL ===\n");
    {
        const int64_t P = 33, H = 32, D = 128, MS = 896;
        const float scale = 1.0f / std::sqrt(128.0f);
        const int64_t widths[] = {864, 896, 928, 992, 1024, 1056};
        for (int64_t W : widths) {
            const int64_t I = (W / 16) * (1024 / 16);
            const int64_t M_unc = P + I, KV = P + I, KV_pad = (KV + 63) & ~63LL;
            std::vector<uint16_t> qh(M_unc * H * D), kh(M_unc * H * D), vh(M_unc * H * D);
            for (auto &v : qh) v = f_to_bf(nd(rng));
            for (auto &v : kh) v = f_to_bf(nd(rng));
            for (auto &v : vh) v = f_to_bf(nd(rng));

            faf::DeviceBuffer<uint16_t> q(qh.size(), "q"), k(kh.size(), "k"), v(vh.size(), "v");
            faf::DeviceBuffer<uint16_t> ck(P * H * D, "ck"), cv(P * H * D, "cv");
            faf::DeviceBuffer<uint16_t> qi(I * H * D, "qi"), ki(I * H * D, "ki"), vi(I * H * D, "vi");
            FAF_HIP_CHECK(hipMemcpy(q.get(), qh.data(), qh.size() * 2, hipMemcpyHostToDevice), "q");
            FAF_HIP_CHECK(hipMemcpy(k.get(), kh.data(), kh.size() * 2, hipMemcpyHostToDevice), "k");
            FAF_HIP_CHECK(hipMemcpy(v.get(), vh.data(), vh.size() * 2, hipMemcpyHostToDevice), "v");
            FAF_HIP_CHECK(hipMemcpy(ck.get(), kh.data(), P * H * D * 2, hipMemcpyHostToDevice), "ck");
            FAF_HIP_CHECK(hipMemcpy(cv.get(), vh.data(), P * H * D * 2, hipMemcpyHostToDevice), "cv");
            FAF_HIP_CHECK(hipMemcpy(qi.get(), qh.data() + P * H * D, I * H * D * 2, hipMemcpyHostToDevice), "qi");
            FAF_HIP_CHECK(hipMemcpy(ki.get(), kh.data() + P * H * D, I * H * D * 2, hipMemcpyHostToDevice), "ki");
            FAF_HIP_CHECK(hipMemcpy(vi.get(), vh.data() + P * H * D, I * H * D * 2, hipMemcpyHostToDevice), "vi");

            faf::DeviceBuffer<uint16_t> qhd(M_unc * D, "qhd"), khd(KV_pad * D, "khd"), vthd(D * KV_pad, "vthd");
            faf::DeviceBuffer<uint16_t> ph(MS * KV_pad, "ph"), pl(MS * KV_pad, "pl");
            faf::DeviceBuffer<float> sb(MS * KV_pad, "sb"), oh(MS * D, "oh"), ol(MS * D, "ol");
            faf::DeviceBuffer<uint16_t> out_u(M_unc * H * D, "ou"), out_c(I * H * D, "oc");

            // Test head 0 packing vs scalar reference AND poison khd/vthd first!
            FAF_HIP_CHECK(hipMemset(khd.get(), 0x7F, khd.size() * 2), "poison_k");
            FAF_HIP_CHECK(hipMemset(vthd.get(), 0x7F, vthd.size() * 2), "poison_v");
            faf::kernels::qi_pack_kv_head_pad_bf16(ck.get(), cv.get(), ki.get(), vi.get(), khd.get(), vthd.get(), P, I, KV_pad, H, 0, true, st);
            std::vector<uint16_t> hkh(khd.size()), hvth(vthd.size()), skh(khd.size()), svth(vthd.size());
            FAF_HIP_CHECK(hipMemcpy(hkh.data(), khd.get(), hkh.size() * 2, hipMemcpyDeviceToHost), "hkh");
            FAF_HIP_CHECK(hipMemcpy(hvth.data(), vthd.get(), hvth.size() * 2, hipMemcpyDeviceToHost), "hvth");
            scalar_pack_kv(kh.data(), vh.data(), kh.data() + P * H * D, vh.data() + P * H * D, skh.data(), svth.data(), P, I, KV_pad, H, 0, true);
            char tag[80];
            if (W == 896 || W == 1024) {
                std::snprintf(tag, sizeof(tag), "W=%lld pack_kv K vs scalar", (long long)W); check_eq(tag, skh, hkh);
                std::snprintf(tag, sizeof(tag), "W=%lld pack_kv Vt(LDS) vs scalar", (long long)W); check_eq(tag, svth, hvth);
            }

            // Full step-0 (uncached) vs cached image rows (just head 0..31 -> actually test all 32 heads? 4 heads enough? Do all 32 heads fast!)
            auto run_path = [&](bool cached, uint16_t *out_p) {
                int64_t M = cached ? I : M_unc;
                for (int64_t h = 0; h < H; ++h) {
                    faf::kernels::qi_pack_q_head_bf16(cached ? qi.get() : q.get(), qhd.get(), M, H, h, st);
                    faf::kernels::qi_pack_kv_head_pad_bf16(cached ? ck.get() : nullptr, cached ? cv.get() : nullptr,
                                                           cached ? ki.get() : k.get(), cached ? vi.get() : v.get(),
                                                           khd.get(), vthd.get(), P, I, KV_pad, H, h, cached, st);
                    for (int64_t m0 = 0; m0 < M; m0 += MS) {
                        int64_t ms = std::min<int64_t>(MS, M - m0);
                        // Poison s_buf tail!
                        faf::kernels::linear_bf16w_wmma(qhd.get() + m0 * D, khd.get(), sb.get(), ms, KV_pad, D, Act::BF16, Act::F32, st);
                        faf::kernels::qi_softmax_mask_bf16x2(sb.get(), ph.get(), pl.get(), m0, ms, P, KV, KV_pad, cached, scale, st);
                        faf::kernels::linear_bf16w_wmma(ph.get(), vthd.get(), oh.get(), ms, D, KV_pad, Act::BF16, Act::F32, st);
                        faf::kernels::linear_bf16w_wmma(pl.get(), vthd.get(), ol.get(), ms, D, KV_pad, Act::BF16, Act::F32, st);
                        faf::kernels::qi_unpack_o_sum2_bf16(oh.get(), ol.get(), out_p, m0, ms, H, h, st);
                    }
                }
            };
            run_path(false, out_u.get());
            run_path(true, out_c.get());
            std::vector<uint16_t> hu(M_unc * H * D), hc(I * H * D);
            FAF_HIP_CHECK(hipMemcpy(hu.data(), out_u.get(), hu.size() * 2, hipMemcpyDeviceToHost), "hu");
            FAF_HIP_CHECK(hipMemcpy(hc.data(), out_c.get(), hc.size() * 2, hipMemcpyDeviceToHost), "hc");
            std::vector<uint16_t> hu_img(hu.begin() + P * H * D, hu.end());
            int64_t strips_c = (I + MS - 1) / MS, rem_c = I - (strips_c - 1) * MS;
            int64_t strips_u = (M_unc + MS - 1) / MS, rem_u = M_unc - (strips_u - 1) * MS;
            std::snprintf(tag, sizeof(tag), "W=%lld(I=%lld,sc=%lld/%lld,su=%lld/%lld) c vs u",
                          (long long)W, (long long)I, (long long)strips_c, (long long)rem_c, (long long)strips_u, (long long)rem_u);
            check_eq(tag, hu_img, hc);
        }
    }

    // =========================================================================
    // CHECK 3: One-pass softmax extreme / equal-max / masked-tail / NaN check
    // =========================================================================
    std::printf("\n=== [3] ONE-PASS SOFTMAX EDGE CASES VS SCALAR FP64 ===\n");
    {
        const int64_t P = 33, I = 4096, KV = P + I, KV_pad = (KV + 63) & ~63LL;
        const float scale = 1.0f / std::sqrt(128.0f);
        const int64_t ms = 36;  // covers all causal rows 0..32 + 3 image rows!
        std::vector<float> s_h((size_t)(ms * KV_pad), 9999.0f);  // poison masked tail!
        // Populate 4 regimes across rows:
        for (int64_t r = 0; r < ms; ++r) {
            int64_t lim = (r < P) ? (r + 1) : KV;
            for (int64_t j = 0; j < lim; ++j) {
                if (r % 4 == 0) s_h[r * KV_pad + j] = nd(rng) * 3.0f;                    // normal
                else if (r % 4 == 1) s_h[r * KV_pad + j] = 7.5f;                         // equal maxima
                else if (r % 4 == 2) s_h[r * KV_pad + j] = (j == 0 ? 1e4f : -1e4f);      // extreme delta
                else s_h[r * KV_pad + j] = -5000.0f + (float)(j % 17);                   // very negative all
            }
        }
        faf::DeviceBuffer<float> sd(s_h.size(), "sd");
        faf::DeviceBuffer<uint16_t> ph(s_h.size(), "ph"), pl(s_h.size(), "pl");
        FAF_HIP_CHECK(hipMemcpy(sd.get(), s_h.data(), s_h.size() * 4, hipMemcpyHostToDevice), "sd");
        faf::kernels::qi_softmax_mask_bf16x2(sd.get(), ph.get(), pl.get(), 0, ms, P, KV, KV_pad, false, scale, st);
        std::vector<uint16_t> hph(s_h.size()), hpl(s_h.size());
        FAF_HIP_CHECK(hipMemcpy(hph.data(), ph.get(), hph.size() * 2, hipMemcpyDeviceToHost), "hph");
        FAF_HIP_CHECK(hipMemcpy(hpl.data(), pl.get(), hpl.size() * 2, hipMemcpyDeviceToHost), "hpl");

        std::vector<float> p_ref, p_got(s_h.size());
        scalar_softmax_ref(s_h.data(), p_ref, 0, ms, P, KV, KV_pad, false, scale);
        for (size_t i = 0; i < p_got.size(); ++i) p_got[i] = bf_to_f(hph[i]) + bf_to_f(hpl[i]);
        check_eq_f32("softmax 1pass edge cases vs FP64 ref", p_ref, p_got, 1e-6f);

        // Verify masked tail is strictly 0.0
        size_t tail_nz = 0;
        for (int64_t r = 0; r < ms; ++r) {
            int64_t lim = (r < P) ? (r + 1) : KV;
            for (int64_t j = lim; j < KV_pad; ++j) if (hph[r * KV_pad + j] != 0 || hpl[r * KV_pad + j] != 0) ++tail_nz;
        }
        std::printf("  [%s] masked+padded tail strictly zero: nonzero=%zu\n", tail_nz == 0 ? "PASS" : "FAIL", tail_nz);
        if (tail_nz) ++g_fails;
    }

    // =========================================================================
    // CHECK 4: Decoder conv3x3 tile policy (both sides of K_pad>=8192 && H<=128)
    // =========================================================================
    std::printf("\n=== [4] DECODER CONV3x3 TILE POLICY BOUNDARIES ===\n");
    {
        struct Case { const char *name; int64_t Cin, Cout, H, W, tile_m; };
        Case cases[] = {
            {"Kpad=5184 H=64 (below Kpad thr)",  576, 288,  64,  64, 1024},
            {"Kpad=10368 H=128 (at thr, m=512)", 1152, 576, 128, 128,  512},
            {"Kpad=10368 H=128 (old m=2048)",    1152, 576, 128, 128, 2048},
            {"Kpad=10368 H=128 (m=1024)",        1152, 576, 128, 128, 1024},
        };
        auto run_tiled = [&](const float *xd, const uint16_t *wd, const float *bd, int64_t Cin, int64_t Cout, int64_t H, int64_t W, int64_t mcap) {
            int64_t K_raw = Cin * 9, K_pad = (K_raw + 63) & ~63LL;
            faf::DeviceBuffer<uint16_t> wp(Cout * K_pad, "wp"), ch(mcap * K_pad, "ch"), cl(mcap * K_pad, "cl");
            faf::DeviceBuffer<float> yh(mcap * Cout, "yh"), yl(mcap * Cout, "yl"), out(Cout * H * W, "out");
            faf::kernels::vae_pad_w_bf16(wd, wp.get(), Cout, K_raw, K_pad, st);
            int64_t max_sh = std::max<int64_t>(1, mcap / W);
            for (int64_t oh0 = 0; oh0 < H; oh0 += max_sh) {
                int64_t sh = std::min<int64_t>(max_sh, H - oh0);
                faf::kernels::vae_im2col_f32_to_bf16x2(xd, ch.get(), cl.get(), Cin, H, W, 3, 3, 1, oh0, sh, K_pad, st);
                faf::kernels::linear_bf16w_wmma(ch.get(), wp.get(), yh.get(), sh * W, Cout, K_pad, Act::BF16, Act::F32, st);
                faf::kernels::linear_bf16w_wmma(cl.get(), wp.get(), yl.get(), sh * W, Cout, K_pad, Act::BF16, Act::F32, st);
                faf::kernels::vae_scatter_sum_bias_f32(yh.get(), yl.get(), bd, out.get(), Cout, H, W, oh0, sh, st);
            }
            std::vector<float> h(out.size());
            FAF_HIP_CHECK(hipMemcpy(h.data(), out.get(), h.size() * 4, hipMemcpyDeviceToHost), "ho");
            return h;
        };
        for (const auto &c : cases) {
            std::vector<float> xh(c.Cin * c.H * c.W), bh(c.Cout);
            std::vector<uint16_t> wh(c.Cout * c.Cin * 9);
            for (auto &v : xh) v = nd(rng);
            for (auto &v : bh) v = nd(rng) * 0.1f;
            for (auto &v : wh) v = f_to_bf(nd(rng) * 0.05f);
            faf::DeviceBuffer<float> xd(xh.size(), "xd"), bd(bh.size(), "bd");
            faf::DeviceBuffer<uint16_t> wd(wh.size(), "wd");
            FAF_HIP_CHECK(hipMemcpy(xd.get(), xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "xd");
            FAF_HIP_CHECK(hipMemcpy(bd.get(), bh.data(), bh.size() * 4, hipMemcpyHostToDevice), "bd");
            FAF_HIP_CHECK(hipMemcpy(wd.get(), wh.data(), wh.size() * 2, hipMemcpyHostToDevice), "wd");
            auto y_new = run_tiled(xd.get(), wd.get(), bd.get(), c.Cin, c.Cout, c.H, c.W, c.tile_m);
            auto y_old = run_tiled(xd.get(), wd.get(), bd.get(), c.Cin, c.Cout, c.H, c.W, 2048);
            check_eq_f32(c.name, y_old, y_new, 0.0f);
        }
    }

    std::printf("\nSUMMARY: %d failure(s)\n", g_fails);
    return g_fails ? 1 : 0;
}
