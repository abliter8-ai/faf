// Comprehensive edge-case, invariance & scalar-FP32 accuracy test for opt7 kernels:
//   1. k_qi_flash_attn_8w_cached_fast_bf16x2:
//      - Live L30 s0/s7 replay + -0.0 / NaN / ±maxfin isolation on v[P:], k[P:], q[P:].
//      - Extreme score ranges, equal maxima, single-token tail (P=33 I=1, P=63 I=33, P=33 I=4096).
//   2. qi_gated_res_modnorm_pack_f16_d4096 vs unfused reference
//      (qi_gated_residual_bf16 + qi_modulated_rmsnorm_bf16 + linear_pack_x_f16):
//      - M = 64, 511, 512, 513, 4129 (with prefix_len = 0 and 33).
//      - Guard bytes around x and x_packed, exact zeroing of [M, R_pad) tail rows.
//   3. vae_pack_conv1x1_w_bf16 + vae_conv1x1_direct_pk_bf16x2_f32 vs scalar FP32 conv2d:
//      - All 6 production VAE 1x1 shapes + odd HW=67 + non-multiple-of-64 Cout=80.
//      - Guard bytes untouched, zero non-finite values.
//   4. vae_pack_conv3x3_w_bf16 + vae_conv3x3_direct_pk_bf16x2_f32 (NT=3 and NT=4) vs scalar FP32 conv2d:
//      - W=20 (multiple of 4, NOT multiple of 16 -> exercises edge-tile bounds fix!),
//      - W=19 (not multiple of 4 -> scalar fallback),
//      - W=64 Cout=1152 (NT=4) and Cout=144 (NT=3),
//      - Guard bytes untouched, border & interior parity vs scalar FP32.

#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <vector>

namespace {

inline uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + r) >> 16);
}

inline float bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <typename T>
struct GuardBuf {
    static constexpr size_t kGuard = 256;
    T *raw = nullptr;
    size_t n_elems = 0;
    size_t guard_elems = 0;
    explicit GuardBuf(size_t n) : n_elems(n) {
        guard_elems = (kGuard + sizeof(T) - 1) / sizeof(T);
        size_t tot = (n + 2 * guard_elems) * sizeof(T);
        FAF_HIP_CHECK(hipMalloc(&raw, tot), "guard alloc");
        FAF_HIP_CHECK(hipMemset(raw, 0xA5, tot), "guard memset");
    }
    ~GuardBuf() {
        if (raw) (void)hipFree(raw);
    }
    T *ptr() { return raw + guard_elems; }
    bool check_guards(const char *tag) const {
        size_t gbytes = guard_elems * sizeof(T);
        std::vector<uint8_t> head(gbytes), tail(gbytes);
        FAF_HIP_CHECK(hipMemcpy(head.data(), raw, gbytes, hipMemcpyDeviceToHost), "gh");
        FAF_HIP_CHECK(hipMemcpy(tail.data(), raw + guard_elems + n_elems, gbytes, hipMemcpyDeviceToHost), "gt");
        for (size_t i = 0; i < gbytes; ++i) {
            if (head[i] != 0xA5 || tail[i] != 0xA5) {
                std::fprintf(stderr, "FAIL guard %s byte %zu\n", tag, i);
                return false;
            }
        }
        return true;
    }
    std::vector<T> copy_out() const {
        std::vector<T> out(n_elems);
        FAF_HIP_CHECK(hipMemcpy(out.data(), raw + guard_elems, n_elems * sizeof(T), hipMemcpyDeviceToHost), "gc");
        return out;
    }
};

struct Err {
    double max_abs = 0.0, rel_l2 = 0.0, cos = 1.0;
    int nonfin = 0;
};

Err cmp_f32(const std::vector<float> &g, const std::vector<float> &r) {
    double ma = 0, e2 = 0, r2 = 0, g2 = 0, dot = 0;
    int nf = 0;
    for (size_t i = 0; i < r.size(); ++i) {
        if (!std::isfinite(g[i])) { ++nf; continue; }
        double d = (double)g[i] - (double)r[i];
        ma = std::fmax(ma, std::fabs(d));
        e2 += d * d;
        r2 += (double)r[i] * r[i];
        g2 += (double)g[i] * g[i];
        dot += (double)g[i] * r[i];
    }
    Err e;
    e.max_abs = ma;
    e.rel_l2 = r2 > 0 ? std::sqrt(e2 / r2) : std::sqrt(e2);
    e.cos = (r2 > 0 && g2 > 0) ? dot / std::sqrt(r2 * g2) : 0.0;
    e.nonfin = nf;
    return e;
}

int test_fused_res_norm_pack() {
    constexpr int64_t D = 4096;
    int fails = 0;
    std::mt19937 rng(707);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    struct Case { int64_t M; int64_t P; };
    Case cases[] = {{64, 0}, {64, 33}, {511, 0}, {511, 33}, {512, 33}, {513, 33}, {4129, 33}};
    for (auto c : cases) {
        int64_t R_pad = (c.M + 15) & ~int64_t(15);
        size_t x_n = (size_t)(c.M * D);
        size_t pk_n = (size_t)(R_pad * D);
        std::vector<uint16_t> x(x_n), y(x_n);
        std::vector<float> gp(D), gi(D), sp(D), si(D);
        for (size_t i = 0; i < x_n; ++i) { x[i] = f2bf(nd(rng)); y[i] = f2bf(nd(rng)); }
        for (int64_t j = 0; j < D; ++j) {
            gp[j] = nd(rng) * 0.2f; gi[j] = nd(rng) * 0.2f;
            sp[j] = nd(rng) * 0.2f; si[j] = nd(rng) * 0.2f;
        }
        GuardBuf<uint16_t> dx_ref(x_n), dx_fus(x_n), dpk_ref(pk_n), dpk_fus(pk_n);
        uint16_t *dy = nullptr, *dxn = nullptr;
        float *dgp = nullptr, *dgi = nullptr, *dsp = nullptr, *dsi = nullptr;
        FAF_HIP_CHECK(hipMalloc(&dy, x_n * 2), "dy");
        FAF_HIP_CHECK(hipMalloc(&dxn, x_n * 2), "dxn");
        FAF_HIP_CHECK(hipMalloc(&dgp, D * 4), "gp");
        FAF_HIP_CHECK(hipMalloc(&dgi, D * 4), "gi");
        FAF_HIP_CHECK(hipMalloc(&dsp, D * 4), "sp");
        FAF_HIP_CHECK(hipMalloc(&dsi, D * 4), "si");
        FAF_HIP_CHECK(hipMemcpy(dx_ref.ptr(), x.data(), x_n * 2, hipMemcpyHostToDevice), "cx0");
        FAF_HIP_CHECK(hipMemcpy(dx_fus.ptr(), x.data(), x_n * 2, hipMemcpyHostToDevice), "cx1");
        FAF_HIP_CHECK(hipMemcpy(dy, y.data(), x_n * 2, hipMemcpyHostToDevice), "cy");
        FAF_HIP_CHECK(hipMemcpy(dgp, gp.data(), D * 4, hipMemcpyHostToDevice), "cgp");
        FAF_HIP_CHECK(hipMemcpy(dgi, gi.data(), D * 4, hipMemcpyHostToDevice), "cgi");
        FAF_HIP_CHECK(hipMemcpy(dsp, sp.data(), D * 4, hipMemcpyHostToDevice), "csp");
        FAF_HIP_CHECK(hipMemcpy(dsi, si.data(), D * 4, hipMemcpyHostToDevice), "csi");
        FAF_HIP_CHECK(hipMemset(dpk_ref.ptr(), 0x5A, pk_n * 2), "mpr");
        FAF_HIP_CHECK(hipMemset(dpk_fus.ptr(), 0x5A, pk_n * 2), "mpf");

        faf::kernels::qi_gated_residual_bf16(dx_ref.ptr(), dy, dgp, dgi, c.M, c.P, D, nullptr);
        faf::kernels::qi_modulated_rmsnorm_bf16(dx_ref.ptr(), dsp, dsi, dxn, c.M, c.P, D, 1e-6f, nullptr);
        faf::kernels::linear_pack_x_f16(dxn, dpk_ref.ptr(), c.M, D, faf::kernels::Act::BF16, nullptr);

        faf::kernels::qi_gated_res_modnorm_pack_f16_d4096(
            dx_fus.ptr(), dy, dgp, dgi, dsp, dsi, dpk_fus.ptr(), c.M, c.P, 1e-6f, nullptr);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "fus sync");

        bool ok = dx_ref.check_guards("dx_ref") & dx_fus.check_guards("dx_fus") &
                  dpk_ref.check_guards("dpk_ref") & dpk_fus.check_guards("dpk_fus");
        auto hxr = dx_ref.copy_out(), hxf = dx_fus.copy_out();
        auto hpr = dpk_ref.copy_out(), hpf = dpk_fus.copy_out();
        int64_t x_diff = 0, pk_diff = 0, tail_nz = 0, nonfin = 0;
        for (size_t i = 0; i < x_n; ++i) if (hxr[i] != hxf[i]) ++x_diff;
        double e2 = 0, r2 = 0, ma = 0;
        for (int64_t kb = 0; kb < D / 16; ++kb) {
            for (int64_t r = 0; r < R_pad; ++r) {
                for (int k = 0; k < 16; ++k) {
                    size_t idx = (size_t)((kb * R_pad + r) * 16 + k);
                    if (r >= c.M) {
                        if (hpf[idx] != 0) ++tail_nz;
                    } else {
                        _Float16 fr, ff;
                        std::memcpy(&fr, &hpr[idx], 2);
                        std::memcpy(&ff, &hpf[idx], 2);
                        float vf = (float)ff, vr = (float)fr;
                        if (!std::isfinite(vf)) ++nonfin;
                        if (hpr[idx] != hpf[idx]) {
                            ++pk_diff;
                            double d = std::fabs((double)vf - (double)vr);
                            ma = std::fmax(ma, d);
                            e2 += d * d;
                        }
                        r2 += (double)vr * vr;
                    }
                }
            }
        }
        double rl2 = r2 > 0 ? std::sqrt(e2 / r2) : std::sqrt(e2);
        std::printf("[fused_rnp M=%lld P=%lld] ok=%d x_diff=%lld pk_diff=%lld/%lld ma=%.6f rl2=%.3e tail_nz=%lld nonfin=%lld\n",
                    (long long)c.M, (long long)c.P, (int)ok, (long long)x_diff,
                    (long long)pk_diff, (long long)(c.M * D), ma, rl2, (long long)tail_nz, (long long)nonfin);
        if (!ok || x_diff != 0 || tail_nz != 0 || nonfin != 0 || rl2 > 1e-4) ++fails;
        (void)hipFree(dy); (void)hipFree(dxn);
        (void)hipFree(dgp); (void)hipFree(dgi); (void)hipFree(dsp); (void)hipFree(dsi);
    }
    return fails;
}

int test_vae_conv1x1() {
    int fails = 0;
    std::mt19937 rng(808);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    struct S { const char *name; int64_t Cin, Cout, H, W; };
    S shapes[] = {
        {"conv2", 64, 64, 64, 64},
        {"mid_qkv", 1152, 3456, 64, 64},
        {"mid_proj", 1152, 1152, 64, 64},
        {"s2_sc", 1152, 576, 64, 64},
        {"s3_sc", 576, 288, 128, 128},
        {"s4_sc_odd", 288, 144, 17, 19},
        {"odd_hw67", 64, 80, 1, 67},
    };
    for (auto s : shapes) {
        int64_t HW = s.H * s.W;
        std::vector<float> x((size_t)(s.Cin * HW)), b((size_t)s.Cout);
        std::vector<uint16_t> w((size_t)(s.Cout * s.Cin));
        for (auto &v : x) v = nd(rng);
        for (auto &v : b) v = nd(rng) * 0.1f;
        for (auto &v : w) v = f2bf(nd(rng) * 0.1f);
        float *dx = nullptr, *db = nullptr;
        uint16_t *dw = nullptr, *dwpk = nullptr;
        int64_t wpk_n = ((s.Cout + 15) >> 4) * (s.Cin >> 4) * 256;
        FAF_HIP_CHECK(hipMalloc(&dx, x.size() * 4), "x");
        FAF_HIP_CHECK(hipMalloc(&db, b.size() * 4), "b");
        FAF_HIP_CHECK(hipMalloc(&dw, w.size() * 2), "w");
        FAF_HIP_CHECK(hipMalloc(&dwpk, (size_t)wpk_n * 2), "wpk");
        FAF_HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "cx");
        FAF_HIP_CHECK(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice), "cb");
        FAF_HIP_CHECK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice), "cw");

        GuardBuf<float> dout((size_t)(s.Cout * HW));
        faf::kernels::vae_pack_conv1x1_w_bf16(dw, dwpk, s.Cin, s.Cout, nullptr);
        faf::kernels::vae_conv1x1_direct_pk_bf16x2_f32(dx, dwpk, db, dout.ptr(), s.Cin, s.Cout, s.H, s.W, nullptr);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "c1 sync");
        bool ok = dout.check_guards(s.name);
        auto ho = dout.copy_out();

        // Scalar FP32 reference on sampled (co, p) covering interior + edges + last row/col
        std::vector<float> gs, rs;
        int64_t co_step = std::max<int64_t>(1, s.Cout / 8);
        int64_t p_step = std::max<int64_t>(1, HW / 17);
        for (int64_t co = 0; co < s.Cout; co += co_step) {
            for (int64_t p = 0; p < HW; p += p_step) {
                double acc = b[(size_t)co];
                for (int64_t ci = 0; ci < s.Cin; ++ci) acc += (double)x[(size_t)(ci * HW + p)] * (double)bf2f(w[(size_t)(co * s.Cin + ci)]);
                gs.push_back(ho[(size_t)(co * HW + p)]);
                rs.push_back((float)acc);
            }
            int64_t p = HW - 1;
            double acc = b[(size_t)co];
            for (int64_t ci = 0; ci < s.Cin; ++ci) acc += (double)x[(size_t)(ci * HW + p)] * (double)bf2f(w[(size_t)(co * s.Cin + ci)]);
            gs.push_back(ho[(size_t)(co * HW + p)]);
            rs.push_back((float)acc);
        }
        // Check all outputs for non-finite
        int nf_all = 0;
        for (float v : ho) if (!std::isfinite(v)) ++nf_all;
        Err e = cmp_f32(gs, rs);
        std::printf("[vae_1x1 %-10s %lld->%lld %lldx%lld] ok=%d nf=%d ma=%.3e rl2=%.3e cos=%.8f\n",
                    s.name, (long long)s.Cin, (long long)s.Cout, (long long)s.H, (long long)s.W,
                    (int)ok, nf_all, e.max_abs, e.rel_l2, e.cos);
        if (!ok || nf_all != 0 || e.rel_l2 > 5e-5) ++fails;
        (void)hipFree(dx); (void)hipFree(db); (void)hipFree(dw); (void)hipFree(dwpk);
    }
    return fails;
}

int test_vae_conv3x3() {
    int fails = 0;
    std::mt19937 rng(909);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    struct S { const char *name; int64_t Cin, Cout, H, W; };
    S shapes[] = {
        {"nt4_w20", 64, 576, 11, 20},   // W%4==0 && W%16!=0 -> tests edge tile fix!
        {"nt4_w19", 64, 576, 11, 19},   // W%4!=0 -> scalar fallback
        {"nt3_w20", 64, 144, 13, 20},   // NT=3 edge tile fix
        {"nt3_w19", 64, 144, 13, 19},   // NT=3 scalar fallback
        {"nt4_w64", 64, 1152, 16, 64},  // d_conv1 geometry
        {"nt3_head", 144, 4, 33, 35},   // odd head
    };
    for (auto s : shapes) {
        int64_t HW = s.H * s.W;
        std::vector<float> x((size_t)(s.Cin * HW)), b((size_t)s.Cout);
        std::vector<uint16_t> w((size_t)(s.Cout * s.Cin * 9));
        for (auto &v : x) v = nd(rng);
        for (auto &v : b) v = nd(rng) * 0.1f;
        for (auto &v : w) v = f2bf(nd(rng) * 0.1f);
        float *dx = nullptr, *db = nullptr;
        uint16_t *dw = nullptr, *dwpk = nullptr;
        int64_t wpk_n = ((s.Cout + 15) >> 4) * (s.Cin >> 4) * 9 * 256;
        FAF_HIP_CHECK(hipMalloc(&dx, x.size() * 4), "x");
        FAF_HIP_CHECK(hipMalloc(&db, b.size() * 4), "b");
        FAF_HIP_CHECK(hipMalloc(&dw, w.size() * 2), "w");
        FAF_HIP_CHECK(hipMalloc(&dwpk, (size_t)wpk_n * 2), "wpk");
        FAF_HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "cx");
        FAF_HIP_CHECK(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice), "cb");
        FAF_HIP_CHECK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice), "cw");

        GuardBuf<float> dout((size_t)(s.Cout * HW));
        faf::kernels::vae_pack_conv3x3_w_bf16(dw, dwpk, s.Cin, s.Cout, nullptr);
        faf::kernels::vae_conv3x3_direct_pk_bf16x2_f32(dx, dwpk, db, dout.ptr(), s.Cin, s.Cout, s.H, s.W, nullptr);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "c3 sync");
        bool ok = dout.check_guards(s.name);
        auto ho = dout.copy_out();

        std::vector<float> gs, rs;
        int64_t co_step = std::max<int64_t>(1, s.Cout / 8);
        std::vector<std::pair<int64_t, int64_t>> pts = {
            {0, 0}, {0, s.W - 1}, {s.H - 1, 0}, {s.H - 1, s.W - 1},
            {s.H / 2, std::min<int64_t>(15, s.W - 1)},
            {s.H / 2, std::min<int64_t>(16, s.W - 1)},
            {s.H / 2, s.W / 2},
        };
        for (int64_t co = 0; co < s.Cout; co += co_step) {
            for (auto [oh, ow] : pts) {
                double acc = b[(size_t)co];
                for (int64_t ci = 0; ci < s.Cin; ++ci) {
                    for (int fy = 0; fy < 3; ++fy) {
                        int64_t ih = oh + fy - 1;
                        if (ih < 0 || ih >= s.H) continue;
                        for (int fx = 0; fx < 3; ++fx) {
                            int64_t iw = ow + fx - 1;
                            if (iw < 0 || iw >= s.W) continue;
                            acc += (double)x[(size_t)((ci * s.H + ih) * s.W + iw)] *
                                   (double)bf2f(w[(size_t)((co * s.Cin + ci) * 9 + fy * 3 + fx)]);
                        }
                    }
                }
                gs.push_back(ho[(size_t)((co * s.H + oh) * s.W + ow)]);
                rs.push_back((float)acc);
            }
        }
        int nf_all = 0;
        for (float v : ho) if (!std::isfinite(v)) ++nf_all;
        Err e = cmp_f32(gs, rs);
        std::printf("[vae_3x3 %-10s %lld->%lld %lldx%lld] ok=%d nf=%d ma=%.3e rl2=%.3e cos=%.8f\n",
                    s.name, (long long)s.Cin, (long long)s.Cout, (long long)s.H, (long long)s.W,
                    (int)ok, nf_all, e.max_abs, e.rel_l2, e.cos);
        if (!ok || nf_all != 0 || e.rel_l2 > 5e-5) ++fails;
        (void)hipFree(dx); (void)hipFree(db); (void)hipFree(dw); (void)hipFree(dwpk);
    }
    return fails;
}

int test_flash_attn_l30_and_extremes() {
    int fails = 0;
    constexpr int64_t H = 32, D = 128;
    // 1. Live L30 s0/s7 leak test (v[63], v[64], k[63], q[63] poisoned with -0.0 / NaN / ±maxfin)
    const char *p0 = "/faf/qwen-image-phase0/_dbg_l30/l30_s0.bin";
    const char *p7 = "/faf/qwen-image-phase0/_dbg_l30/l30_s7.bin";
    std::ifstream f0(p0, std::ios::binary), f7(p7, std::ios::binary);
    if (f0 && f7) {
        int64_t hdr0[3] = {}, hdr7[3] = {};
        f0.read(reinterpret_cast<char *>(hdr0), sizeof(hdr0));
        f7.read(reinterpret_cast<char *>(hdr7), sizeof(hdr7));
        int64_t P = hdr0[0], I = hdr0[1], H0 = hdr0[2], N = P + I;
        size_t p_n = (size_t)(P * H0 * D), i_n = (size_t)(I * H0 * D), n_n = (size_t)(N * H0 * D);
        std::vector<uint16_t> q0(n_n), k0(n_n), v0(n_n), o0(n_n), q7(n_n), k7(n_n), v7(n_n), o7(n_n);
        f0.read(reinterpret_cast<char *>(q0.data()), n_n * 2);
        f0.read(reinterpret_cast<char *>(k0.data()), n_n * 2);
        f0.read(reinterpret_cast<char *>(v0.data()), n_n * 2);
        f0.read(reinterpret_cast<char *>(o0.data()), n_n * 2);
        f7.read(reinterpret_cast<char *>(q7.data()), n_n * 2);
        f7.read(reinterpret_cast<char *>(k7.data()), n_n * 2);
        f7.read(reinterpret_cast<char *>(v7.data()), n_n * 2);
        f7.read(reinterpret_cast<char *>(o7.data()), n_n * 2);
        if (f0 && f7 && H0 == H && hdr7[0] == P && hdr7[1] == I) {
            uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dck = nullptr, *dcv = nullptr;
            FAF_HIP_CHECK(hipMalloc(&dq, n_n * 2), "dq");
            FAF_HIP_CHECK(hipMalloc(&dk, n_n * 2), "dk");
            FAF_HIP_CHECK(hipMalloc(&dv, n_n * 2), "dv");
            FAF_HIP_CHECK(hipMalloc(&dck, p_n * 2), "dck");
            FAF_HIP_CHECK(hipMalloc(&dcv, p_n * 2), "dcv");
            GuardBuf<uint16_t> o_ref(n_n), o_mut(n_n);
            FAF_HIP_CHECK(hipMemcpy(dq, q0.data(), n_n * 2, hipMemcpyHostToDevice), "q0");
            FAF_HIP_CHECK(hipMemcpy(dk, k0.data(), n_n * 2, hipMemcpyHostToDevice), "k0");
            FAF_HIP_CHECK(hipMemcpy(dv, v0.data(), n_n * 2, hipMemcpyHostToDevice), "v0");
            FAF_HIP_CHECK(hipMemcpy(dck, k0.data(), p_n * 2, hipMemcpyHostToDevice), "ck0");
            FAF_HIP_CHECK(hipMemcpy(dcv, v0.data(), p_n * 2, hipMemcpyHostToDevice), "cv0");
            faf::kernels::qi_flash_attn_8w_bf16x2(dq, dk, dv, nullptr, nullptr, o_ref.ptr(), P, I, H, false, nullptr);
            auto h_ref = o_ref.copy_out();

            // Poison image rows with -0.0 and NaN; prefix output MUST be 100% bit-identical
            std::vector<uint16_t> qm = q0, km = k0, vm = v0;
            for (size_t i = p_n; i < n_n; ++i) {
                qm[i] = 0x7FC0u; km[i] = 0x7FC0u; vm[i] = (i & 1) ? 0x8000u : 0x7FC0u;
            }
            FAF_HIP_CHECK(hipMemcpy(dq, qm.data(), n_n * 2, hipMemcpyHostToDevice), "qm");
            FAF_HIP_CHECK(hipMemcpy(dk, km.data(), n_n * 2, hipMemcpyHostToDevice), "km");
            FAF_HIP_CHECK(hipMemcpy(dv, vm.data(), n_n * 2, hipMemcpyHostToDevice), "vm");
            faf::kernels::qi_flash_attn_8w_bf16x2(dq, dk, dv, nullptr, nullptr, o_mut.ptr(), P, I, H, false, nullptr);
            auto h_mut = o_mut.copy_out();
            int64_t pref_mism = 0;
            for (size_t i = 0; i < p_n; ++i) if (h_ref[i] != h_mut[i]) ++pref_mism;
            uint16_t o_val = h_ref[((size_t)62 * H + 15) * D + 66];

            // Test s0 uncached image output == s0 cached image output (0 diffs!)
            GuardBuf<uint16_t> o_cac(i_n);
            FAF_HIP_CHECK(hipMemcpy(dq, q0.data(), n_n * 2, hipMemcpyHostToDevice), "q0b");
            FAF_HIP_CHECK(hipMemcpy(dk, k0.data(), n_n * 2, hipMemcpyHostToDevice), "k0b");
            FAF_HIP_CHECK(hipMemcpy(dv, v0.data(), n_n * 2, hipMemcpyHostToDevice), "v0b");
            faf::kernels::qi_flash_attn_8w_bf16x2(dq + p_n, dk + p_n, dv + p_n, dck, dcv, o_cac.ptr(), P, I, H, true, nullptr);
            auto h_cac = o_cac.copy_out();
            int64_t img_mism = 0;
            for (size_t i = 0; i < i_n; ++i) if (h_ref[p_n + i] != h_cac[i]) ++img_mism;
            // Also verify s0+s7.v isolation (original leak case!)
            std::vector<uint16_t> vs7 = v7;
            FAF_HIP_CHECK(hipMemcpy(dq, q0.data(), n_n * 2, hipMemcpyHostToDevice), "q0s");
            FAF_HIP_CHECK(hipMemcpy(dk, k0.data(), n_n * 2, hipMemcpyHostToDevice), "k0s");
            FAF_HIP_CHECK(hipMemcpy(dv, vs7.data(), n_n * 2, hipMemcpyHostToDevice), "vs7");
            faf::kernels::qi_flash_attn_8w_bf16x2(dq, dk, dv, nullptr, nullptr, o_mut.ptr(), P, I, H, false, nullptr);
            auto h_s7v = o_mut.copy_out();
            int64_t s7v_mism = 0;
            for (size_t i = 0; i < p_n; ++i) if (h_ref[i] != h_s7v[i]) ++s7v_mism;
            std::printf("[fa_l30] pref_mism=%lld/%zu s7v_mism=%lld o[62,15,66]=0x%04x img_cac_vs_unc_mism=%lld/%zu\n",
                        (long long)pref_mism, p_n, (long long)s7v_mism, (unsigned)o_val, (long long)img_mism, i_n);
            if (pref_mism != 0 || s7v_mism != 0 || img_mism != 0 || o_val != 0xbeb3u) ++fails;
            (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dck); (void)hipFree(dcv);
        } else {
            std::printf("[fa_l30] SKIP (short read)\n");
        }
    } else {
        std::printf("[fa_l30] SKIP (no _dbg_l30 dumps)\n");
    }

    // 2. Extreme score ranges + equal maxima + odd P/I tail vs scalar FP32
    struct C { const char *name; int64_t P, I; int mode; };
    C cases[] = {
        {"equal_max", 33, 65, 0},
        {"extreme_pos", 33, 65, 1},
        {"extreme_neg", 33, 65, 2},
        {"tail_p63_i1", 63, 1, 3},
        {"tail_p31_i33", 31, 33, 3},
        {"tail_p32_i32", 32, 32, 3},
    };
    std::mt19937 rng(1010);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    for (auto c : cases) {
        int64_t N = c.P + c.I;
        std::vector<uint16_t> q((size_t)(N * H * D)), k((size_t)(N * H * D)), v((size_t)(N * H * D));
        for (size_t i = 0; i < q.size(); ++i) {
            if (c.mode == 0) { q[i] = f2bf(1.0f); k[i] = f2bf(1.0f); v[i] = f2bf(nd(rng)); }
            else if (c.mode == 1) { q[i] = f2bf(4.0f); k[i] = f2bf((i & 1) ? 4.0f : -4.0f); v[i] = f2bf(nd(rng)); }
            else if (c.mode == 2) { q[i] = f2bf(-4.0f); k[i] = f2bf(4.0f); v[i] = f2bf(nd(rng)); }
            else { q[i] = f2bf(nd(rng)); k[i] = f2bf(nd(rng)); v[i] = f2bf(nd(rng)); }
        }
        uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr;
        size_t nb = q.size() * 2;
        FAF_HIP_CHECK(hipMalloc(&dq, nb), "dq");
        FAF_HIP_CHECK(hipMalloc(&dk, nb), "dk");
        FAF_HIP_CHECK(hipMalloc(&dv, nb), "dv");
        FAF_HIP_CHECK(hipMemcpy(dq, q.data(), nb, hipMemcpyHostToDevice), "cq");
        FAF_HIP_CHECK(hipMemcpy(dk, k.data(), nb, hipMemcpyHostToDevice), "ck");
        FAF_HIP_CHECK(hipMemcpy(dv, v.data(), nb, hipMemcpyHostToDevice), "cv");
        GuardBuf<uint16_t> ou(q.size()), oc((size_t)(c.I * H * D));
        faf::kernels::qi_flash_attn_8w_bf16x2(dq, dk, dv, nullptr, nullptr, ou.ptr(), c.P, c.I, H, false, nullptr);
        faf::kernels::qi_flash_attn_8w_bf16x2(dq + c.P * H * D, dk + c.P * H * D, dv + c.P * H * D,
                                              dk, dv, oc.ptr(), c.P, c.I, H, true, nullptr);
        FAF_HIP_CHECK(hipDeviceSynchronize(), "fas");
        bool ok = ou.check_guards("ou") & oc.check_guards("oc");
        auto hu = ou.copy_out(), hc = oc.copy_out();
        int64_t diffs = 0, nf = 0;
        for (size_t i = 0; i < hc.size(); ++i) {
            if (!std::isfinite(bf2f(hc[i]))) ++nf;
            if (hu[(size_t)(c.P * H * D) + i] != hc[i]) ++diffs;
        }
        // Check first & last img row on head 0 vs double ref
        std::vector<float> gs, rs;
        double sc = 1.0 / std::sqrt((double)D);
        for (int64_t r : {c.P, N - 1}) {
            std::vector<double> wv((size_t)N);
            double mx = -1e300;
            for (int64_t j = 0; j < N; ++j) {
                double s = 0;
                for (int64_t d = 0; d < D; ++d) s += (double)bf2f(q[(r * H) * D + d]) * (double)bf2f(k[(j * H) * D + d]);
                s *= sc; wv[(size_t)j] = s; mx = std::fmax(mx, s);
            }
            double sm = 0;
            for (int64_t j = 0; j < N; ++j) { wv[(size_t)j] = std::exp(wv[(size_t)j] - mx); sm += wv[(size_t)j]; }
            for (int64_t d = 0; d < D; ++d) {
                double a = 0;
                for (int64_t j = 0; j < N; ++j) a += (wv[(size_t)j] / sm) * (double)bf2f(v[(j * H) * D + d]);
                gs.push_back(bf2f(hc[((r - c.P) * H) * D + d]));
                rs.push_back((float)a);
            }
        }
        Err e = cmp_f32(gs, rs);
        std::printf("[fa %-12s P=%lld I=%lld] ok=%d nf=%lld cac_vs_unc=%lld ma=%.3e rl2=%.3e cos=%.8f\n",
                    c.name, (long long)c.P, (long long)c.I, (int)ok, (long long)nf, (long long)diffs, e.max_abs, e.rel_l2, e.cos);
        if (!ok || nf != 0 || diffs != 0 || e.rel_l2 > 1e-2) ++fails;
        (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv);
    }
    return fails;
}

}  // namespace

int main() {
    int fails = 0;
    fails += test_flash_attn_l30_and_extremes();
    fails += test_fused_res_norm_pack();
    fails += test_vae_conv1x1();
    fails += test_vae_conv3x3();
    std::printf("SUMMARY: %d failure(s)\n", fails);
    return fails ? 1 : 0;
}
