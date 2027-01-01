// Decisive edge-case & numerical-accuracy test for opt6 kernels:
//   1. qi_flash_attn_8w_bf16x2 across all 6 standardized widths (864..1056 x 1024) + odd tails:
//      - Guard bytes untouched, zero non-finite values, padding isolation.
//      - cached vs uncached[P:] bit-identical (0 diffs).
//      - Numerical accuracy vs scalar FP32 reference (causal text + bidirectional image rows).
//   2. vae_pack_conv3x3_w_bf16 + vae_conv3x3_direct_pk_bf16x2_f32:
//      - d_conv1 (64->1152, 64x64), mid/stage odd shapes (288->144, 17x19), head (144->4, 33x35 & 128x128).
//      - Guard bytes untouched, zero non-finite values, border & interior parity vs scalar FP32 conv2d.

#include "kernels/qwen_image21.hpp"
#include "common/hip_check.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
    static constexpr size_t kGuard = 128;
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
        FAF_HIP_CHECK(hipMemcpy(head.data(), raw, gbytes, hipMemcpyDeviceToHost), "guard head");
        FAF_HIP_CHECK(hipMemcpy(tail.data(), raw + guard_elems + n_elems, gbytes, hipMemcpyDeviceToHost), "guard tail");
        for (size_t i = 0; i < gbytes; ++i) {
            if (head[i] != 0xA5 || tail[i] != 0xA5) {
                std::fprintf(stderr, "FAIL guard %s corrupted at byte %zu\n", tag, i);
                return false;
            }
        }
        return true;
    }
    std::vector<T> copy_out() const {
        std::vector<T> out(n_elems);
        FAF_HIP_CHECK(hipMemcpy(out.data(), raw + guard_elems, n_elems * sizeof(T), hipMemcpyDeviceToHost), "guard copy");
        return out;
    }
};

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2 = 0.0;
    double cos = 1.0;
    int nonfin = 0;
};

ErrStats cmp_f32(const std::vector<float> &got, const std::vector<float> &ref) {
    double max_abs = 0.0, err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    int nonfin = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        float g = got[i], r = ref[i];
        if (!std::isfinite(g)) { ++nonfin; continue; }
        double d = (double)g - (double)r;
        double a = std::fabs(d);
        if (a > max_abs) max_abs = a;
        err2 += d * d;
        ref2 += (double)r * r;
        got2 += (double)g * g;
        dot += (double)g * r;
    }
    ErrStats s;
    s.max_abs = max_abs;
    s.rel_l2 = ref2 > 0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    s.cos = (ref2 > 0 && got2 > 0) ? dot / std::sqrt(ref2 * got2) : 0.0;
    s.nonfin = nonfin;
    return s;
}

int test_flash_attn_case(int64_t P, int64_t I, int64_t H, bool check_fp32_ref, uint32_t seed) {
    const int64_t D = 128;
    const int64_t N = P + I;
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<uint16_t> q((size_t)(N * H * D)), k((size_t)(N * H * D)), v((size_t)(N * H * D));
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = f2bf(dist(rng));
        k[i] = f2bf(dist(rng));
        v[i] = f2bf(dist(rng));
    }

    uint16_t *dq = nullptr, *dk = nullptr, *dv = nullptr, *dck = nullptr, *dcv = nullptr;
    size_t n_bytes = q.size() * 2;
    size_t p_bytes = (size_t)(P * H * D) * 2;
    size_t i_bytes = (size_t)(I * H * D) * 2;
    FAF_HIP_CHECK(hipMalloc(&dq, n_bytes), "dq");
    FAF_HIP_CHECK(hipMalloc(&dk, n_bytes), "dk");
    FAF_HIP_CHECK(hipMalloc(&dv, n_bytes), "dv");
    FAF_HIP_CHECK(hipMalloc(&dck, p_bytes), "dck");
    FAF_HIP_CHECK(hipMalloc(&dcv, p_bytes), "dcv");
    FAF_HIP_CHECK(hipMemcpy(dq, q.data(), n_bytes, hipMemcpyHostToDevice), "cp q");
    FAF_HIP_CHECK(hipMemcpy(dk, k.data(), n_bytes, hipMemcpyHostToDevice), "cp k");
    FAF_HIP_CHECK(hipMemcpy(dv, v.data(), n_bytes, hipMemcpyHostToDevice), "cp v");
    FAF_HIP_CHECK(hipMemcpy(dck, k.data(), p_bytes, hipMemcpyHostToDevice), "cp ck");
    FAF_HIP_CHECK(hipMemcpy(dcv, v.data(), p_bytes, hipMemcpyHostToDevice), "cp cv");

    GuardBuf<uint16_t> out_unc((size_t)(N * H * D));
    GuardBuf<uint16_t> out_cac((size_t)(I * H * D));

    faf::kernels::qi_flash_attn_8w_bf16x2(dq, dk, dv, nullptr, nullptr, out_unc.ptr(), P, I, H, false, nullptr);
    faf::kernels::qi_flash_attn_8w_bf16x2(dq + P * H * D, dk + P * H * D, dv + P * H * D,
                                          dck, dcv, out_cac.ptr(), P, I, H, true, nullptr);
    FAF_HIP_CHECK(hipDeviceSynchronize(), "fa sync");

    int fails = 0;
    if (!out_unc.check_guards("fa_unc")) ++fails;
    if (!out_cac.check_guards("fa_cac")) ++fails;

    auto hu = out_unc.copy_out();
    auto hc = out_cac.copy_out();
    int64_t diffs = 0, nonfin = 0;
    for (size_t i = 0; i < hc.size(); ++i) {
        if (!std::isfinite(bf2f(hc[i]))) ++nonfin;
        if (hu[(size_t)(P * H * D) + i] != hc[i]) ++diffs;
    }
    for (int64_t i = 0; i < P * H * D; ++i) {
        if (!std::isfinite(bf2f(hu[(size_t)i]))) ++nonfin;
    }

    // Check against scalar FP32 reference on sampled rows (prefix + img start/mid/tail)
    ErrStats st;
    if (check_fp32_ref) {
        std::vector<int64_t> rows;
        if (P > 0) { rows.push_back(0); rows.push_back(P / 2); rows.push_back(P - 1); }
        rows.push_back(P);
        if (I > 2) rows.push_back(P + I / 2);
        if (I > 1) rows.push_back(P + I - 1);
        std::vector<int64_t> heads = {0, H / 2, H - 1};
        std::vector<float> got, ref;
        const double scale = 1.0 / std::sqrt((double)D);
        for (int64_t h : heads) {
            for (int64_t r : rows) {
                int64_t kv_end = (r < P) ? (r + 1) : N;
                std::vector<double> sc((size_t)kv_end);
                double mx = -1e300;
                const size_t qoff = (size_t)((r * H + h) * D);
                for (int64_t c = 0; c < kv_end; ++c) {
                    const size_t koff = (size_t)((c * H + h) * D);
                    double s = 0.0;
                    for (int64_t d = 0; d < D; ++d) s += (double)bf2f(q[qoff + d]) * (double)bf2f(k[koff + d]);
                    s *= scale;
                    sc[(size_t)c] = s;
                    if (s > mx) mx = s;
                }
                double sum = 0.0;
                for (int64_t c = 0; c < kv_end; ++c) { sc[(size_t)c] = std::exp(sc[(size_t)c] - mx); sum += sc[(size_t)c]; }
                for (int64_t d = 0; d < D; ++d) {
                    double acc = 0.0;
                    for (int64_t c = 0; c < kv_end; ++c) acc += sc[(size_t)c] * (double)bf2f(v[(size_t)((c * H + h) * D + d)]);
                    ref.push_back((float)(acc / sum));
                    got.push_back(bf2f(hu[qoff + (size_t)d]));
                }
            }
        }
        st = cmp_f32(got, ref);
        if (st.nonfin > 0 || st.rel_l2 > 5e-3 || st.cos < 0.99999) ++fails;
    }

    if (diffs != 0 || nonfin != 0) ++fails;
    std::printf("[FA] P=%2lld I=%4lld H=%2lld  diffs_cac_vs_unc=%lld nonfin=%lld",
                (long long)P, (long long)I, (long long)H, (long long)diffs, (long long)nonfin);
    if (check_fp32_ref) {
        std::printf("  fp32_ref: max_abs=%.6f rel_l2=%.3e cos=%.8f", st.max_abs, st.rel_l2, st.cos);
    }
    std::printf("  %s\n", fails == 0 ? "PASS" : "FAIL");

    (void)hipFree(dq); (void)hipFree(dk); (void)hipFree(dv); (void)hipFree(dck); (void)hipFree(dcv);
    return fails;
}

int test_vae_conv3x3_case(int64_t Cin, int64_t Cout, int64_t H, int64_t W, bool check_all_ref, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 0.25f);
    std::vector<float> x((size_t)(Cin * H * W));
    std::vector<uint16_t> w((size_t)(Cout * Cin * 9));
    std::vector<float> b((size_t)Cout);
    for (auto &v : x) v = dist(rng);
    for (auto &v : w) v = f2bf(dist(rng) * 0.2f);
    for (auto &v : b) v = dist(rng) * 0.1f;

    float *dx = nullptr, *db = nullptr;
    uint16_t *dw = nullptr, *dwp = nullptr;
    int64_t pk_n = ((Cout + 15) >> 4) * (Cin >> 4) * 9 * 256;
    FAF_HIP_CHECK(hipMalloc(&dx, x.size() * 4), "dx");
    FAF_HIP_CHECK(hipMalloc(&dw, w.size() * 2), "dw");
    FAF_HIP_CHECK(hipMalloc(&dwp, (size_t)pk_n * 2), "dwp");
    FAF_HIP_CHECK(hipMalloc(&db, b.size() * 4), "db");
    FAF_HIP_CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "cp x");
    FAF_HIP_CHECK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice), "cp w");
    FAF_HIP_CHECK(hipMemcpy(db, b.data(), b.size() * 4, hipMemcpyHostToDevice), "cp b");

    GuardBuf<float> out((size_t)(Cout * H * W));
    faf::kernels::vae_pack_conv3x3_w_bf16(dw, dwp, Cin, Cout, nullptr);
    faf::kernels::vae_conv3x3_direct_pk_bf16x2_f32(dx, dwp, db, out.ptr(), Cin, Cout, H, W, nullptr);
    FAF_HIP_CHECK(hipDeviceSynchronize(), "vae sync");

    int fails = 0;
    if (!out.check_guards("vae_conv3x3")) ++fails;
    auto hout = out.copy_out();
    int nonfin = 0;
    for (float v : hout) if (!std::isfinite(v)) ++nonfin;
    if (nonfin != 0) ++fails;

    // Scalar FP32 reference across full output (small shapes) or borders + interior (large shapes)
    std::vector<float> got, ref;
    auto eval_pt = [&](int64_t co, int64_t oh, int64_t ow) {
        double acc = b[(size_t)co];
        for (int64_t ci = 0; ci < Cin; ++ci) {
            for (int64_t kh = 0; kh < 3; ++kh) {
                int64_t ih = oh + kh - 1;
                if (ih < 0 || ih >= H) continue;
                for (int64_t kw = 0; kw < 3; ++kw) {
                    int64_t iw = ow + kw - 1;
                    if (iw < 0 || iw >= W) continue;
                    acc += (double)x[(size_t)((ci * H + ih) * W + iw)]
                         * (double)bf2f(w[(size_t)(((co * Cin + ci) * 3 + kh) * 3 + kw)]);
                }
            }
        }
        ref.push_back((float)acc);
        got.push_back(hout[(size_t)((co * H + oh) * W + ow)]);
    };

    if (check_all_ref) {
        for (int64_t co = 0; co < Cout; ++co)
            for (int64_t oh = 0; oh < H; ++oh)
                for (int64_t ow = 0; ow < W; ++ow)
                    eval_pt(co, oh, ow);
    } else {
        std::vector<int64_t> cos = {0, Cout / 2, Cout - 1};
        if (Cout > 16) { cos.push_back(15); cos.push_back(16); cos.push_back(47 % Cout); cos.push_back(48 % Cout); }
        std::vector<std::pair<int64_t, int64_t>> pts = {
            {0, 0}, {0, 1}, {0, W - 1}, {1, 0}, {H - 1, 0}, {H - 1, W - 1},
            {H / 2, W / 2}, {H / 2 - 1, W / 2}, {7, 15}, {8, 16}, {H - 2, W - 2}
        };
        for (int64_t co : cos)
            for (auto [oh, ow] : pts)
                if (oh >= 0 && oh < H && ow >= 0 && ow < W)
                    eval_pt(co, oh, ow);
    }

    ErrStats st = cmp_f32(got, ref);
    if (st.nonfin > 0 || st.rel_l2 > 1e-4 || st.cos < 0.999999) ++fails;
    std::printf("[VAE] Cin=%4lld Cout=%4lld %4lldx%-4lld nonfin=%d  fp32_ref(%zu pts): max_abs=%.6f rel_l2=%.3e cos=%.8f  %s\n",
                (long long)Cin, (long long)Cout, (long long)H, (long long)W,
                nonfin, ref.size(), st.max_abs, st.rel_l2, st.cos, fails == 0 ? "PASS" : "FAIL");

    (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dwp); (void)hipFree(db);
    return fails;
}

}  // namespace

int main() {
    int fails = 0;
    // All 6 standardized widths at H=1024 + awkward non-multiple-of-128 & odd tails
    fails += test_flash_attn_case(33, 3456, 32, false, 101);  // 864x1024
    fails += test_flash_attn_case(33, 3584, 32, false, 102);  // 896x1024
    fails += test_flash_attn_case(33, 3712, 32, false, 103);  // 928x1024
    fails += test_flash_attn_case(33, 3968, 32, false, 104);  // 992x1024
    fails += test_flash_attn_case(33, 4096, 32, true,  105);  // 1024x1024 + FP32 ref
    fails += test_flash_attn_case(33, 4224, 32, false, 106);  // 1056x1024
    fails += test_flash_attn_case(17,  259, 32, true,  107);  // odd tail + FP32 ref
    fails += test_flash_attn_case(33,  513,  8, true,  108);  // odd row 513 + FP32 ref

    // VAE direct packed conv3x3 shapes (borders, non-mult-16 Cout, odd H/W, real d_conv1/head)
    fails += test_vae_conv3x3_case( 64, 1152,  64,  64, false, 201); // d_conv1 exact
    fails += test_vae_conv3x3_case( 64,   96,  17,  19, true,  202); // odd H/W full ref
    fails += test_vae_conv3x3_case(144,    4,  33,  35, true,  203); // head odd H/W full ref
    fails += test_vae_conv3x3_case(144,    4, 128, 128, false, 204); // head tile edges
    fails += test_vae_conv3x3_case(288,  144,  32,  32, false, 205); // stage4
    fails += test_vae_conv3x3_case(144,  144, 128, 128, false, 206); // stage4 large tile

    std::printf("SUMMARY: %d failure(s)\n", fails);
    return fails == 0 ? 0 : 1;
}
