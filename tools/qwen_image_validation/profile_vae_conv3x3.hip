// Independent sub-stage profiler for Qwen-Image 2.1 VAE conv3x3 on gfx1151.
// Splits every real decoder conv3x3 shape into:
//   1. w_pad    (vae_pad_w_bf16 when K_raw != K_pad)
//   2. im2col   (vae_im2col_f32_to_bf16x2: input materialisation)
//   3. gemm_hi  (linear_bf16w_wmma col_hi @ W^T)
//   4. gemm_lo  (linear_bf16w_wmma col_lo @ W^T)
//   5. scatter  (vae_scatter_sum_bias_f32: output materialisation)
// Also reports logical bytes moved per sub-stage vs total wall time so we can compare
// directly against measured physical DRAM/MALL traffic (amd_df perf counters when exposed).

#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"
#include "runtime/device_buffer.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using faf::kernels::Act;

uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }

template <typename Fn>
double time_ms(hipStream_t st, Fn &&fn, int reps = 5) {
    fn();
    FAF_HIP_CHECK(hipStreamSynchronize(st), "warm");
    hipEvent_t e0, e1;
    FAF_HIP_CHECK(hipEventCreate(&e0), "e0");
    FAF_HIP_CHECK(hipEventCreate(&e1), "e1");
    FAF_HIP_CHECK(hipEventRecord(e0, st), "r0");
    for (int i = 0; i < reps; ++i) fn();
    FAF_HIP_CHECK(hipEventRecord(e1, st), "r1");
    FAF_HIP_CHECK(hipEventSynchronize(e1), "s1");
    float ms = 0;
    FAF_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "et");
    FAF_HIP_CHECK(hipEventDestroy(e0), "d0");
    FAF_HIP_CHECK(hipEventDestroy(e1), "d1");
    return (double)ms / reps;
}

}  // namespace

int main() {
    hipStream_t st = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&st), "stream");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // All 40 real conv3x3 calls in Qwen-Image 2.1 VAE decoder (1024x1024)
    struct Shape { const char *name; int64_t Cin, Cout, H, W, cnt; };
    Shape shapes[] = {
        {"d_conv1",    64, 1152,   64,   64, 1},
        {"mid_res",  1152, 1152,   64,   64, 4},
        {"s0_64",    1152, 1152,   64,   64, 6},
        {"s0_up",    1152, 1152,  128,  128, 1},
        {"s1_128",   1152, 1152,  128,  128, 6},
        {"s1_up",    1152, 1152,  256,  256, 1},
        {"s2_256a",  1152,  576,  256,  256, 1},
        {"s2_256",    576,  576,  256,  256, 5},
        {"s2_up",     576,  576,  512,  512, 1},
        {"s3_512a",   576,  288,  512,  512, 1},
        {"s3_512",    288,  288,  512,  512, 5},
        {"s3_up",     288,  288, 1024, 1024, 1},
        {"s4_1024a",  288,  144, 1024, 1024, 1},
        {"s4_1024",   144,  144, 1024, 1024, 5},
        {"head",      144,    4, 1024, 1024, 1},
    };

    double sum_wp = 0, sum_im = 0, sum_gh = 0, sum_gl = 0, sum_sc = 0, sum_e2e = 0;
    double log_im_gb = 0, log_gemm_gb = 0, log_sc_gb = 0;
    std::printf("%-9s %3s %5s | %7s %7s %7s %7s %7s | %7s | %8s %8s %8s\n",
                "stage", "cnt", "mcap", "wpad", "im2col", "gemm_hi", "gemm_lo", "scatter", "x_cnt", "im_GB", "gm_GB", "sc_GB");
    std::printf("------------------------------------------------------------------------------------------------------\n");

    for (const auto &sh : shapes) {
        const int64_t K_raw = sh.Cin * 9;
        const int64_t K_pad = (K_raw + 63) & ~63LL;
        const int64_t mcap = (K_pad >= 8192 && sh.H <= 128) ? 512 : 1024;
        const int64_t max_sh = std::max<int64_t>(1, mcap / sh.W);

        std::vector<float> xh((size_t)(sh.Cin * sh.H * sh.W)), bh((size_t)sh.Cout);
        std::vector<uint16_t> wh((size_t)(sh.Cout * K_raw));
        for (auto &v : xh) v = nd(rng);
        for (auto &v : bh) v = nd(rng) * 0.1f;
        for (auto &v : wh) v = f_to_bf(nd(rng) * 0.05f);

        faf::DeviceBuffer<float> x(xh.size(), "x"), b(bh.size(), "b"), y((size_t)(sh.Cout * sh.H * sh.W), "y");
        faf::DeviceBuffer<uint16_t> w(wh.size(), "w"), wp((size_t)(sh.Cout * K_pad), "wp");
        faf::DeviceBuffer<uint16_t> ch((size_t)(mcap * K_pad), "ch"), cl((size_t)(mcap * K_pad), "cl");
        faf::DeviceBuffer<float> yh((size_t)(mcap * sh.Cout), "yh"), yl((size_t)(mcap * sh.Cout), "yl");
        FAF_HIP_CHECK(hipMemcpy(x.get(), xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "x");
        FAF_HIP_CHECK(hipMemcpy(b.get(), bh.data(), bh.size() * 4, hipMemcpyHostToDevice), "b");
        FAF_HIP_CHECK(hipMemcpy(w.get(), wh.data(), wh.size() * 2, hipMemcpyHostToDevice), "w");

        const bool need_wpad = (K_raw != K_pad);
        const uint16_t *w_use = need_wpad ? wp.get() : w.get();
        double twp = 0.0;
        if (need_wpad) {
            twp = time_ms(st, [&]() { faf::kernels::vae_pad_w_bf16(w.get(), wp.get(), sh.Cout, K_raw, K_pad, st); }, 5);
        }

        auto do_im = [&]() {
            for (int64_t oh0 = 0; oh0 < sh.H; oh0 += max_sh) {
                int64_t s = std::min<int64_t>(max_sh, sh.H - oh0);
                faf::kernels::vae_im2col_f32_to_bf16x2(x.get(), ch.get(), cl.get(), sh.Cin, sh.H, sh.W, 3, 3, 1, oh0, s, K_pad, st);
            }
        };
        auto do_gh = [&]() {
            for (int64_t oh0 = 0; oh0 < sh.H; oh0 += max_sh) {
                int64_t s = std::min<int64_t>(max_sh, sh.H - oh0);
                faf::kernels::linear_bf16w_wmma(ch.get(), w_use, yh.get(), s * sh.W, sh.Cout, K_pad, Act::BF16, Act::F32, st);
            }
        };
        auto do_gl = [&]() {
            for (int64_t oh0 = 0; oh0 < sh.H; oh0 += max_sh) {
                int64_t s = std::min<int64_t>(max_sh, sh.H - oh0);
                faf::kernels::linear_bf16w_wmma(cl.get(), w_use, yl.get(), s * sh.W, sh.Cout, K_pad, Act::BF16, Act::F32, st);
            }
        };
        auto do_sc = [&]() {
            for (int64_t oh0 = 0; oh0 < sh.H; oh0 += max_sh) {
                int64_t s = std::min<int64_t>(max_sh, sh.H - oh0);
                faf::kernels::vae_scatter_sum_bias_f32(yh.get(), yl.get(), b.get(), y.get(), sh.Cout, sh.H, sh.W, oh0, s, st);
            }
        };
        auto do_e2e = [&]() {
            if (need_wpad) faf::kernels::vae_pad_w_bf16(w.get(), wp.get(), sh.Cout, K_raw, K_pad, st);
            for (int64_t oh0 = 0; oh0 < sh.H; oh0 += max_sh) {
                int64_t s = std::min<int64_t>(max_sh, sh.H - oh0);
                faf::kernels::vae_im2col_f32_to_bf16x2(x.get(), ch.get(), cl.get(), sh.Cin, sh.H, sh.W, 3, 3, 1, oh0, s, K_pad, st);
                faf::kernels::linear_bf16w_wmma(ch.get(), w_use, yh.get(), s * sh.W, sh.Cout, K_pad, Act::BF16, Act::F32, st);
                faf::kernels::linear_bf16w_wmma(cl.get(), w_use, yl.get(), s * sh.W, sh.Cout, K_pad, Act::BF16, Act::F32, st);
                faf::kernels::vae_scatter_sum_bias_f32(yh.get(), yl.get(), b.get(), y.get(), sh.Cout, sh.H, sh.W, oh0, s, st);
            }
        };

        int reps = (sh.H >= 512) ? 3 : 5;
        double tim = time_ms(st, do_im, reps);
        double tgh = time_ms(st, do_gh, reps);
        double tgl = time_ms(st, do_gl, reps);
        double tsc = time_ms(st, do_sc, reps);
        double te2e = time_ms(st, do_e2e, reps);

        double hw = (double)(sh.H * sh.W);
        // Logical bytes per call:
        // im2col: read x (9x expanded logically) + write col_hi+col_lo
        double b_im = sh.cnt * (hw * K_raw * 4.0 + hw * K_pad * 4.0) / 1e9;
        // gemm x2: read col_hi+col_lo + read W x2 + write y_hi+y_lo
        double b_gm = sh.cnt * (hw * K_pad * 4.0 + 2.0 * sh.Cout * K_pad * 2.0 + hw * sh.Cout * 8.0) / 1e9;
        // scatter: read y_hi+y_lo + write y
        double b_sc = sh.cnt * (hw * sh.Cout * 8.0 + hw * sh.Cout * 4.0) / 1e9;

        sum_wp += twp * sh.cnt;
        sum_im += tim * sh.cnt;
        sum_gh += tgh * sh.cnt;
        sum_gl += tgl * sh.cnt;
        sum_sc += tsc * sh.cnt;
        sum_e2e += te2e * sh.cnt;
        log_im_gb += b_im; log_gemm_gb += b_gm; log_sc_gb += b_sc;

        std::printf("%-9s %3lld %5lld | %7.2f %7.2f %7.2f %7.2f %7.2f | %7.1f | %8.2f %8.2f %8.2f\n",
                    sh.name, (long long)sh.cnt, (long long)mcap,
                    twp * sh.cnt, tim * sh.cnt, tgh * sh.cnt, tgl * sh.cnt, tsc * sh.cnt,
                    te2e * sh.cnt, b_im, b_gm, b_sc);
    }
    std::printf("------------------------------------------------------------------------------------------------------\n");
    std::printf("WEIGHTED SUM (40 conv3x3): wpad=%.1f ms  im2col=%.1f ms (%.1f%%)  gemm_hi=%.1f ms (%.1f%%)  "
                "gemm_lo=%.1f ms (%.1f%%)  scatter=%.1f ms (%.1f%%)  sum=%.1f ms  e2e=%.1f ms\n",
                sum_wp, sum_im, 100.0 * sum_im / sum_e2e,
                sum_gh, 100.0 * sum_gh / sum_e2e,
                sum_gl, 100.0 * sum_gl / sum_e2e,
                sum_sc, 100.0 * sum_sc / sum_e2e,
                sum_wp + sum_im + sum_gh + sum_gl + sum_sc, sum_e2e);
    std::printf("LOGICAL BYTES (40 conv3x3): im2col=%.1f GB  gemm_x2=%.1f GB  scatter=%.1f GB  total=%.1f GB\n",
                log_im_gb, log_gemm_gb, log_sc_gb, log_im_gb + log_gemm_gb + log_sc_gb);
    return 0;
}
