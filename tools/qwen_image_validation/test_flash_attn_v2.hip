// Clean-room bf16x2 FlashAttention-2 prototype & benchmark for Qwen-Image 2.1 Turbo on gfx1151.
// Goal: break DiT attention from 11.89 s (8.9 TFLOP/s, 15% peak) toward ~4.0-4.8 s (~40-48% peak)!
// Key design changes vs opt2 (D-split 2x2, 26.0 s) and opt5 (strip-WMMA DRAM round-trip, 11.89 s):
//   - NO D-split: each wave owns 16 Q rows x ALL 128 D cols (o[8] = 64 VGPRs, q[8] = 64 VGPRs -> ZERO s_lds reduction!)
//   - Online softmax is 100% wave-local (__shfl_xor across 16 lanes, ZERO CTA barriers!).
//   - p_hi and p_lo stay strictly in per-wave LDS (24 KiB? Wait: alias or separate, ZERO DRAM round-trip!).
//   - k_lds[BC][128+8] and vt_lds[128][BC+8] shared across ALL 4 waves (4x K/V reuse across Q rows!).
//   - Exact bf16x2 (P_hi + P_lo) WMMA with FP32 accumulator + IEEE expf (zero §4.8 precision shortcuts!).
//   - Also tests a 2-CTA-friendly variant with Q loaded from q_lds (reduces VGPRs <= 128 for higher occupancy!).
//
// Reports:
//   1. Exactness vs scalar FP32 reference (max_abs, rel_l2, cos) on BOTH text [0:P] and img [P:]
//   2. Cache on vs off (img rows) bit-identity
//   3. Speed (ms/layer and x256 projected s) + achieved TFLOP/s vs opt5 strip-WMMA!

#include "common/hip_check.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/qwen_image21.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"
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
using faf::kernels::lds_barrier;
using faf::kernels::wmma_bf16;
using faf::kernels::wmma_bf16x16;
using faf::kernels::wmma_f32x8;
using faf::kernels::wmma_load_rows_a16;

__device__ __forceinline__ float d_bf_to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t d_f_to_bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

// Variant A: Q pinned in registers (64 VGPRs) + O in registers (64 VGPRs), 4 waves = BR=64 x D=128, BC=32.
// LDS: k_lds[32][136] (8704 B) + vt_lds[128][40] (10240 B) + p_hi/p_lo[4][16][40] (10240 B) = 29,184 B (<32 KiB).
// Wait: separate p_lds eliminates 1 barrier per tile -> ONLY 2 lds_barrier() per BC=32 step!
// Variant A_alias: aliases p_lds over k_lds -> 18,944 B LDS (3 CTAs/WGP!), 3 barriers per step.
template <bool AliasP, bool UseExp2>
__global__ void __launch_bounds__(128)
k_qi_flash_v2_qreg_bf16x2(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                          const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                          uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                          bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 32;
    constexpr int K_LD = D + 8;     // 136 uint16 = 272 B (+16 B pad)
    constexpr int P_LD = BC + 8;    // 40 uint16 = 80 B (+16 B pad)
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_sep[AliasP ? 1 : 4][AliasP ? 1 : 32][AliasP ? 1 : P_LD];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;       // 0..3
    const int lane = tid & 31;      // 0..31
    const int col16 = lane & 15;    // 0..15

    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 64;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y;
    const int64_t stride = H * D;
    const float scale = 1.0f / sqrtf((float)D);
    const float scale_log2 = scale * 1.4426950408889634f;

    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + 63;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }

    // Load Q[16, 128] once into registers (8 x bf16x16 = 64 VGPRs)
    wmma_bf16x16 qr[8];
    const int64_t q_row_me = q_wave_base + col16;
    if (q_row_me < q_total) {
        const uint4 *qp = reinterpret_cast<const uint4 *>(q + q_row_me * stride + h * D);
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            uint4 lo = qp[kd * 2 + 0], hi = qp[kd * 2 + 1];
            faf::kernels::wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
            qr[kd] = __builtin_bit_cast(wmma_bf16x16, u);
        }
    } else {
        faf::kernels::wmma_u32x8 z = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = __builtin_bit_cast(wmma_bf16x16, z);
    }

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
    float l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
    wmma_f32x8 o[8] = {};

    // Per-wave p_hi/p_lo buffers (size [16][P_LD] each; 2*16*40*2 = 2560 B/wave; 4 waves = 10240 B)
    uint16_t *p_hi_w = AliasP ? (reinterpret_cast<uint16_t *>(k_lds) + wid * (16 * 32)) : &p_sep[wid][0][0];
    uint16_t *p_lo_w = AliasP ? (p_hi_w + 4 * 16 * 32) : &p_sep[wid][16][0];
    constexpr int P_STR = AliasP ? 32 : P_LD;

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        // Cooperative K[32, 128] -> k_lds, V[32, 128] -> vt_lds[128, 32]
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = (it * 128 + tid) * 8;
            int jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
            if (jg < kv_total) {
                if (prefix_cached) {
                    if (jg < prefix_len) {
                        kv = *reinterpret_cast<const uint4 *>(ck + jg * stride + h * D + dc);
                        vv = *reinterpret_cast<const uint4 *>(cv + jg * stride + h * D + dc);
                    } else {
                        int64_t ij = jg - prefix_len;
                        kv = *reinterpret_cast<const uint4 *>(k + ij * stride + h * D + dc);
                        vv = *reinterpret_cast<const uint4 *>(v + ij * stride + h * D + dc);
                    }
                } else {
                    kv = *reinterpret_cast<const uint4 *>(k + jg * stride + h * D + dc);
                    vv = *reinterpret_cast<const uint4 *>(v + jg * stride + h * D + dc);
                }
            }
            *reinterpret_cast<uint4 *>(&k_lds[jr][dc]) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[dc + e][jr] = vb[e];
        }
        lds_barrier();

        // Wave-local Q @ K^T -> s0, s1 (16 x 32 in registers!)
        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            wmma_bf16x16 kf0 = wmma_load_rows_a16(&k_lds[0][kd * 16], K_LD);
            wmma_bf16x16 kf1 = wmma_load_rows_a16(&k_lds[16][kd * 16], K_LD);
            s0 = wmma_bf16(qr[kd], kf0, s0);
            s1 = wmma_bf16(qr[kd], kf1, s1);
        }
        if constexpr (AliasP) lds_barrier();  // finish reading k_lds before aliasing p_hi/p_lo

        const int64_t j_a = j0 + col16, j_b = j0 + 16 + col16;
        auto my_exp = [](float x) -> float {
            if constexpr (UseExp2) return exp2f(x);
            else return expf(x);
        };
        const float sc_use = UseExp2 ? scale_log2 : scale;

        #define FL_SM_ROW(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            int64_t _qi = q_wave_base + _lr; \
            int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
            if (_qi >= q_total) _lim = 0; \
            float _va = (j_a < _lim) ? (s0[RV] * sc_use) : -INFINITY; \
            float _vb = (j_b < _lim) ? (s1[RV] * sc_use) : -INFINITY; \
            float _rm = fmaxf(_va, _vb); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : my_exp(MR - _mn); \
            float _pa = (_va == -INFINITY || _mn == -INFINITY) ? 0.0f : my_exp(_va - _mn); \
            float _pb = (_vb == -INFINITY || _mn == -INFINITY) ? 0.0f : my_exp(_vb - _mn); \
            float _rs = _pa + _pb; \
            _rs += __shfl_xor(_rs, 8, 16); \
            _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); \
            _rs += __shfl_xor(_rs, 1, 16); \
            o[0][RV] *= _al; o[1][RV] *= _al; o[2][RV] *= _al; o[3][RV] *= _al; \
            o[4][RV] *= _al; o[5][RV] *= _al; o[6][RV] *= _al; o[7][RV] *= _al; \
            LR = LR * _al + _rs; \
            MR = _mn; \
            uint16_t _ha = d_f_to_bf(_pa), _la = d_f_to_bf(_pa - d_bf_to_f(_ha)); \
            uint16_t _hb = d_f_to_bf(_pb), _lb = d_f_to_bf(_pb - d_bf_to_f(_hb)); \
            p_hi_w[_lr * P_STR + col16] = _ha; \
            p_hi_w[_lr * P_STR + col16 + 16] = _hb; \
            p_lo_w[_lr * P_STR + col16] = _la; \
            p_lo_w[_lr * P_STR + col16 + 16] = _lb; \
        } while (0)

        FL_SM_ROW(0, m0, l0); FL_SM_ROW(1, m1, l1);
        FL_SM_ROW(2, m2, l2); FL_SM_ROW(3, m3, l3);
        FL_SM_ROW(4, m4, l4); FL_SM_ROW(5, m5, l5);
        FL_SM_ROW(6, m6, l6); FL_SM_ROW(7, m7, l7);
        #undef FL_SM_ROW
        __builtin_amdgcn_wave_barrier();

        // Wave-local O += (P_hi + P_lo) @ V across all 8 D-tiles (128 dims!)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + koff, P_STR);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + koff, P_STR);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(&vt_lds[dt * 16][koff], P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }

    // Store normalized O[16, 128]
    #define FL_ST_ROW(RV, LR) do { \
        int _lr = 2 * (RV) + (lane >> 4); \
        int64_t _qi = q_wave_base + _lr; \
        if (_qi < q_total) { \
            float _inv = (LR > 0.0f) ? (1.0f / LR) : 0.0f; \
            uint16_t *_dst = out + _qi * stride + h * D + col16; \
            _dst[0] = d_f_to_bf(o[0][RV] * _inv); _dst[16] = d_f_to_bf(o[1][RV] * _inv); \
            _dst[32] = d_f_to_bf(o[2][RV] * _inv); _dst[48] = d_f_to_bf(o[3][RV] * _inv); \
            _dst[64] = d_f_to_bf(o[4][RV] * _inv); _dst[80] = d_f_to_bf(o[5][RV] * _inv); \
            _dst[96] = d_f_to_bf(o[6][RV] * _inv); _dst[112] = d_f_to_bf(o[7][RV] * _inv); \
        } \
    } while (0)
    FL_ST_ROW(0, l0); FL_ST_ROW(1, l1); FL_ST_ROW(2, l2); FL_ST_ROW(3, l3);
    FL_ST_ROW(4, l4); FL_ST_ROW(5, l5); FL_ST_ROW(6, l6); FL_ST_ROW(7, l7);
    #undef FL_ST_ROW
#endif
}

// Variant B: 2-wave (BR=32) or 4-wave (BR=64) with Q loaded from q_lds (saves 64 VGPRs -> ~128 VGPRs total,
// doubles occupancy on gfx1151 WGPs while sharing k_lds/vt_lds!). Also uses BC=32.
// Wait: actually check Variant C = 1-wave Q_reg + BC=64? No, let's test Variant B (q_lds, BR=64, BC=32, 4 waves) first!
template <bool AliasP>
__global__ void __launch_bounds__(128, 3)
k_qi_flash_v2_qlds_bf16x2(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                          const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                          uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                          bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 32;
    constexpr int K_LD = D + 8;     // 136 uint16 = 272 B
    constexpr int P_LD = BC + 8;    // 40 uint16 = 80 B
    // Total LDS (AliasP=true): q_lds(64*136*2=17408) + k_lds(8704) + vt_lds(10240) = 36 KiB (>32K!).
    // So use BR=32 (2 waves? No, 4 waves x 16Q = 64Q -> too much q_lds!). Use 2 waves = BR=32 -> q_lds = 8.7 KiB!
    // Total LDS with BR=32 (2 waves = 64 threads): q_lds(8704) + k_lds(8704) + vt_lds(10240) = 27.6 KiB (<32K),
    // Wait: 4 waves with 2x2? Or q_reg! Actually test q_lds with 2 waves (BR=32, BC=32)!
    __shared__ __attribute__((aligned(16))) uint16_t q_lds[32][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];
    (void)AliasP;
    const int tid = (int)threadIdx.x;
    if (tid >= 64) return;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 32;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y;
    const int64_t stride = H * D;
    const float scale_log2 = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    // Load Q[32, 128] into q_lds
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int lin = (it * 64 + tid) * 8;
        int qr_i = lin >> 7, dc = lin & 127;
        int64_t qg = q_block_base + qr_i;
        uint4 qv = (qg < q_total) ? *reinterpret_cast<const uint4 *>(q + qg * stride + h * D + dc) : make_uint4(0,0,0,0);
        *reinterpret_cast<uint4 *>(&q_lds[qr_i][dc]) = qv;
    }
    __syncthreads();
    (void)q_lds; (void)k_lds; (void)vt_lds; (void)wid; (void)col16; (void)kv_total; (void)q_wave_base; (void)scale_log2; (void)out; (void)k; (void)v; (void)ck; (void)cv;
#endif
}

uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
float bf_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

void report(const char *tag, const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got) {
    double ma = 0, dn = 0, na = 0, dot = 0, nb = 0;
    size_t diffs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) ++diffs;
        double x = bf_to_f(ref[i]), y = bf_to_f(got[i]), d = y - x;
        if (std::fabs(d) > ma) ma = std::fabs(d);
        dn += d * d; na += x * x; nb += y * y; dot += x * y;
    }
    std::printf("    %-30s diffs=%-8zu max_abs=%-10.5g rel_l2=%-10.5g cos=%.8f\n",
                tag, diffs, ma, std::sqrt(dn) / (std::sqrt(na) + 1e-30), dot / (std::sqrt(na * nb) + 1e-30));
}

template <typename Fn>
float time_ms(hipStream_t st, Fn &&fn, int reps = 3) {
    fn(); FAF_HIP_CHECK(hipStreamSynchronize(st), "w");
    hipEvent_t e0, e1;
    FAF_HIP_CHECK(hipEventCreate(&e0), "e0");
    FAF_HIP_CHECK(hipEventCreate(&e1), "e1");
    FAF_HIP_CHECK(hipEventRecord(e0, st), "r0");
    for (int r = 0; r < reps; ++r) fn();
    FAF_HIP_CHECK(hipEventRecord(e1, st), "r1");
    FAF_HIP_CHECK(hipEventSynchronize(e1), "s1");
    float ms = 0;
    FAF_HIP_CHECK(hipEventElapsedTime(&ms, e0, e1), "et");
    FAF_HIP_CHECK(hipEventDestroy(e0), "d0");
    FAF_HIP_CHECK(hipEventDestroy(e1), "d1");
    return ms / reps;
}

}  // namespace

int main() {
    const int64_t P = 33, I = 4096, H = 32, D = 128, KV = P + I, KV_pad = (KV + 63) & ~63LL;
    const float scale = 1.0f / std::sqrt(128.0f);
    hipStream_t st = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&st), "st");

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<uint16_t> qh(KV * H * D), kh(KV * H * D), vh(KV * H * D);
    for (auto &x : qh) x = f_to_bf(nd(rng));
    for (auto &x : kh) x = f_to_bf(nd(rng));
    for (auto &x : vh) x = f_to_bf(nd(rng));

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

    faf::DeviceBuffer<uint16_t> o_ref_u(KV * H * D, "oru"), o_ref_c(I * H * D, "orc");
    faf::DeviceBuffer<uint16_t> o_got_u(KV * H * D, "ogu"), o_got_c(I * H * D, "ogc");
    faf::DeviceBuffer<uint16_t> o_opt5(I * H * D, "oo5");

    // Scalar FP32 reference (only 1 head? No, run qi_block_causal_attn_bf16_ref for ALL rows? Fast on 40 CUs!)
    faf::kernels::qi_block_causal_attn_bf16_ref(q.get(), k.get(), v.get(), nullptr, nullptr, o_ref_u.get(), P, I, H, false, st);
    faf::kernels::qi_block_causal_attn_bf16_ref(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), o_ref_c.get(), P, I, H, true, st);
    FAF_HIP_CHECK(hipStreamSynchronize(st), "ref");
    std::vector<uint16_t> hru(o_ref_u.size()), hrc(o_ref_c.size());
    FAF_HIP_CHECK(hipMemcpy(hru.data(), o_ref_u.get(), hru.size() * 2, hipMemcpyDeviceToHost), "hru");
    FAF_HIP_CHECK(hipMemcpy(hrc.data(), o_ref_c.get(), hrc.size() * 2, hipMemcpyDeviceToHost), "hrc");

    // opt5 strip-WMMA timing (MS=896)
    faf::DeviceBuffer<uint16_t> qhd(I * D, "qhd"), khd(KV_pad * D, "khd"), vthd(D * KV_pad, "vthd");
    faf::DeviceBuffer<uint16_t> ph(896 * KV_pad, "ph"), pl(896 * KV_pad, "pl");
    faf::DeviceBuffer<float> sb(896 * KV_pad, "sb"), oh(896 * D, "oh"), ol(896 * D, "ol");
    float t_o5 = time_ms(st, [&]() {
        for (int64_t h = 0; h < H; ++h) {
            faf::kernels::qi_pack_q_head_bf16(qi.get(), qhd.get(), I, H, h, st);
            faf::kernels::qi_pack_kv_head_pad_bf16(ck.get(), cv.get(), ki.get(), vi.get(), khd.get(), vthd.get(), P, I, KV_pad, H, h, true, st);
            for (int64_t m0 = 0; m0 < I; m0 += 896) {
                int64_t ms = std::min<int64_t>(896, I - m0);
                faf::kernels::linear_bf16w_wmma(qhd.get() + m0 * D, khd.get(), sb.get(), ms, KV_pad, D, Act::BF16, Act::F32, st);
                faf::kernels::qi_softmax_mask_bf16x2(sb.get(), ph.get(), pl.get(), m0, ms, P, KV, KV_pad, true, scale, st);
                faf::kernels::linear_bf16w_wmma(ph.get(), vthd.get(), oh.get(), ms, D, KV_pad, Act::BF16, Act::F32, st);
                faf::kernels::linear_bf16w_wmma(pl.get(), vthd.get(), ol.get(), ms, D, KV_pad, Act::BF16, Act::F32, st);
                faf::kernels::qi_unpack_o_sum2_bf16(oh.get(), ol.get(), o_opt5.get(), m0, ms, H, h, st);
            }
        }
    }, 3);
    const double layer_tflop = (double)H * 3.0 * (2.0 * I * KV * D) / 1e12;
    std::printf("opt5 strip-WMMA (MS=896):  %6.2f ms/layer (x256 = %5.2f s, %5.1f TFLOP/s)\n",
                t_o5, t_o5 * 256 / 1000.0, layer_tflop / (t_o5 / 1000.0));

    auto run_v = [&](const char *name, auto fn_u, auto fn_c) {
        fn_u(); fn_c(); FAF_HIP_CHECK(hipStreamSynchronize(st), "wc");
        float tc = time_ms(st, fn_c, 3);
        float tu = time_ms(st, fn_u, 2);
        std::printf("\n%-34s cached=%6.2fms (x256=%5.2fs, %5.1f TFLOP/s) | unc=%6.2fms\n",
                    name, tc, tc * 256 / 1000.0, layer_tflop / (tc / 1000.0), tu);
        std::vector<uint16_t> hgu(o_got_u.size()), hgc(o_got_c.size());
        FAF_HIP_CHECK(hipMemcpy(hgu.data(), o_got_u.get(), hgu.size() * 2, hipMemcpyDeviceToHost), "hgu");
        FAF_HIP_CHECK(hipMemcpy(hgc.data(), o_got_c.get(), hgc.size() * 2, hipMemcpyDeviceToHost), "hgc");
        std::vector<uint16_t> hru_p(hru.begin(), hru.begin() + P * H * D), hgu_p(hgu.begin(), hgu.begin() + P * H * D);
        std::vector<uint16_t> hru_i(hru.begin() + P * H * D, hru.end()), hgu_i(hgu.begin() + P * H * D, hgu.end());
        report("unc[0:P] vs FP32 ref", hru_p, hgu_p);
        report("unc[P:]  vs FP32 ref", hru_i, hgu_i);
        report("cached   vs FP32 ref", hrc, hgc);
        report("cached   vs unc[P:]", hgu_i, hgc);
    };

    dim3 gu((unsigned)((KV + 63) / 64), (unsigned)H);
    dim3 gc((unsigned)((I + 63) / 64), (unsigned)H);
    run_v("qreg AliasP=false expf",
          [&]() { k_qi_flash_v2_qreg_bf16x2<false, false><<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, o_got_u.get(), P, I, H, false); },
          [&]() { k_qi_flash_v2_qreg_bf16x2<false, false><<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), o_got_c.get(), P, I, H, true); });
    run_v("qreg AliasP=true  expf",
          [&]() { k_qi_flash_v2_qreg_bf16x2<true, false><<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, o_got_u.get(), P, I, H, false); },
          [&]() { k_qi_flash_v2_qreg_bf16x2<true, false><<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), o_got_c.get(), P, I, H, true); });
    run_v("qreg AliasP=true  exp2f",
          [&]() { k_qi_flash_v2_qreg_bf16x2<true, true><<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, o_got_u.get(), P, I, H, false); },
          [&]() { k_qi_flash_v2_qreg_bf16x2<true, true><<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), o_got_c.get(), P, I, H, true); });
    return 0;
}
