// Push FlashAttn-2 bf16x2 below 5.8 s (so Attn + VAE v4 1.17s < 7.0 s combined, and full gen < 20 s!)
// Tests 0-spill tweaks on top of k_fa_qreg_bc32 (6.18 s, VGPR=232, vspill=0):
//   1. br64_bc32_ref:    current winner (6.18 s)
//   2. br64_bc32_pref:   prefetch next K/V uint4 across P@V (hides DRAM/MALL latency!)
//   3. br64_bc32_padp:   pad p_hi/p_lo row stride 32 -> 36 (eliminates LDS bank conflicts!)
//   4. br128_bc32_8w:    8 waves (256 thr, BR=128) -> 2x K/V reuse across Q rows, 2x fewer K/V loads/wave!
//   5. br64_bc32_fast_s: use unmasked fast-path with wave_unm + padp + fast reciprocal (__frcp)
// Also checks VAE v4_pk exactness against scalar FP32 vae_conv2d_bf16w_f32 on s0_64, s4_1024, and head!

#include "common/hip_check.hpp"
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

using faf::kernels::lds_barrier;
using faf::kernels::wmma_bf16;
using faf::kernels::wmma_bf16x16;
using faf::kernels::wmma_c_row;
using faf::kernels::wmma_f32x8;
using faf::kernels::wmma_load_rows_a16;
using faf::kernels::wmma_u32x8;

__device__ __forceinline__ float d_bf_to_f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t d_f_to_bf(float f) {
    uint32_t u = __float_as_uint(f);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ wmma_bf16x16 load_b128_bf16x16(const uint16_t *p) {
    const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
    uint4 lo = u4[0], hi = u4[1];
    wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_bf16x16, u);
}

// Generic BR=64 (4w) or BR=128 (8w), BC=32, optional P pad (36 vs 32), optional Prefetch (for BR=128 only 2 iters/thr -> cheap!)
template <int WAVES, int P_STR, bool UsePrefetch, bool UseNontemp>
__global__ void __launch_bounds__(WAVES * 32)
k_fa_qreg_bc32_opt(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                   const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                   uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                   bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 32, BR = WAVES * 16;
    constexpr int K_LD = D + 8;     // 136 uint16 = 272 B
    constexpr int P_LD = BC + 8;    // 40 uint16 = 80 B
    constexpr int kKVBytes = BC * K_LD * 2;                    // 8704 B
    constexpr int kPBytes  = WAVES * 2 * 16 * P_STR * 2;       // 4w: 8192/9216, 8w: 16384/18432
    constexpr int kAliasU16 = (kKVBytes > kPBytes ? kKVBytes : kPBytes) / 2;
    __shared__ __attribute__((aligned(16))) uint16_t kp_lds[kAliasU16];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * BR;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y, stride = H * D;
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;

    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + BR - 1;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }

    wmma_bf16x16 qr[8];
    const int64_t q_row_me = q_wave_base + col16;
    if (q_row_me < q_total) {
        const uint16_t *qp = q + q_row_me * stride + h * D;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = load_b128_bf16x16(qp + kd * 16);
    } else {
        wmma_u32x8 z = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = __builtin_bit_cast(wmma_bf16x16, z);
    }

    const bool wave_unm = (q_wave_base + 15 < q_total) && (prefix_cached || q_wave_base >= prefix_len);
    float m0=-INFINITY,m1=-INFINITY,m2=-INFINITY,m3=-INFINITY,m4=-INFINITY,m5=-INFINITY,m6=-INFINITY,m7=-INFINITY;
    float l0=0,l1=0,l2=0,l3=0,l4=0,l5=0,l6=0,l7=0;
    wmma_f32x8 o[8] = {};

    uint16_t *p_hi_w = kp_lds + wid * (16 * P_STR);
    uint16_t *p_lo_w = p_hi_w + WAVES * (16 * P_STR);

    constexpr int kThr = WAVES * 32;
    constexpr int kIters = (BC * D) / (kThr * 8);  // 4w: 4 iters, 8w: 2 iters

    typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
    auto nt_load_u4 = [](const void *ptr) -> uint4 {
        if constexpr (UseNontemp) {
            u32x4 r = __builtin_nontemporal_load(reinterpret_cast<const u32x4 *>(ptr));
            return make_uint4(r[0], r[1], r[2], r[3]);
        } else {
            return *reinterpret_cast<const uint4 *>(ptr);
        }
    };
    auto load_kv_pair = [&](int64_t j0, int it, uint4 &kv, uint4 &vv) {
        int lin = (it * kThr + tid) * 8;
        int jr = lin >> 7, dc = lin & 127;
        int64_t jg = j0 + jr;
        kv = make_uint4(0,0,0,0); vv = make_uint4(0,0,0,0);
        if (jg < kv_total) {
            if (prefix_cached && jg < prefix_len) {
                int64_t off = jg * stride + h * D + dc;
                kv = nt_load_u4(ck + off);
                vv = nt_load_u4(cv + off);
            } else {
                int64_t off = (prefix_cached ? (jg - prefix_len) : jg) * stride + h * D + dc;
                kv = nt_load_u4(k + off);
                vv = nt_load_u4(v + off);
            }
        }
    };
    auto store_kv_lds = [&](int it, const uint4 &kv, const uint4 &vv) {
        int lin = (it * kThr + tid) * 8;
        int jr = lin >> 7, dc = lin & 127;
        *reinterpret_cast<uint4 *>(kp_lds + jr * K_LD + dc) = kv;
        const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
        #pragma unroll
        for (int e = 0; e < 8; ++e) vt_lds[dc + e][jr] = vb[e];
    };

    uint4 pkv[kIters], pvv[kIters];
    if constexpr (UsePrefetch) {
        if (j_limit_block > 0) {
            #pragma unroll
            for (int it = 0; it < kIters; ++it) load_kv_pair(0, it, pkv[it], pvv[it]);
        }
    }

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        if constexpr (UsePrefetch) {
            #pragma unroll
            for (int it = 0; it < kIters; ++it) store_kv_lds(it, pkv[it], pvv[it]);
        } else {
            #pragma unroll 1
            for (int it = 0; it < kIters; ++it) {
                uint4 kv, vv;
                load_kv_pair(j0, it, kv, vv);
                store_kv_lds(it, kv, vv);
            }
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 0  * K_LD + kd * 16, K_LD), s0);
            s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 16 * K_LD + kd * 16, K_LD), s1);
        }
        if constexpr (UsePrefetch) {
            if (j0 + BC < j_limit_block) {
                #pragma unroll
                for (int it = 0; it < kIters; ++it) load_kv_pair(j0 + BC, it, pkv[it], pvv[it]);
            }
        }
        lds_barrier();

        const bool unm = wave_unm && (j0 + 31 < kv_total);
        #define Q32_SM(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            float _va, _vb; \
            if (unm) { _va = s0[RV] * sc_use; _vb = s1[RV] * sc_use; } \
            else { \
                int64_t _qi = q_wave_base + _lr; \
                int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
                if (_qi >= q_total) _lim = 0; \
                _va = (j0 + col16 < _lim) ? (s0[RV] * sc_use) : -INFINITY; \
                _vb = (j0 + 16 + col16 < _lim) ? (s1[RV] * sc_use) : -INFINITY; \
            } \
            float _rm = fmaxf(_va, _vb); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(MR - _mn); \
            float _pa = unm ? exp2f(_va - _mn) : ((_va == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(_va - _mn)); \
            float _pb = unm ? exp2f(_vb - _mn) : ((_vb == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(_vb - _mn)); \
            float _rs = _pa + _pb; \
            _rs += __shfl_xor(_rs, 8, 16); _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); _rs += __shfl_xor(_rs, 1, 16); \
            o[0][RV]*=_al; o[1][RV]*=_al; o[2][RV]*=_al; o[3][RV]*=_al; \
            o[4][RV]*=_al; o[5][RV]*=_al; o[6][RV]*=_al; o[7][RV]*=_al; \
            LR = LR * _al + _rs; MR = _mn; \
            uint16_t _ha = d_f_to_bf(_pa), _hb = d_f_to_bf(_pb); \
            p_hi_w[_lr * P_STR + col16] = _ha; p_hi_w[_lr * P_STR + col16 + 16] = _hb; \
            p_lo_w[_lr * P_STR + col16] = d_f_to_bf(_pa - d_bf_to_f(_ha)); \
            p_lo_w[_lr * P_STR + col16 + 16] = d_f_to_bf(_pb - d_bf_to_f(_hb)); \
        } while (0)
        Q32_SM(0,m0,l0); Q32_SM(1,m1,l1); Q32_SM(2,m2,l2); Q32_SM(3,m3,l3);
        Q32_SM(4,m4,l4); Q32_SM(5,m5,l5); Q32_SM(6,m6,l6); Q32_SM(7,m7,l7);
        #undef Q32_SM
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + ks * 16, P_STR);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + ks * 16, P_STR);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(&vt_lds[dt * 16][ks * 16], P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }

    #define ST_R(RV, LR) do { \
        int _lr = 2 * (RV) + (lane >> 4); \
        int64_t _qi = q_wave_base + _lr; \
        if (_qi < q_total) { \
            float _inv = (LR > 0.0f) ? (1.0f / LR) : 0.0f; \
            uint16_t *_dst = out + _qi * stride + h * D + col16; \
            _dst[0] = d_f_to_bf(o[0][RV]*_inv); _dst[16] = d_f_to_bf(o[1][RV]*_inv); \
            _dst[32] = d_f_to_bf(o[2][RV]*_inv); _dst[48] = d_f_to_bf(o[3][RV]*_inv); \
            _dst[64] = d_f_to_bf(o[4][RV]*_inv); _dst[80] = d_f_to_bf(o[5][RV]*_inv); \
            _dst[96] = d_f_to_bf(o[6][RV]*_inv); _dst[112] = d_f_to_bf(o[7][RV]*_inv); \
        } \
    } while (0)
    ST_R(0,l0); ST_R(1,l1); ST_R(2,l2); ST_R(3,l3); ST_R(4,l4); ST_R(5,l5); ST_R(6,l6); ST_R(7,l7);
    #undef ST_R
#endif
}

// VAE v4 kernel for direct scalar FP32 parity check
__global__ void __launch_bounds__(128)
k_vae_conv3x3_direct_v4_pk(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                           const float *__restrict__ bias, float *__restrict__ out,
                           int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 8, TW = 16, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * 3, n0 = n_tile0 * 16;
    const int64_t tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W, ci_tiles = Cin >> 4, co_tiles = (Cout + 15) >> 4;
    wmma_f32x8 acc[2][3] = {};
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        for (int idx = tid; idx < 16 * HH * HW_T; idx += 128) {
            int hx = idx % HW_T, rem = idx / HW_T, hy = rem % HH, ch = rem / HH;
            int64_t ih = ty + hy - 1, iw = tx + hx - 1;
            float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                      ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
            uint16_t hi = d_f_to_bf(v);
            x_hi[hy][hx][ch] = hi;
            x_lo[hy][hx][ch] = d_f_to_bf(v - d_bf_to_f(hi));
        }
        __syncthreads();
        const uint16_t *wb0 = (n_tile0 + 0 < co_tiles) ? (w_pk + (((n_tile0 + 0) * ci_tiles + ct_i) * 9 * 256) + col16 * 16) : nullptr;
        const uint16_t *wb1 = (n_tile0 + 1 < co_tiles) ? (w_pk + (((n_tile0 + 1) * ci_tiles + ct_i) * 9 * 256) + col16 * 16) : nullptr;
        const uint16_t *wb2 = (n_tile0 + 2 < co_tiles) ? (w_pk + (((n_tile0 + 2) * ci_tiles + ct_i) * 9 * 256) + col16 * 16) : nullptr;
        wmma_u32x8 z = {};
        wmma_bf16x16 wz = __builtin_bit_cast(wmma_bf16x16, z);
        #pragma unroll
        for (int fy = 0; fy < 3; ++fy) {
            #pragma unroll
            for (int fx = 0; fx < 3; ++fx) {
                int ot = (fy * 3 + fx) * 256;
                wmma_bf16x16 wf0 = wb0 ? load_b128_bf16x16(wb0 + ot) : wz;
                wmma_bf16x16 wf1 = wb1 ? load_b128_bf16x16(wb1 + ot) : wz;
                wmma_bf16x16 wf2 = wb2 ? load_b128_bf16x16(wb2 + ot) : wz;
                #pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    int oy = wave * 2 + ri;
                    wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[oy + fy][fx][0], K_LD);
                    wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[oy + fy][fx][0], K_LD);
                    acc[ri][0] = wmma_bf16(ah, wf0, acc[ri][0]); acc[ri][0] = wmma_bf16(al, wf0, acc[ri][0]);
                    acc[ri][1] = wmma_bf16(ah, wf1, acc[ri][1]); acc[ri][1] = wmma_bf16(al, wf1, acc[ri][1]);
                    acc[ri][2] = wmma_bf16(ah, wf2, acc[ri][2]); acc[ri][2] = wmma_bf16(al, wf2, acc[ri][2]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
        int64_t oh = ty + wave * 2 + ri;
        if (oh >= H) continue;
        #pragma unroll
        for (int ct = 0; ct < 3; ++ct) {
            int64_t co = n0 + ct * 16 + col16;
            if (co >= Cout) continue;
            float b = bias ? bias[co] : 0.0f;
            #pragma unroll
            for (int v = 0; v < 8; ++v) {
                int64_t ow = tx + wmma_c_row(v);
                if (ow < W) out[co * img_hw + oh * W + ow] = acc[ri][ct][v] + b;
            }
        }
    }
#endif
}

std::vector<uint16_t> pack_w_host(const std::vector<uint16_t> &w, int64_t Cin, int64_t Cout) {
    int64_t ci_t = Cin / 16, co_t = (Cout + 15) / 16;
    std::vector<uint16_t> p((size_t)(co_t * ci_t * 9 * 256), 0);
    for (int64_t co = 0; co < Cout; ++co)
        for (int64_t ci = 0; ci < Cin; ++ci)
            for (int tap = 0; tap < 9; ++tap)
                p[(((co / 16) * ci_t + (ci / 16)) * 9 + tap) * 256 + (co % 16) * 16 + (ci % 16)] =
                    w[(co * Cin + ci) * 9 + tap];
    return p;
}

uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
float bf_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

template <typename Fn>
float time_ms(hipStream_t st, Fn &&fn, int reps = 4) {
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

void report_attn(const char *tag, const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got) {
    double ma = 0, dn = 0, na = 0, dot = 0, nb = 0;
    size_t diffs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) ++diffs;
        double x = bf_to_f(ref[i]), y = bf_to_f(got[i]), d = y - x;
        if (std::fabs(d) > ma) ma = std::fabs(d);
        dn += d * d; na += x * x; nb += y * y; dot += x * y;
    }
    std::printf("    %-22s diffs=%-7zu max_abs=%-10.5g rel_l2=%-10.5g cos=%.8f\n",
                tag, diffs, ma, std::sqrt(dn) / (std::sqrt(na) + 1e-30), dot / (std::sqrt(na * nb) + 1e-30));
}

}  // namespace

int main() {
    hipStream_t st = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&st), "st");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const int64_t P = 33, I = 4096, H = 32, D = 128, KV = P + I;
    const double layer_tf = (double)H * 3.0 * (2.0 * I * KV * D) / 1e12;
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
    faf::DeviceBuffer<uint16_t> orc(I * H * D, "orc"), ogu(KV * H * D, "ogu"), ogc(I * H * D, "ogc");
    faf::kernels::qi_block_causal_attn_bf16_ref(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), orc.get(), P, I, H, true, st);
    std::vector<uint16_t> hrc(orc.size());
    FAF_HIP_CHECK(hipMemcpy(hrc.data(), orc.get(), hrc.size() * 2, hipMemcpyDeviceToHost), "hrc");

    auto run_fa = [&](const char *name, int waves, auto fnu, auto fnc) {
        (void)waves;
        fnu(); fnc(); FAF_HIP_CHECK(hipStreamSynchronize(st), "w");
        float tc = time_ms(st, fnc, 4), tu = time_ms(st, fnu, 2);
        std::printf("\n  %-26s cached=%5.2fms (x256=%4.2fs, %4.1f TF/s) | unc=%5.2fms\n",
                    name, tc, tc * 256 / 1000.0, layer_tf / (tc / 1000.0), tu);
        std::vector<uint16_t> hgu(ogu.size()), hgc(ogc.size());
        FAF_HIP_CHECK(hipMemcpy(hgu.data(), ogu.get(), hgu.size() * 2, hipMemcpyDeviceToHost), "hgu");
        FAF_HIP_CHECK(hipMemcpy(hgc.data(), ogc.get(), hgc.size() * 2, hipMemcpyDeviceToHost), "hgc");
        std::vector<uint16_t> hgu_i(hgu.begin() + P * H * D, hgu.end());
        report_attn("cached vs FP32 ref", hrc, hgc);
        report_attn("cached vs unc[P:]", hgu_i, hgc);
    };

    dim3 g4u((unsigned)((KV + 63) / 64), (unsigned)H), g4c((unsigned)((I + 63) / 64), (unsigned)H);
    dim3 g8u((unsigned)((KV + 127) / 128), (unsigned)H), g8c((unsigned)((I + 127) / 128), (unsigned)H);
    run_fa("4w P=32 pref=0 nt=0", 4,
           [&]() { k_fa_qreg_bc32_opt<4, 32, false, false><<<g4u, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<4, 32, false, false><<<g4c, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    run_fa("4w P=36 pref=0 nt=0", 4,
           [&]() { k_fa_qreg_bc32_opt<4, 36, false, false><<<g4u, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<4, 36, false, false><<<g4c, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    run_fa("4w P=32 pref=0 nt=1", 4,
           [&]() { k_fa_qreg_bc32_opt<4, 32, false, true><<<g4u, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<4, 32, false, true><<<g4c, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    run_fa("8w P=32 pref=0 nt=0", 8,
           [&]() { k_fa_qreg_bc32_opt<8, 32, false, false><<<g8u, 256, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<8, 32, false, false><<<g8c, 256, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    run_fa("8w P=36 pref=0 nt=0", 8,
           [&]() { k_fa_qreg_bc32_opt<8, 36, false, false><<<g8u, 256, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<8, 36, false, false><<<g8c, 256, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    run_fa("8w P=32 pref=1 nt=0", 8,
           [&]() { k_fa_qreg_bc32_opt<8, 32, true, false><<<g8u, 256, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
           [&]() { k_fa_qreg_bc32_opt<8, 32, true, false><<<g8c, 256, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });

    // Verify VAE v4_pk numerical parity directly vs scalar FP32 reference vae_conv2d_bf16w_f32!
    std::printf("\n=== VAE v4_pk EXACTNESS VS SCALAR FP32 REFERENCE ===\n");
    struct VCase { const char *n; int64_t Ci, Co, H, W; };
    for (auto vc : (VCase[]){{"d_conv1", 64, 1152, 64, 64}, {"s4_crop", 144, 144, 64, 64}, {"head_crop", 144, 4, 64, 64}}) {
        std::vector<float> xh(vc.Ci * vc.H * vc.W), bh(vc.Co);
        std::vector<uint16_t> wh(vc.Co * vc.Ci * 9);
        for (auto &x : xh) x = nd(rng) * 0.5f;
        for (auto &x : bh) x = nd(rng) * 0.1f;
        for (auto &x : wh) x = f_to_bf(nd(rng) * 0.05f);
        auto wp = pack_w_host(wh, vc.Ci, vc.Co);
        faf::DeviceBuffer<float> xd(xh.size(), "x"), bd(bh.size(), "b"), yr(vc.Co * vc.H * vc.W, "yr"), yg(vc.Co * vc.H * vc.W, "yg");
        faf::DeviceBuffer<uint16_t> wd(wh.size(), "w"), wpd(wp.size(), "wp");
        FAF_HIP_CHECK(hipMemcpy(xd.get(), xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "x");
        FAF_HIP_CHECK(hipMemcpy(bd.get(), bh.data(), bh.size() * 4, hipMemcpyHostToDevice), "b");
        FAF_HIP_CHECK(hipMemcpy(wd.get(), wh.data(), wh.size() * 2, hipMemcpyHostToDevice), "w");
        FAF_HIP_CHECK(hipMemcpy(wpd.get(), wp.data(), wp.size() * 2, hipMemcpyHostToDevice), "wp");
        faf::kernels::vae_conv2d_bf16w_f32(xd.get(), wd.get(), bd.get(), yr.get(), vc.Ci, vc.Co, vc.H, vc.W, 3, 3, 1, st);
        dim3 g((unsigned)((vc.Co + 47) / 48), (unsigned)((vc.W + 15) / 16), (unsigned)((vc.H + 7) / 8));
        k_vae_conv3x3_direct_v4_pk<<<g, 128, 0, st>>>(xd.get(), wpd.get(), bd.get(), yg.get(), vc.Ci, vc.Co, vc.H, vc.W);
        std::vector<float> hr(yr.size()), hg(yg.size());
        FAF_HIP_CHECK(hipMemcpy(hr.data(), yr.get(), hr.size() * 4, hipMemcpyDeviceToHost), "hr");
        FAF_HIP_CHECK(hipMemcpy(hg.data(), yg.get(), hg.size() * 4, hipMemcpyDeviceToHost), "hg");
        double ma = 0, dn = 0, na = 0;
        for (size_t i = 0; i < hr.size(); ++i) {
            double d = (double)hg[i] - (double)hr[i];
            if (std::fabs(d) > ma) ma = std::fabs(d);
            dn += d * d; na += (double)hr[i] * (double)hr[i];
        }
        std::printf("  %-10s max_abs=%-10.5g rel_l2=%-10.5g\n", vc.n, ma, std::sqrt(dn) / (std::sqrt(na) + 1e-30));
    }
    return 0;
}
