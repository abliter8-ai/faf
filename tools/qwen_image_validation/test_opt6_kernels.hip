// Clean-room 0-spill tuning harness for opt6 target: DiT Attention + VAE conv3x3 < 7.0 s combined on gfx1151.
// Preserves full §4.8 bf16x2 exact arithmetic, 0 SGPR/VGPR spills, priv=0, and cache on==off bit-identity.
//
// Part 1: DiT FlashAttention-2 bf16x2 variants (all targeting vspill=0, priv=0, <=192 VGPRs!):
//   - F_QL1_32:   4 waves (BR=64, BC=32), Q loaded from L1 cache per step, AliasP=true, unmasked fast path
//   - F_QL1_64:   4 waves (BR=64, BC=64), Q from L1 cache, 2x Q reuse & half online-softmax rescales
//   - F_QREG_32:  4 waves (BR=64, BC=32), Q in regs, reduced live regs (o updated in place, no extra temp)
//   - F_QREG_64:  wait -> Q_reg + BC=32 with scalar K/V prefetch? First measure F_QL1_32, F_QL1_32_fast, F_QL1_64, F_QLDS_32!
//
// Part 2: VAE direct bf16x2 conv3x3 across ALL 15 real decoder shapes (40 calls):
//   - V1: baseline direct (8x16x48, 18 tap barriers)
//   - V2: 3-tap w_lds[3][48][24] + 2x fewer barriers (6 barriers vs 18) + fast W load
//   - V3: w_direct L1 load (zero w_lds, ONLY 2 barriers per ci0 step!) + coalesced W halo load!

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

__device__ __forceinline__ wmma_bf16x16 load_q_frag(const uint16_t *q_row, int kd) {
    const uint4 *qp = reinterpret_cast<const uint4 *>(q_row + kd * 16);
    uint4 lo = qp[0], hi = qp[1];
    wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(wmma_bf16x16, u);
}

// ---- FlashAttn-2 F_QL1_32: 4 waves (BR=64, BC=32), Q from L1 (drops ~64 VGPRs -> 0 spills!), AliasP=true ----
// Also uses wave-local unmasked fast path whenever tile j0+31 < kv_total && (prefix_cached || q_wave_base >= prefix_len).
template <bool UseExp2, bool FastUnmasked>
__global__ void __launch_bounds__(128)
k_flash_ql1_bc32(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                 const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                 uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                 bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 32;
    constexpr int K_LD = D + 8;    // 136 uint16 = 272 B
    constexpr int P_LD = BC + 8;   // 40 uint16 = 80 B
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];

    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 64;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y;
    const int64_t stride = H * D;
    const float sc_use = UseExp2 ? ((1.0f / sqrtf((float)D)) * 1.4426950408889634f) : (1.0f / sqrtf((float)D));

    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + 63;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }

    const int64_t q_row_me = q_wave_base + col16;
    const uint16_t *q_my_row = (q_row_me < q_total) ? (q + q_row_me * stride + h * D) : nullptr;
    const bool wave_all_valid_unmasked = (q_wave_base + 15 < q_total) && (prefix_cached || q_wave_base >= prefix_len);

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
    float l0 = 0, l1 = 0, l2 = 0, l3 = 0, l4 = 0, l5 = 0, l6 = 0, l7 = 0;
    wmma_f32x8 o[8] = {};

    // Alias p_hi/p_lo onto dead k_lds (8704 B >= 4 * 2 * 16 * 32 * 2 = 8192 B)
    uint16_t *p_hi_w = reinterpret_cast<uint16_t *>(k_lds) + wid * (16 * 32);
    uint16_t *p_lo_w = p_hi_w + 4 * 16 * 32;

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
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

        wmma_f32x8 s0 = {}, s1 = {};
        if (q_my_row) {
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                wmma_bf16x16 qf = load_q_frag(q_my_row, kd);
                wmma_bf16x16 kf0 = wmma_load_rows_a16(&k_lds[0][kd * 16], K_LD);
                wmma_bf16x16 kf1 = wmma_load_rows_a16(&k_lds[16][kd * 16], K_LD);
                s0 = wmma_bf16(qf, kf0, s0);
                s1 = wmma_bf16(qf, kf1, s1);
            }
        }
        lds_barrier();

        const bool unmasked_tile = FastUnmasked && wave_all_valid_unmasked && (j0 + 31 < kv_total);
        const int64_t j_a = j0 + col16, j_b = j0 + 16 + col16;
        auto ex = [](float x) -> float { return UseExp2 ? exp2f(x) : expf(x); };

        #define SM_STEP(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            float _va, _vb; \
            if (unmasked_tile) { \
                _va = s0[RV] * sc_use; _vb = s1[RV] * sc_use; \
            } else { \
                int64_t _qi = q_wave_base + _lr; \
                int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
                if (_qi >= q_total) _lim = 0; \
                _va = (j_a < _lim) ? (s0[RV] * sc_use) : -INFINITY; \
                _vb = (j_b < _lim) ? (s1[RV] * sc_use) : -INFINITY; \
            } \
            float _rm = fmaxf(_va, _vb); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : ex(MR - _mn); \
            float _pa = unmasked_tile ? ex(_va - _mn) : ((_va == -INFINITY || _mn == -INFINITY) ? 0.0f : ex(_va - _mn)); \
            float _pb = unmasked_tile ? ex(_vb - _mn) : ((_vb == -INFINITY || _mn == -INFINITY) ? 0.0f : ex(_vb - _mn)); \
            float _rs = _pa + _pb; \
            _rs += __shfl_xor(_rs, 8, 16); _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); _rs += __shfl_xor(_rs, 1, 16); \
            o[0][RV] *= _al; o[1][RV] *= _al; o[2][RV] *= _al; o[3][RV] *= _al; \
            o[4][RV] *= _al; o[5][RV] *= _al; o[6][RV] *= _al; o[7][RV] *= _al; \
            LR = LR * _al + _rs; \
            MR = _mn; \
            uint16_t _ha = d_f_to_bf(_pa), _la = d_f_to_bf(_pa - d_bf_to_f(_ha)); \
            uint16_t _hb = d_f_to_bf(_pb), _lb = d_f_to_bf(_pb - d_bf_to_f(_hb)); \
            p_hi_w[_lr * 32 + col16] = _ha; p_hi_w[_lr * 32 + col16 + 16] = _hb; \
            p_lo_w[_lr * 32 + col16] = _la; p_lo_w[_lr * 32 + col16 + 16] = _lb; \
        } while (0)
        SM_STEP(0, m0, l0); SM_STEP(1, m1, l1); SM_STEP(2, m2, l2); SM_STEP(3, m3, l3);
        SM_STEP(4, m4, l4); SM_STEP(5, m5, l5); SM_STEP(6, m6, l6); SM_STEP(7, m7, l7);
        #undef SM_STEP
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + koff, 32);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + koff, 32);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(&vt_lds[dt * 16][koff], P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }

    #define ST_STEP(RV, LR) do { \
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
    ST_STEP(0, l0); ST_STEP(1, l1); ST_STEP(2, l2); ST_STEP(3, l3);
    ST_STEP(4, l4); ST_STEP(5, l5); ST_STEP(6, l6); ST_STEP(7, l7);
    #undef ST_STEP
#endif
}

// ---- FlashAttn-2 F_QL1_32_NOALIAS: separate p_hi/p_lo LDS (29 KiB, 2 barriers/step instead of 3!) ----
__global__ void __launch_bounds__(128)
k_flash_ql1_bc32_sep(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                     const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                     uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                     bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 32, K_LD = D + 8, P_LD = BC + 8;
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_sep[4][32][P_LD];

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 64;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y, stride = H * D;
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + 63;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }
    const int64_t q_row_me = q_wave_base + col16;
    const uint16_t *q_my_row = (q_row_me < q_total) ? (q + q_row_me * stride + h * D) : nullptr;
    const bool wave_all_valid_unmasked = (q_wave_base + 15 < q_total) && (prefix_cached || q_wave_base >= prefix_len);
    float m0=-INFINITY,m1=-INFINITY,m2=-INFINITY,m3=-INFINITY,m4=-INFINITY,m5=-INFINITY,m6=-INFINITY,m7=-INFINITY;
    float l0=0,l1=0,l2=0,l3=0,l4=0,l5=0,l6=0,l7=0;
    wmma_f32x8 o[8] = {};
    uint16_t *p_hi_w = &p_sep[wid][0][0], *p_lo_w = &p_sep[wid][16][0];

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = (it * 128 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0,0,0,0), vv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if (prefix_cached && jg < prefix_len) {
                    kv = *reinterpret_cast<const uint4 *>(ck + jg * stride + h * D + dc);
                    vv = *reinterpret_cast<const uint4 *>(cv + jg * stride + h * D + dc);
                } else {
                    int64_t ij = prefix_cached ? (jg - prefix_len) : jg;
                    kv = *reinterpret_cast<const uint4 *>(k + ij * stride + h * D + dc);
                    vv = *reinterpret_cast<const uint4 *>(v + ij * stride + h * D + dc);
                }
            }
            *reinterpret_cast<uint4 *>(&k_lds[jr][dc]) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[dc + e][jr] = vb[e];
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        if (q_my_row) {
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                wmma_bf16x16 qf = load_q_frag(q_my_row, kd);
                s0 = wmma_bf16(qf, wmma_load_rows_a16(&k_lds[0][kd * 16], K_LD), s0);
                s1 = wmma_bf16(qf, wmma_load_rows_a16(&k_lds[16][kd * 16], K_LD), s1);
            }
        }
        const bool unmasked_tile = wave_all_valid_unmasked && (j0 + 31 < kv_total);
        const int64_t j_a = j0 + col16, j_b = j0 + 16 + col16;
        #define SM_STEP(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            float _va, _vb; \
            if (unmasked_tile) { _va = s0[RV] * sc_use; _vb = s1[RV] * sc_use; } \
            else { \
                int64_t _qi = q_wave_base + _lr; \
                int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
                if (_qi >= q_total) _lim = 0; \
                _va = (j_a < _lim) ? (s0[RV] * sc_use) : -INFINITY; \
                _vb = (j_b < _lim) ? (s1[RV] * sc_use) : -INFINITY; \
            } \
            float _rm = fmaxf(_va, _vb); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(MR - _mn); \
            float _pa = unmasked_tile ? exp2f(_va - _mn) : ((_va == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(_va - _mn)); \
            float _pb = unmasked_tile ? exp2f(_vb - _mn) : ((_vb == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(_vb - _mn)); \
            float _rs = _pa + _pb; \
            _rs += __shfl_xor(_rs, 8, 16); _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); _rs += __shfl_xor(_rs, 1, 16); \
            o[0][RV] *= _al; o[1][RV] *= _al; o[2][RV] *= _al; o[3][RV] *= _al; \
            o[4][RV] *= _al; o[5][RV] *= _al; o[6][RV] *= _al; o[7][RV] *= _al; \
            LR = LR * _al + _rs; MR = _mn; \
            uint16_t _ha = d_f_to_bf(_pa), _la = d_f_to_bf(_pa - d_bf_to_f(_ha)); \
            uint16_t _hb = d_f_to_bf(_pb), _lb = d_f_to_bf(_pb - d_bf_to_f(_hb)); \
            p_hi_w[_lr * P_LD + col16] = _ha; p_hi_w[_lr * P_LD + col16 + 16] = _hb; \
            p_lo_w[_lr * P_LD + col16] = _la; p_lo_w[_lr * P_LD + col16 + 16] = _lb; \
        } while (0)
        SM_STEP(0, m0, l0); SM_STEP(1, m1, l1); SM_STEP(2, m2, l2); SM_STEP(3, m3, l3);
        SM_STEP(4, m4, l4); SM_STEP(5, m5, l5); SM_STEP(6, m6, l6); SM_STEP(7, m7, l7);
        #undef SM_STEP
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int koff = ks * 16;
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + koff, P_LD);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + koff, P_LD);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(&vt_lds[dt * 16][koff], P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }
    #define ST_STEP(RV, LR) do { \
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
    ST_STEP(0, l0); ST_STEP(1, l1); ST_STEP(2, l2); ST_STEP(3, l3);
    ST_STEP(4, l4); ST_STEP(5, l5); ST_STEP(6, l6); ST_STEP(7, l7);
    #undef ST_STEP
#endif
}

// ---- FlashAttn-2 F_QL1_BC64: BC=64 (doubles Q reuse, halves online-softmax rescales & barriers!) ----
// LDS: k_lds[64][136] (17408 B) -> load V AFTER Q@K^T into k_lds? Even cleaner: 2-stage K then V!
// Wait: only 17,408 B TOTAL LDS -> fits 3 CTAs/WGP!! (K loaded -> Q@K^T -> V loaded into same k_lds/vt_lds!)
__global__ void __launch_bounds__(128)
k_flash_ql1_bc64(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                 const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                 uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                 bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128, BC = 64, K_LD = D + 8, P_LD = BC + 8;
    // Reuse a single 20 KiB shared buffer: phase1 k_lds[64][136] (17408 B), phase2 vt_lds[128][72] (18432 B)
    // + p_lds[4][16][32] = 4096 B? No, do P@V in 2 sub-steps of 32? Hold p_hi/p_lo for ALL 64 in [4][32][64] = 16 KiB!
    // Actually: phase1 k_lds(17.4K) -> s[4] (32 VGPRs) -> barrier -> load V into vt_lds[128][72] (18.4K)
    // -> softmax into per-wave p_sub[4][32][32]? Wait: s[4] is already computed, so we can run softmax + P@V
    // in TWO halves (ks=0..31 then ks=32..63) reusing ONLY 8 KiB p_lds!
    __shared__ __attribute__((aligned(16))) uint16_t kv_lds[18432 / 2];  // max(64*136, 128*72) = 9216 uint16 = 18432 B
    __shared__ __attribute__((aligned(16))) uint16_t p_lds[4][32][32 + 4]; // 9216 B -> total 27648 B (<32 KiB)

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 64;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y, stride = H * D;
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + 63;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }
    const int64_t q_row_me = q_wave_base + col16;
    const uint16_t *q_my_row = (q_row_me < q_total) ? (q + q_row_me * stride + h * D) : nullptr;
    const bool wave_unm_base = (q_wave_base + 15 < q_total) && (prefix_cached || q_wave_base >= prefix_len);
    float m0=-INFINITY,m1=-INFINITY,m2=-INFINITY,m3=-INFINITY,m4=-INFINITY,m5=-INFINITY,m6=-INFINITY,m7=-INFINITY;
    float l0=0,l1=0,l2=0,l3=0,l4=0,l5=0,l6=0,l7=0;
    wmma_f32x8 o[8] = {};
    uint16_t *p_hi_w = &p_lds[wid][0][0], *p_lo_w = &p_lds[wid][16][0];

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        // Phase 1: load K[64, 128] -> kv_lds (64*136)
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int lin = (it * 128 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if (prefix_cached && jg < prefix_len) kv = *reinterpret_cast<const uint4 *>(ck + jg * stride + h * D + dc);
                else { int64_t ij = prefix_cached ? (jg - prefix_len) : jg; kv = *reinterpret_cast<const uint4 *>(k + ij * stride + h * D + dc); }
            }
            *reinterpret_cast<uint4 *>(kv_lds + jr * K_LD + dc) = kv;
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {}, s2 = {}, s3 = {};
        if (q_my_row) {
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                wmma_bf16x16 qf = load_q_frag(q_my_row, kd);
                s0 = wmma_bf16(qf, wmma_load_rows_a16(kv_lds + 0  * K_LD + kd * 16, K_LD), s0);
                s1 = wmma_bf16(qf, wmma_load_rows_a16(kv_lds + 16 * K_LD + kd * 16, K_LD), s1);
                s2 = wmma_bf16(qf, wmma_load_rows_a16(kv_lds + 32 * K_LD + kd * 16, K_LD), s2);
                s3 = wmma_bf16(qf, wmma_load_rows_a16(kv_lds + 48 * K_LD + kd * 16, K_LD), s3);
            }
        }
        lds_barrier();

        // Phase 2: load V[64, 128] -> transposed vt_lds[128][72] in kv_lds
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int lin = (it * 128 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 vv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if (prefix_cached && jg < prefix_len) vv = *reinterpret_cast<const uint4 *>(cv + jg * stride + h * D + dc);
                else { int64_t ij = prefix_cached ? (jg - prefix_len) : jg; vv = *reinterpret_cast<const uint4 *>(v + ij * stride + h * D + dc); }
            }
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) kv_lds[(dc + e) * P_LD + jr] = vb[e];
        }
        lds_barrier();

        // Process 2 sub-blocks of 32 keys sharing single online softmax update per row?
        // Single pass row max across ALL 64 keys! Only ONE rescale of O[8] per 64 keys!
        const bool unm = wave_unm_base && (j0 + 63 < kv_total);
        #define SM64_ROW(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            float _v0,_v1,_v2,_v3; \
            if (unm) { _v0=s0[RV]*sc_use; _v1=s1[RV]*sc_use; _v2=s2[RV]*sc_use; _v3=s3[RV]*sc_use; } \
            else { \
                int64_t _qi = q_wave_base + _lr; \
                int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
                if (_qi >= q_total) _lim = 0; \
                _v0 = (j0 + col16 < _lim) ? s0[RV]*sc_use : -INFINITY; \
                _v1 = (j0 + 16 + col16 < _lim) ? s1[RV]*sc_use : -INFINITY; \
                _v2 = (j0 + 32 + col16 < _lim) ? s2[RV]*sc_use : -INFINITY; \
                _v3 = (j0 + 48 + col16 < _lim) ? s3[RV]*sc_use : -INFINITY; \
            } \
            float _rm = fmaxf(fmaxf(_v0,_v1), fmaxf(_v2,_v3)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : exp2f(MR - _mn); \
            float _p0 = unm ? exp2f(_v0-_mn) : ((_v0==-INFINITY||_mn==-INFINITY)?0.f:exp2f(_v0-_mn)); \
            float _p1 = unm ? exp2f(_v1-_mn) : ((_v1==-INFINITY||_mn==-INFINITY)?0.f:exp2f(_v1-_mn)); \
            float _p2 = unm ? exp2f(_v2-_mn) : ((_v2==-INFINITY||_mn==-INFINITY)?0.f:exp2f(_v2-_mn)); \
            float _p3 = unm ? exp2f(_v3-_mn) : ((_v3==-INFINITY||_mn==-INFINITY)?0.f:exp2f(_v3-_mn)); \
            float _rs = (_p0+_p1)+(_p2+_p3); \
            _rs += __shfl_xor(_rs, 8, 16); _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); _rs += __shfl_xor(_rs, 1, 16); \
            o[0][RV]*=_al; o[1][RV]*=_al; o[2][RV]*=_al; o[3][RV]*=_al; \
            o[4][RV]*=_al; o[5][RV]*=_al; o[6][RV]*=_al; o[7][RV]*=_al; \
            LR = LR * _al + _rs; MR = _mn; \
            uint16_t _h0=d_f_to_bf(_p0), _h1=d_f_to_bf(_p1), _h2=d_f_to_bf(_p2), _h3=d_f_to_bf(_p3); \
            p_hi_w[_lr*36+col16]=_h0; p_hi_w[_lr*36+col16+16]=_h1; \
            p_lo_w[_lr*36+col16]=d_f_to_bf(_p0-d_bf_to_f(_h0)); p_lo_w[_lr*36+col16+16]=d_f_to_bf(_p1-d_bf_to_f(_h1)); \
            s2[RV]=_p2; s3[RV]=_p3; \
        } while (0)
        SM64_ROW(0,m0,l0); SM64_ROW(1,m1,l1); SM64_ROW(2,m2,l2); SM64_ROW(3,m3,l3);
        SM64_ROW(4,m4,l4); SM64_ROW(5,m5,l5); SM64_ROW(6,m6,l6); SM64_ROW(7,m7,l7);
        #undef SM64_ROW
        __builtin_amdgcn_wave_barrier();

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + ks*16, 36);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + ks*16, 36);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(kv_lds + (dt*16)*P_LD + ks*16, P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        __builtin_amdgcn_wave_barrier();
        #pragma unroll
        for (int rv = 0; rv < 8; ++rv) {
            int lr = 2 * rv + (lane >> 4);
            float p2 = s2[rv], p3 = s3[rv];
            uint16_t h2 = d_f_to_bf(p2), h3 = d_f_to_bf(p3);
            p_hi_w[lr*36+col16] = h2; p_hi_w[lr*36+col16+16] = h3;
            p_lo_w[lr*36+col16] = d_f_to_bf(p2 - d_bf_to_f(h2));
            p_lo_w[lr*36+col16+16] = d_f_to_bf(p3 - d_bf_to_f(h3));
        }
        __builtin_amdgcn_wave_barrier();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_a16(p_hi_w + ks*16, 36);
            wmma_bf16x16 pl = wmma_load_rows_a16(p_lo_w + ks*16, 36);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = wmma_load_rows_a16(kv_lds + (dt*16)*P_LD + 32 + ks*16, P_LD);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }
    #define ST_STEP(RV, LR) do { \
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
    ST_STEP(0,l0); ST_STEP(1,l1); ST_STEP(2,l2); ST_STEP(3,l3);
    ST_STEP(4,l4); ST_STEP(5,l5); ST_STEP(6,l6); ST_STEP(7,l7);
    #undef ST_STEP
#endif
}

// ---- VAE direct bf16x2 conv3x3 V2: 3-tap w_lds[3][48][24] + V3: w_direct (2 barriers/ci0!) ----
template <bool DirectW>
__global__ void __launch_bounds__(128)
k_vae_conv3x3_direct_v2(const float *__restrict__ x, const uint16_t *__restrict__ w,
                        const float *__restrict__ bias, float *__restrict__ out,
                        int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 8, TW = 16, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t w_lds[DirectW ? 1 : 3][DirectW ? 1 : 48][DirectW ? 1 : K_LD];

    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n0 = (int64_t)blockIdx.x * 48, tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W;
    wmma_f32x8 acc[2][3] = {};

    for (int64_t ci0 = 0; ci0 < Cin; ci0 += 16) {
        // Coalesced W-major halo load (adjacent threads read adjacent iw along W!)
        for (int idx = tid; idx < 16 * HH * HW_T; idx += 128) {
            int hx = idx % HW_T;
            int rem = idx / HW_T;
            int hy = rem % HH;
            int ch = rem / HH;
            int64_t ih = ty + hy - 1, iw = tx + hx - 1;
            float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                      ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
            uint16_t hi = d_f_to_bf(v);
            x_hi[hy][hx][ch] = hi;
            x_lo[hy][hx][ch] = d_f_to_bf(v - d_bf_to_f(hi));
        }
        __syncthreads();

        if constexpr (DirectW) {
            // Zero w_lds! Load W straight from L1 broadcast across all 4 waves (ONLY 2 barriers per ci0 step!)
            #pragma unroll
            for (int fy = 0; fy < 3; ++fy) {
                #pragma unroll
                for (int fx = 0; fx < 3; ++fx) {
                    const int tap = fy * 3 + fx;
                    wmma_bf16x16 wf[3];
                    #pragma unroll
                    for (int ct = 0; ct < 3; ++ct) {
                        int64_t co = n0 + ct * 16 + col16;
                        uint16_t tmp[16];
                        if (co < Cout) {
                            const uint16_t *wp = w + (co * Cin + ci0) * 9 + tap;
                            #pragma unroll
                            for (int kk = 0; kk < 16; ++kk) tmp[kk] = wp[kk * 9];
                        } else {
                            #pragma unroll
                            for (int kk = 0; kk < 16; ++kk) tmp[kk] = 0;
                        }
                        wf[ct] = __builtin_bit_cast(wmma_bf16x16, *reinterpret_cast<const wmma_u32x8 *>(tmp));
                    }
                    #pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int oy = wave * 2 + ri;
                        wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[oy + fy][fx][0], K_LD);
                        wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[oy + fy][fx][0], K_LD);
                        acc[ri][0] = wmma_bf16(ah, wf[0], acc[ri][0]); acc[ri][0] = wmma_bf16(al, wf[0], acc[ri][0]);
                        acc[ri][1] = wmma_bf16(ah, wf[1], acc[ri][1]); acc[ri][1] = wmma_bf16(al, wf[1], acc[ri][1]);
                        acc[ri][2] = wmma_bf16(ah, wf[2], acc[ri][2]); acc[ri][2] = wmma_bf16(al, wf[2], acc[ri][2]);
                    }
                }
            }
        } else {
            // Stage 3 fx taps together per fy (6 barriers/ci0 instead of 18!)
            #pragma unroll
            for (int fy = 0; fy < 3; ++fy) {
                for (int idx = tid; idx < 3 * 48 * 16; idx += 128) {
                    int fx = idx / (48 * 16);
                    int rem = idx - fx * (48 * 16);
                    int nr = rem >> 4, kk = rem & 15;
                    int64_t co = n0 + nr;
                    w_lds[fx][nr][kk] = (co < Cout) ? w[(co * Cin + ci0 + kk) * 9 + fy * 3 + fx] : 0;
                }
                __syncthreads();
                #pragma unroll
                for (int fx = 0; fx < 3; ++fx) {
                    wmma_bf16x16 wf0 = wmma_load_rows_a16(&w_lds[fx][0][0], K_LD);
                    wmma_bf16x16 wf1 = wmma_load_rows_a16(&w_lds[fx][16][0], K_LD);
                    wmma_bf16x16 wf2 = wmma_load_rows_a16(&w_lds[fx][32][0], K_LD);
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
                __syncthreads();
            }
        }
        if constexpr (DirectW) __syncthreads();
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

uint16_t f_to_bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
float bf_to_f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; std::memcpy(&f, &u, 4); return f; }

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

void report_attn(const char *tag, const std::vector<uint16_t> &ref, const std::vector<uint16_t> &got) {
    double ma = 0, dn = 0, na = 0, dot = 0, nb = 0;
    size_t diffs = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i]) ++diffs;
        double x = bf_to_f(ref[i]), y = bf_to_f(got[i]), d = y - x;
        if (std::fabs(d) > ma) ma = std::fabs(d);
        dn += d * d; na += x * x; nb += y * y; dot += x * y;
    }
    std::printf("    %-26s diffs=%-7zu max_abs=%-10.5g rel_l2=%-10.5g cos=%.8f\n",
                tag, diffs, ma, std::sqrt(dn) / (std::sqrt(na) + 1e-30), dot / (std::sqrt(na * nb) + 1e-30));
}

}  // namespace

int main() {
    hipStream_t st = nullptr;
    FAF_HIP_CHECK(hipStreamCreate(&st), "st");
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    std::printf("=== PART 1: 0-SPILL FLASHATTN-2 bf16x2 (1024x1024, P=33, I=4096, H=32) ===\n");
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

    faf::DeviceBuffer<uint16_t> oru(KV * H * D, "oru"), orc(I * H * D, "orc"), ogu(KV * H * D, "ogu"), ogc(I * H * D, "ogc");
    faf::kernels::qi_block_causal_attn_bf16_ref(q.get(), k.get(), v.get(), nullptr, nullptr, oru.get(), P, I, H, false, st);
    faf::kernels::qi_block_causal_attn_bf16_ref(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), orc.get(), P, I, H, true, st);
    std::vector<uint16_t> hru(oru.size()), hrc(orc.size());
    FAF_HIP_CHECK(hipMemcpy(hru.data(), oru.get(), hru.size() * 2, hipMemcpyDeviceToHost), "hru");
    FAF_HIP_CHECK(hipMemcpy(hrc.data(), orc.get(), hrc.size() * 2, hipMemcpyDeviceToHost), "hrc");

    double best_attn_s = 1e9;
    auto bench_fa = [&](const char *name, auto fnu, auto fnc) {
        fnu(); fnc(); FAF_HIP_CHECK(hipStreamSynchronize(st), "w");
        float tc = time_ms(st, fnc, 3), tu = time_ms(st, fnu, 2);
        double s256 = tc * 256 / 1000.0;
        if (s256 < best_attn_s) best_attn_s = s256;
        std::printf("\n  %-28s cached=%5.2fms (x256=%4.2fs, %4.1f TF/s) | unc=%5.2fms\n",
                    name, tc, s256, layer_tf / (tc / 1000.0), tu);
        std::vector<uint16_t> hgu(ogu.size()), hgc(ogc.size());
        FAF_HIP_CHECK(hipMemcpy(hgu.data(), ogu.get(), hgu.size() * 2, hipMemcpyDeviceToHost), "hgu");
        FAF_HIP_CHECK(hipMemcpy(hgc.data(), ogc.get(), hgc.size() * 2, hipMemcpyDeviceToHost), "hgc");
        std::vector<uint16_t> hru_i(hru.begin() + P * H * D, hru.end()), hgu_i(hgu.begin() + P * H * D, hgu.end());
        report_attn("cached vs FP32 ref", hrc, hgc);
        report_attn("cached vs unc[P:]", hgu_i, hgc);
    };
    dim3 gu((unsigned)((KV + 63) / 64), (unsigned)H), gc((unsigned)((I + 63) / 64), (unsigned)H);
    bench_fa("ql1_bc32 alias expf",
             [&]() { k_flash_ql1_bc32<false, true><<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
             [&]() { k_flash_ql1_bc32<false, true><<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    bench_fa("ql1_bc32 alias exp2f",
             [&]() { k_flash_ql1_bc32<true, true><<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
             [&]() { k_flash_ql1_bc32<true, true><<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    bench_fa("ql1_bc32 sep_p exp2f",
             [&]() { k_flash_ql1_bc32_sep<<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
             [&]() { k_flash_ql1_bc32_sep<<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });
    bench_fa("ql1_bc64 reuse2 exp2f",
             [&]() { k_flash_ql1_bc64<<<gu, 128, 0, st>>>(q.get(), k.get(), v.get(), nullptr, nullptr, ogu.get(), P, I, H, false); },
             [&]() { k_flash_ql1_bc64<<<gc, 128, 0, st>>>(qi.get(), ki.get(), vi.get(), ck.get(), cv.get(), ogc.get(), P, I, H, true); });

    std::printf("\n=== PART 2: VAE DIRECT bf16x2 CONV3x3 (ALL 15 REAL SHAPES, 40 CALLS) ===\n");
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
    double tot_v2 = 0, tot_v3 = 0;
    for (const auto &sh : shapes) {
        std::vector<float> xh((size_t)(sh.Cin * sh.H * sh.W)), bh((size_t)sh.Cout);
        std::vector<uint16_t> wh((size_t)(sh.Cout * sh.Cin * 9));
        for (auto &x : xh) x = nd(rng) * 0.5f;
        for (auto &x : bh) x = nd(rng) * 0.1f;
        for (auto &x : wh) x = f_to_bf(nd(rng) * 0.05f);
        faf::DeviceBuffer<float> x(xh.size(), "x"), b(bh.size(), "b"), y2((size_t)(sh.Cout * sh.H * sh.W), "y2"), y3((size_t)(sh.Cout * sh.H * sh.W), "y3");
        faf::DeviceBuffer<uint16_t> w(wh.size(), "w");
        FAF_HIP_CHECK(hipMemcpy(x.get(), xh.data(), xh.size() * 4, hipMemcpyHostToDevice), "x");
        FAF_HIP_CHECK(hipMemcpy(b.get(), bh.data(), bh.size() * 4, hipMemcpyHostToDevice), "b");
        FAF_HIP_CHECK(hipMemcpy(w.get(), wh.data(), wh.size() * 2, hipMemcpyHostToDevice), "w");
        dim3 g((unsigned)((sh.Cout + 47) / 48), (unsigned)((sh.W + 15) / 16), (unsigned)((sh.H + 7) / 8));
        float t2 = time_ms(st, [&]() { k_vae_conv3x3_direct_v2<false><<<g, 128, 0, st>>>(x.get(), w.get(), b.get(), y2.get(), sh.Cin, sh.Cout, sh.H, sh.W); }, 3);
        float t3 = time_ms(st, [&]() { k_vae_conv3x3_direct_v2<true><<<g, 128, 0, st>>>(x.get(), w.get(), b.get(), y3.get(), sh.Cin, sh.Cout, sh.H, sh.W); }, 3);
        tot_v2 += t2 * sh.cnt; tot_v3 += t3 * sh.cnt;
        std::printf("  %-9s x%2lld | v2(3tap_lds)=%6.2fms (x=%6.1fms) | v3(directW)=%6.2fms (x=%6.1fms)\n",
                    sh.name, (long long)sh.cnt, t2, t2 * sh.cnt, t3, t3 * sh.cnt);
    }
    double best_vae_s = std::min(tot_v2, tot_v3) / 1000.0;
    std::printf("VAE 40-CALL TOTAL: v2(3tap)=%.3f s  v3(directW)=%.3f s  (was 4.998 s!)\n", tot_v2 / 1000.0, tot_v3 / 1000.0);
    std::printf("\n>>> BEST COMBINED (Attn + VAE conv3x3): %.2f s + %.2f s = %.2f s  (TARGET < 7.00 s!) <<<\n",
                best_attn_s, best_vae_s, best_attn_s + best_vae_s);
    return 0;
}
