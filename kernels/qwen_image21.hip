#include "kernels/qwen_image21.hpp"

#include "common/hip_check.hpp"
#include "kernels/wmma.hpp"
#include "kernels/wmma_gemm.hpp"
#include <cmath>

namespace faf::kernels {

namespace {

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    // Round-to-nearest-even
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7fffu + lsb;
    return (uint16_t)((u + bias) >> 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float k = 0.7978845608028654f;  // sqrt(2/pi)
    float u = k * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + tanhf(u));
}

__global__ void k_rmsnorm_zc_bf16(const uint16_t *x, const float *w, uint16_t *out, int64_t D, float eps) {
    int64_t r = blockIdx.x;
    const uint16_t *xr = x + r * D;
    uint16_t *orow = out + r * D;
    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) * inv * (1.0f + w[i]);
        orow[i] = f32_to_bf16(v);
    }
}

__global__ void k_modulated_rmsnorm_bf16(const uint16_t *x, const float *scale_p, const float *scale_i,
                                         uint16_t *out, int64_t prefix_len, int64_t D, float eps) {
    // Exact LayerNorm(elementwise_affine=False) * (1 + scale): subtract mean before rsqrt(var + eps)!
    int64_t r = blockIdx.x;
    const uint16_t *xr = x + r * D;
    uint16_t *orow = out + r * D;
    const float *sc = (r < prefix_len) ? scale_p : scale_i;
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float sum = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) sum += bf16_to_f32(xr[i]);
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = smem[0];
    __syncthreads();

    float ss = 0.0f;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float d = bf16_to_f32(xr[i]) - mean;
        ss += d * d;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (bf16_to_f32(xr[i]) - mean) * inv * (1.0f + sc[i]);
        orow[i] = f32_to_bf16(v);
    }
}

__global__ void k_gated_residual_bf16(uint16_t *x, const uint16_t *y,
                                      const float *gate_p, const float *gate_i,
                                      int64_t prefix_len, int64_t D) {
    int64_t r = blockIdx.x;
    const float *g = (r < prefix_len) ? gate_p : gate_i;
    uint16_t *xr = x + r * D;
    const uint16_t *yr = y + r * D;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) {
        float v = bf16_to_f32(xr[i]) + g[i] * bf16_to_f32(yr[i]);
        xr[i] = f32_to_bf16(v);
    }
}

__global__ void k_gelu_tanh_bf16(const uint16_t *x, uint16_t *out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(gelu_tanh_f(bf16_to_f32(x[i])));
}

__global__ void k_silu_bf16(const uint16_t *x, uint16_t *out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(silu_f(bf16_to_f32(x[i])));
}

__global__ void k_swiglu_sep_bf16(const uint16_t *gate, const uint16_t *proj, uint16_t *out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16(silu_f(bf16_to_f32(gate[i])) * bf16_to_f32(proj[i]));
}

__global__ void k_timestep_embed_256(float t_img, uint16_t *out) {
    int i = threadIdx.x;  // 0..127
    const float max_period = 10000.0f;
    float freq = expf(-logf(max_period) * (float)i / 128.0f);
    // Row 0: image timestep
    float a0 = t_img * freq;
    out[i] = f32_to_bf16(cosf(a0));
    out[128 + i] = f32_to_bf16(sinf(a0));
    // Row 1: t = 0 (prefix text)
    out[256 + i] = f32_to_bf16(1.0f);
    out[256 + 128 + i] = f32_to_bf16(0.0f);
}

__global__ void k_unpack_mod_f32(const uint16_t *mod, int64_t D,
                                 float *s1i, float *g1i, float *s2i, float *g2i,
                                 float *s1p, float *g1p, float *s2p, float *g2p) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    int64_t stride = 4 * D;
    s1i[i] = bf16_to_f32(mod[0 * D + i]);
    g1i[i] = tanhf(bf16_to_f32(mod[1 * D + i]));
    s2i[i] = bf16_to_f32(mod[2 * D + i]);
    g2i[i] = tanhf(bf16_to_f32(mod[3 * D + i]));
    s1p[i] = bf16_to_f32(mod[stride + 0 * D + i]);
    g1p[i] = tanhf(bf16_to_f32(mod[stride + 1 * D + i]));
    s2p[i] = bf16_to_f32(mod[stride + 2 * D + i]);
    g2p[i] = tanhf(bf16_to_f32(mod[stride + 3 * D + i]));
}

// Per-head RMSNorm (dim=128) + 3-axis RoPE (16, 56, 56) interleaved pair rotation:
// Each axis k with dim d_k has d_k/2 complex pairs (2j, 2j+1) with freq = 1 / theta^(2j / d_k).
__device__ __forceinline__ void norm_and_rope_head_3axis(
    uint16_t *row, const float *w, float p0, float p1, float p2, float eps, float theta, int lane) {
    // 32 lanes, each owns 4 contiguous elements (2 pairs)
    int base = lane * 4;
    float x0 = bf16_to_f32(row[base + 0]);
    float x1 = bf16_to_f32(row[base + 1]);
    float x2 = bf16_to_f32(row[base + 2]);
    float x3 = bf16_to_f32(row[base + 3]);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss = warp_reduce_sum(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    x0 = x0 * inv * w[base + 0];
    x1 = x1 * inv * w[base + 1];
    x2 = x2 * inv * w[base + 2];
    x3 = x3 * inv * w[base + 3];

    // Rotate pairs (base+0, base+1) and (base+2, base+3)
    auto apply_pair = [&](int pair_idx, float a, float b, float &oa, float &ob) {
        float pos;
        int local, axis_d;
        if (pair_idx < 8) {            // axis 0: dim 16 (8 pairs)
            pos = p0; local = pair_idx; axis_d = 16;
        } else if (pair_idx < 36) {    // axis 1: dim 56 (28 pairs)
            pos = p1; local = pair_idx - 8; axis_d = 56;
        } else {                       // axis 2: dim 56 (28 pairs)
            pos = p2; local = pair_idx - 36; axis_d = 56;
        }
        float freq = 1.0f / powf(theta, (float)(2 * local) / (float)axis_d);
        float ang = pos * freq;
        float c = cosf(ang), s = sinf(ang);
        oa = a * c - b * s;
        ob = a * s + b * c;
    };
    float o0, o1, o2, o3;
    apply_pair(lane * 2 + 0, x0, x1, o0, o1);
    apply_pair(lane * 2 + 1, x2, x3, o2, o3);
    row[base + 0] = f32_to_bf16(o0);
    row[base + 1] = f32_to_bf16(o1);
    row[base + 2] = f32_to_bf16(o2);
    row[base + 3] = f32_to_bf16(o3);
}

__global__ void k_qk_norm_rope_3axis_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                                          const float *pos3, int64_t N, int64_t H, float eps, float theta) {
    // 1 wave (32 lanes) per (token, head) -> blockDim.x = 128 (4 heads/block)
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t idx = (int64_t)blockIdx.x * 4 + wid;
    if (idx >= N * H) return;
    int64_t t = idx / H;
    int64_t h = idx % H;
    float p0 = pos3[t * 3 + 0];
    float p1 = pos3[t * 3 + 1];
    float p2 = pos3[t * 3 + 2];
    int64_t off = (t * H + h) * 128;
    norm_and_rope_head_3axis(q + off, wq, p0, p1, p2, eps, theta, lane);
    norm_and_rope_head_3axis(k + off, wk, p0, p1, p2, eps, theta, lane);
}

// Exact bf16x2 (P_hi + P_lo) Wave32 WMMA Flash-Attention for Qwen-Image 2.1 (D=128, H=32, FP32 accum).
// Tile: BR=32 queries x D=128 split across 4 waves as (q_grp=2, d_grp=2): each wave owns 16 Q rows x 64 D cols
// (o[4] = 32 VGPRs, fully in registers, ScratchSize=0, 0 spills). BC=32 keys/values, total LDS=24.1 KiB (<32 KiB).
// Q@K^T is split across d_grp (kd=0..63 vs 64..127) and reduced through k_lds alias after lds_barrier().
// Matches AGENTS.md §3.5 & §4.8: zero precision shortcuts, full IEEE expf(), zero register spills.
__global__ void __launch_bounds__(128)
k_block_causal_attn_wmma_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                              const uint16_t *ck, const uint16_t *cv,
                              uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                              bool prefix_cached) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int D = 128;
    constexpr int BC = 32;
    constexpr int K_LD = D + 8;       // +16 B pad (8704 B >= 8192 B s_lds alias)
    constexpr int P_LD = BC + 8;      // +16 B pad
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_hi_lds[2][16][P_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_lo_lds[2][16][P_LD];

    const int tid = threadIdx.x;      // 0..127
    const int wid = tid >> 5;         // 0..3
    const int q_grp = wid >> 1;       // 0..1 (16 Q rows each -> BR=32)
    const int d_grp = wid & 1;        // 0..1 (64 D cols each -> D=128)
    const int d_base = d_grp * 64;
    const int lane = tid & 31;        // 0..31
    const int row16 = lane & 15;      // 0..15
    const int col16 = lane & 15;      // 0..15
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * 32;
    const int64_t q_wave_base = q_block_base + (int64_t)q_grp * 16;
    const int64_t h = blockIdx.y;
    const int64_t stride = H * D;
    const float scale = 1.0f / sqrtf((float)D);

    // Block-level early exit upper bound for causal prefix tiles
    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + 31;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }

    // All accumulators stay strictly in VGPRs (ScratchSize = 0)
    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float m4 = -INFINITY, m5 = -INFINITY, m6 = -INFINITY, m7 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float l4 = 0.0f, l5 = 0.0f, l6 = 0.0f, l7 = 0.0f;
    wmma_f32x8 o0 = {}, o1 = {}, o2 = {}, o3 = {};

    const int64_t q_row_me = q_wave_base + row16;
    const uint16_t *q_my_row = (q_row_me < q_total) ? (q + q_row_me * stride + h * D + d_base) : nullptr;
    float *s_lds = reinterpret_cast<float *>(&k_lds[0][0]);  // [2 q_grp][2 d_grp][16 lr][32 j] = 8192 B

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        // Cooperative load K[BC, 128] -> k_lds and V[BC, 128] -> vt_lds[128, BC]
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int lin = (it * 128 + tid) * 8;
            int jr = lin >> 7;
            int dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0, 0, 0, 0);
            uint4 vv = make_uint4(0, 0, 0, 0);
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

        // Split Q @ K^T across d_grp (each wave computes 4 K16 steps = 64 dims)
        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 64; kd += 16) {
            wmma_bf16x16 qf;
            if (q_my_row) {
                const uint4 *qp = reinterpret_cast<const uint4 *>(q_my_row + kd);
                uint4 lo = qp[0], hi = qp[1];
                wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                qf = __builtin_bit_cast(wmma_bf16x16, u);
            } else {
                wmma_u32x8 u = {};
                qf = __builtin_bit_cast(wmma_bf16x16, u);
            }
            wmma_bf16x16 kf0 = wmma_load_rows_a16(&k_lds[0][d_base + kd], K_LD);
            wmma_bf16x16 kf1 = wmma_load_rows_a16(&k_lds[16][d_base + kd], K_LD);
            s0 = wmma_bf16(qf, kf0, s0);
            s1 = wmma_bf16(qf, kf1, s1);
        }
        lds_barrier();  // done reading k_lds before aliasing it as s_lds

        // Write partial scores into s_lds[q_grp][d_grp][lr][col]
        const int s_base_off = (q_grp * 2 + d_grp) * 512;
        #pragma unroll
        for (int rv = 0; rv < 8; ++rv) {
            int lr = 2 * rv + (lane >> 4);
            s_lds[s_base_off + lr * 32 + col16] = s0[rv];
            s_lds[s_base_off + lr * 32 + col16 + 16] = s1[rv];
        }
        lds_barrier();

        // Both d_grp waves read combined scores & update their scalar m/l and rescale o0..o3 in registers
        const int off0 = (q_grp * 2 + 0) * 512;
        const int off1 = (q_grp * 2 + 1) * 512;
        const int64_t j_a = j0 + col16;
        const int64_t j_b = j0 + 16 + col16;

        #define QI_SOFTMAX_ROW(RV, MR, LR) do { \
            int _lr = 2 * (RV) + (lane >> 4); \
            int64_t _qi = q_wave_base + _lr; \
            int64_t _lim = (!prefix_cached && _qi < prefix_len) ? (_qi + 1) : kv_total; \
            if (_qi >= q_total) _lim = 0; \
            float _sa = s_lds[off0 + _lr * 32 + col16] + s_lds[off1 + _lr * 32 + col16]; \
            float _sb = s_lds[off0 + _lr * 32 + col16 + 16] + s_lds[off1 + _lr * 32 + col16 + 16]; \
            float _va = (j_a < _lim) ? (_sa * scale) : -INFINITY; \
            float _vb = (j_b < _lim) ? (_sb * scale) : -INFINITY; \
            float _rm = fmaxf(_va, _vb); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 8, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 4, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 2, 16)); \
            _rm = fmaxf(_rm, __shfl_xor(_rm, 1, 16)); \
            float _mn = fmaxf(MR, _rm); \
            float _al = (MR == -INFINITY || _mn == -INFINITY) ? 0.0f : expf(MR - _mn); \
            float _pa = (_va == -INFINITY || _mn == -INFINITY) ? 0.0f : expf(_va - _mn); \
            float _pb = (_vb == -INFINITY || _mn == -INFINITY) ? 0.0f : expf(_vb - _mn); \
            float _rs = _pa + _pb; \
            _rs += __shfl_xor(_rs, 8, 16); \
            _rs += __shfl_xor(_rs, 4, 16); \
            _rs += __shfl_xor(_rs, 2, 16); \
            _rs += __shfl_xor(_rs, 1, 16); \
            o0[RV] *= _al; o1[RV] *= _al; o2[RV] *= _al; o3[RV] *= _al; \
            LR = LR * _al + _rs; \
            MR = _mn; \
            if (d_grp == 0) { \
                uint16_t _ha = f32_to_bf16(_pa), _la = f32_to_bf16(_pa - bf16_to_f32(_ha)); \
                uint16_t _hb = f32_to_bf16(_pb), _lb = f32_to_bf16(_pb - bf16_to_f32(_hb)); \
                p_hi_lds[q_grp][_lr][col16] = _ha; \
                p_hi_lds[q_grp][_lr][col16 + 16] = _hb; \
                p_lo_lds[q_grp][_lr][col16] = _la; \
                p_lo_lds[q_grp][_lr][col16 + 16] = _lb; \
            } \
        } while (0)

        QI_SOFTMAX_ROW(0, m0, l0);
        QI_SOFTMAX_ROW(1, m1, l1);
        QI_SOFTMAX_ROW(2, m2, l2);
        QI_SOFTMAX_ROW(3, m3, l3);
        QI_SOFTMAX_ROW(4, m4, l4);
        QI_SOFTMAX_ROW(5, m5, l5);
        QI_SOFTMAX_ROW(6, m6, l6);
        QI_SOFTMAX_ROW(7, m7, l7);
        #undef QI_SOFTMAX_ROW
        lds_barrier();

        // O += P_hi @ V + P_lo @ V for this wave's 4 D-tiles (64 cols)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            wmma_bf16x16 ph = wmma_load_rows_a16(&p_hi_lds[q_grp][0][koff], P_LD);
            wmma_bf16x16 pl = wmma_load_rows_a16(&p_lo_lds[q_grp][0][koff], P_LD);
            wmma_bf16x16 vf;
            vf = wmma_load_rows_a16(&vt_lds[d_base + 0][koff], P_LD);  o0 = wmma_bf16(ph, vf, o0); o0 = wmma_bf16(pl, vf, o0);
            vf = wmma_load_rows_a16(&vt_lds[d_base + 16][koff], P_LD); o1 = wmma_bf16(ph, vf, o1); o1 = wmma_bf16(pl, vf, o1);
            vf = wmma_load_rows_a16(&vt_lds[d_base + 32][koff], P_LD); o2 = wmma_bf16(ph, vf, o2); o2 = wmma_bf16(pl, vf, o2);
            vf = wmma_load_rows_a16(&vt_lds[d_base + 48][koff], P_LD); o3 = wmma_bf16(ph, vf, o3); o3 = wmma_bf16(pl, vf, o3);
        }
        lds_barrier();
    }

    // Store normalized output slice [16, 64]
    #define QI_STORE_ROW(RV, LR) do { \
        int _lr = 2 * (RV) + (lane >> 4); \
        int64_t _qi = q_wave_base + _lr; \
        if (_qi < q_total) { \
            float _inv = (LR > 0.0f) ? (1.0f / LR) : 0.0f; \
            uint16_t *_dst = out + _qi * stride + h * D + d_base + col16; \
            _dst[0]  = f32_to_bf16(o0[RV] * _inv); \
            _dst[16] = f32_to_bf16(o1[RV] * _inv); \
            _dst[32] = f32_to_bf16(o2[RV] * _inv); \
            _dst[48] = f32_to_bf16(o3[RV] * _inv); \
        } \
    } while (0)
    QI_STORE_ROW(0, l0); QI_STORE_ROW(1, l1); QI_STORE_ROW(2, l2); QI_STORE_ROW(3, l3);
    QI_STORE_ROW(4, l4); QI_STORE_ROW(5, l5); QI_STORE_ROW(6, l6); QI_STORE_ROW(7, l7);
    #undef QI_STORE_ROW
#endif
}

// Block-causal Wave32 attention (reference fallback for non-gfx1151 or D!=128).
__global__ void k_block_causal_attn_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                         const uint16_t *ck, const uint16_t *cv,
                                         uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                                         bool prefix_cached) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    int64_t qi = (int64_t)blockIdx.x * 4 + wid;
    int64_t h = blockIdx.y;
    if (qi >= q_total) return;

    const float scale = 1.0f / sqrtf(128.0f);
    int64_t q_off = (qi * H + h) * 128 + lane * 4;
    float q0 = bf16_to_f32(q[q_off + 0]);
    float q1 = bf16_to_f32(q[q_off + 1]);
    float q2 = bf16_to_f32(q[q_off + 2]);
    float q3 = bf16_to_f32(q[q_off + 3]);

    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    auto attend_one = [&](const uint16_t *kp, const uint16_t *vp) {
        float dot = q0 * bf16_to_f32(kp[0]) + q1 * bf16_to_f32(kp[1])
                  + q2 * bf16_to_f32(kp[2]) + q3 * bf16_to_f32(kp[3]);
        dot = warp_reduce_sum(dot) * scale;
        float mn = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = l * alpha + p;
        o0 = o0 * alpha + p * bf16_to_f32(vp[0]);
        o1 = o1 * alpha + p * bf16_to_f32(vp[1]);
        o2 = o2 * alpha + p * bf16_to_f32(vp[2]);
        o3 = o3 * alpha + p * bf16_to_f32(vp[3]);
        m = mn;
    };

    if (prefix_cached) {
        for (int64_t j = 0; j < prefix_len; ++j) {
            int64_t ko = (j * H + h) * 128 + lane * 4;
            attend_one(ck + ko, cv + ko);
        }
        for (int64_t j = 0; j < img_len; ++j) {
            int64_t ko = (j * H + h) * 128 + lane * 4;
            attend_one(k + ko, v + ko);
        }
    } else {
        int64_t j_end = (qi < prefix_len) ? (qi + 1) : (prefix_len + img_len);
        for (int64_t j = 0; j < j_end; ++j) {
            int64_t ko = (j * H + h) * 128 + lane * 4;
            attend_one(k + ko, v + ko);
        }
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[q_off + 0] = f32_to_bf16(o0 * inv_l);
    out[q_off + 1] = f32_to_bf16(o1 * inv_l);
    out[q_off + 2] = f32_to_bf16(o2 * inv_l);
    out[q_off + 3] = f32_to_bf16(o3 * inv_l);
}

__global__ void k_pack_latent_bf16(const float *z, uint16_t *tok, int64_t C, int64_t HW) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * HW) return;
    int64_t hw = i / C, c = i % C;
    tok[hw * C + c] = f32_to_bf16(z[c * HW + hw]);
}

__global__ void k_unpack_latent_f32(const uint16_t *tok, float *z, int64_t C, int64_t HW) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * HW) return;
    int64_t hw = i / C, c = i % C;
    z[c * HW + hw] = bf16_to_f32(tok[hw * C + c]);
}

__global__ void k_euler_step_f32(float *z, const float *v, float dt, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) z[i] += dt * v[i];
}

// ---- Qwen3-VL-8B Text Encoder kernels ----

__global__ void k_embed_lookup_bf16(const int32_t *ids, const uint16_t *embed, uint16_t *out, int64_t D) {
    int64_t t = blockIdx.x;
    int32_t id = ids[t];
    const uint16_t *src = embed + (int64_t)id * D;
    uint16_t *dst = out + t * D;
    for (int64_t i = threadIdx.x; i < D; i += blockDim.x) dst[i] = src[i];
}

__device__ __forceinline__ void q3vl_norm_rope_head(uint16_t *row, const float *w, int64_t pos,
                                                    float eps, float theta, int lane) {
    // rotate_half over D=128: pair (j, j+64)
    float x_lo0 = bf16_to_f32(row[lane * 2 + 0]);
    float x_lo1 = bf16_to_f32(row[lane * 2 + 1]);
    float x_hi0 = bf16_to_f32(row[64 + lane * 2 + 0]);
    float x_hi1 = bf16_to_f32(row[64 + lane * 2 + 1]);
    float ss = x_lo0 * x_lo0 + x_lo1 * x_lo1 + x_hi0 * x_hi0 + x_hi1 * x_hi1;
    ss = warp_reduce_sum(ss);
    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
    x_lo0 = x_lo0 * inv * w[lane * 2 + 0];
    x_lo1 = x_lo1 * inv * w[lane * 2 + 1];
    x_hi0 = x_hi0 * inv * w[64 + lane * 2 + 0];
    x_hi1 = x_hi1 * inv * w[64 + lane * 2 + 1];

    int j0 = lane * 2 + 0, j1 = lane * 2 + 1;
    float f0 = 1.0f / powf(theta, (float)(2 * j0) / 128.0f);
    float f1 = 1.0f / powf(theta, (float)(2 * j1) / 128.0f);
    float c0 = cosf((float)pos * f0), s0 = sinf((float)pos * f0);
    float c1 = cosf((float)pos * f1), s1 = sinf((float)pos * f1);

    row[j0] = f32_to_bf16(x_lo0 * c0 - x_hi0 * s0);
    row[64 + j0] = f32_to_bf16(x_hi0 * c0 + x_lo0 * s0);
    row[j1] = f32_to_bf16(x_lo1 * c1 - x_hi1 * s1);
    row[64 + j1] = f32_to_bf16(x_hi1 * c1 + x_lo1 * s1);
}

__global__ void k_q3vl_qk_norm_rope_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                                         int64_t T, int64_t Hq, int64_t Hkv, float eps, float theta) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t idx = (int64_t)blockIdx.x * 4 + wid;
    int64_t tot = T * (Hq + Hkv);
    if (idx >= tot) return;
    int64_t per_t = Hq + Hkv;
    int64_t t = idx / per_t;
    int64_t h = idx % per_t;
    if (h < Hq) q3vl_norm_rope_head(q + (t * Hq + h) * 128, wq, t, eps, theta, lane);
    else q3vl_norm_rope_head(k + (t * Hkv + (h - Hq)) * 128, wk, t, eps, theta, lane);
}

__global__ void k_q3vl_causal_gqa_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                       uint16_t *out, int64_t T, int64_t Hq, int64_t Hkv) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t qi = (int64_t)blockIdx.x * 4 + wid;
    int64_t h = blockIdx.y;
    if (qi >= T) return;
    int64_t kh = h / (Hq / Hkv);
    const float scale = 1.0f / sqrtf(128.0f);
    int64_t qo = (qi * Hq + h) * 128 + lane * 4;
    float q0 = bf16_to_f32(q[qo + 0]), q1 = bf16_to_f32(q[qo + 1]);
    float q2 = bf16_to_f32(q[qo + 2]), q3 = bf16_to_f32(q[qo + 3]);

    float m = -INFINITY, l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int64_t j = 0; j <= qi; ++j) {
        int64_t ko = (j * Hkv + kh) * 128 + lane * 4;
        float dot = q0 * bf16_to_f32(k[ko + 0]) + q1 * bf16_to_f32(k[ko + 1])
                  + q2 * bf16_to_f32(k[ko + 2]) + q3 * bf16_to_f32(k[ko + 3]);
        dot = warp_reduce_sum(dot) * scale;
        float mn = fmaxf(m, dot);
        float alpha = (m == -INFINITY) ? 0.0f : expf(m - mn);
        float p = expf(dot - mn);
        l = l * alpha + p;
        o0 = o0 * alpha + p * bf16_to_f32(v[ko + 0]);
        o1 = o1 * alpha + p * bf16_to_f32(v[ko + 1]);
        o2 = o2 * alpha + p * bf16_to_f32(v[ko + 2]);
        o3 = o3 * alpha + p * bf16_to_f32(v[ko + 3]);
        m = mn;
    }
    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    out[qo + 0] = f32_to_bf16(o0 * inv_l);
    out[qo + 1] = f32_to_bf16(o1 * inv_l);
    out[qo + 2] = f32_to_bf16(o2 * inv_l);
    out[qo + 3] = f32_to_bf16(o3 * inv_l);
}

__global__ void k_add_inplace_bf16(uint16_t *x, const uint16_t *y, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = f32_to_bf16(bf16_to_f32(x[i]) + bf16_to_f32(y[i]));
}

// ---- VAE Decoder kernels ----

template <int TP, int NCH, bool SILU>
__global__ void __launch_bounds__(TP * 32)
k_vae_rmsnorm_2d_1pass_f32(const float *__restrict__ x, const float *__restrict__ gamma,
                           float *__restrict__ out, int64_t HW, float eps) {
    constexpr int C = TP * NCH;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t p = (int64_t)blockIdx.x * 32 + lane;
    float vals[NCH];
    float ss = 0.0f;
    if (p < HW) {
        #pragma unroll
        for (int k = 0; k < NCH; ++k) {
            int64_t c = wid + k * TP;
            float v = x[c * HW + p];
            vals[k] = v;
            ss += v * v;
        }
    }
    __shared__ float sm[TP][32];
    sm[wid][lane] = ss;
    __syncthreads();
    if (p >= HW) return;
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < TP; ++w) tot += sm[w][lane];
    float inv = sqrtf((float)C) / fmaxf(sqrtf(tot), eps);
    #pragma unroll
    for (int k = 0; k < NCH; ++k) {
        int64_t c = wid + k * TP;
        float v = vals[k] * inv * gamma[c];
        out[c * HW + p] = SILU ? silu_f(v) : v;
    }
}

template <int TP, int NCH, bool SILU>
__global__ void __launch_bounds__(TP * 32)
// b and sum_out intentionally allow in-place aliasing (b == sum_out == out in run_res_fused); keep a/gamma/norm_out restricted.
k_vae_add_rmsnorm_2d_1pass_f32(const float *__restrict__ a, const float *b, float *sum_out,
                               const float *__restrict__ gamma, float *__restrict__ norm_out,
                               int64_t HW, float eps) {
    constexpr int C = TP * NCH;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t p = (int64_t)blockIdx.x * 32 + lane;
    float vals[NCH];
    float ss = 0.0f;
    if (p < HW) {
        #pragma unroll
        for (int k = 0; k < NCH; ++k) {
            int64_t c = wid + k * TP;
            int64_t idx = c * HW + p;
            float v = a[idx] + b[idx];
            sum_out[idx] = v;
            vals[k] = v;
            ss += v * v;
        }
    }
    __shared__ float sm[TP][32];
    sm[wid][lane] = ss;
    __syncthreads();
    if (p >= HW) return;
    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < TP; ++w) tot += sm[w][lane];
    float inv = sqrtf((float)C) / fmaxf(sqrtf(tot), eps);
    #pragma unroll
    for (int k = 0; k < NCH; ++k) {
        int64_t c = wid + k * TP;
        float v = vals[k] * inv * gamma[c];
        norm_out[c * HW + p] = SILU ? silu_f(v) : v;
    }
}

// float4-wide 1-pass channel RMSNorm (C=144 TP=4, C=288 TP=8; exact 0-ULP vs scalar 1-pass, 6.06 vs 7.82 ms on s4).
template <int TP, int NCH, bool SILU, bool NT_OUT>
__global__ void __launch_bounds__(TP * 32)
k_vae_rmsnorm_2d_1pass_f4_f32(const float *__restrict__ x, const float *__restrict__ gamma,
                              float *__restrict__ out, int64_t HW4, float eps) {
    constexpr int C = TP * NCH;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t p4 = (int64_t)blockIdx.x * 32 + lane;
    float4 vs[NCH];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *o4 = reinterpret_cast<float4 *>(out);
    if (p4 < HW4) {
        #pragma unroll
        for (int k = 0; k < NCH; ++k) {
            float4 v = x4[(int64_t)(wid + k * TP) * HW4 + p4];
            vs[k] = v;
            ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
        }
    }
    __shared__ float sm[TP][32][4];
    sm[wid][lane][0] = ss0; sm[wid][lane][1] = ss1; sm[wid][lane][2] = ss2; sm[wid][lane][3] = ss3;
    __syncthreads();
    if (p4 >= HW4) return;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < TP; ++w) {
        t0 += sm[w][lane][0]; t1 += sm[w][lane][1]; t2 += sm[w][lane][2]; t3 += sm[w][lane][3];
    }
    const float sc = sqrtf((float)C);
    const float i0 = sc / fmaxf(sqrtf(t0), eps), i1 = sc / fmaxf(sqrtf(t1), eps);
    const float i2 = sc / fmaxf(sqrtf(t2), eps), i3 = sc / fmaxf(sqrtf(t3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    #pragma unroll
    for (int k = 0; k < NCH; ++k) {
        int64_t c = wid + k * TP;
        float g = gamma[c];
        float4 v = vs[k];
        float x0 = v.x * i0 * g, x1 = v.y * i1 * g, x2 = v.z * i2 * g, x3 = v.w * i3 * g;
        float4 o = SILU ? make_float4(silu_f(x0), silu_f(x1), silu_f(x2), silu_f(x3)) : make_float4(x0, x1, x2, x3);
        int64_t idx = c * HW4 + p4;
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(o4 + idx));
        } else {
            o4[idx] = o;
        }
    }
}

template <int TP, int NCH, bool SILU, bool WRITE_SUM, bool NT_OUT>
__global__ void __launch_bounds__(TP * 32)
// b and sum_out intentionally allow in-place aliasing (b == sum_out == out in run_res_fused); keep a/gamma/norm_out restricted.
k_vae_add_rmsnorm_2d_1pass_f4_f32(const float *__restrict__ a, const float *b, float *sum_out,
                                  const float *__restrict__ gamma, float *__restrict__ norm_out,
                                  int64_t HW4, float eps) {
    constexpr int C = TP * NCH;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t p4 = (int64_t)blockIdx.x * 32 + lane;
    float4 vs[NCH];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    float4 *s4 = reinterpret_cast<float4 *>(sum_out);
    float4 *n4 = reinterpret_cast<float4 *>(norm_out);
    if (p4 < HW4) {
        #pragma unroll
        for (int k = 0; k < NCH; ++k) {
            int64_t idx = (int64_t)(wid + k * TP) * HW4 + p4;
            float4 va = a4[idx], vb = b4[idx];
            float4 v = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
            if constexpr (WRITE_SUM) s4[idx] = v;
            vs[k] = v;
            ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
        }
    }
    __shared__ float sm[TP][32][4];
    sm[wid][lane][0] = ss0; sm[wid][lane][1] = ss1; sm[wid][lane][2] = ss2; sm[wid][lane][3] = ss3;
    __syncthreads();
    if (p4 >= HW4) return;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < TP; ++w) {
        t0 += sm[w][lane][0]; t1 += sm[w][lane][1]; t2 += sm[w][lane][2]; t3 += sm[w][lane][3];
    }
    const float sc = sqrtf((float)C);
    const float i0 = sc / fmaxf(sqrtf(t0), eps), i1 = sc / fmaxf(sqrtf(t1), eps);
    const float i2 = sc / fmaxf(sqrtf(t2), eps), i3 = sc / fmaxf(sqrtf(t3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    #pragma unroll
    for (int k = 0; k < NCH; ++k) {
        int64_t c = wid + k * TP;
        float g = gamma[c];
        float4 v = vs[k];
        float x0 = v.x * i0 * g, x1 = v.y * i1 * g, x2 = v.z * i2 * g, x3 = v.w * i3 * g;
        float4 o = SILU ? make_float4(silu_f(x0), silu_f(x1), silu_f(x2), silu_f(x3)) : make_float4(x0, x1, x2, x3);
        int64_t idx = c * HW4 + p4;
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(n4 + idx));
        } else {
            n4[idx] = o;
        }
    }
}

template <bool SILU, bool NT_OUT>
__global__ void __launch_bounds__(256)
k_vae_rmsnorm_2d_2pass_f4_f32(const float *__restrict__ x, const float *__restrict__ gamma,
                              float *__restrict__ out, int64_t C, int64_t HW4, float eps) {
    const int64_t p4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p4 >= HW4) return;
    const float4 *x4 = reinterpret_cast<const float4 *>(x);
    float4 *o4 = reinterpret_cast<float4 *>(out);
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (int64_t c = 0; c < C; ++c) {
        float4 v = x4[c * HW4 + p4];
        ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
    }
    const float sc = sqrtf((float)C);
    const float i0 = sc / fmaxf(sqrtf(ss0), eps), i1 = sc / fmaxf(sqrtf(ss1), eps);
    const float i2 = sc / fmaxf(sqrtf(ss2), eps), i3 = sc / fmaxf(sqrtf(ss3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    for (int64_t c = 0; c < C; ++c) {
        int64_t idx = c * HW4 + p4;
        float4 v = x4[idx];
        float g = gamma[c];
        float x0 = v.x * i0 * g, x1 = v.y * i1 * g, x2 = v.z * i2 * g, x3 = v.w * i3 * g;
        float4 o = SILU ? make_float4(silu_f(x0), silu_f(x1), silu_f(x2), silu_f(x3)) : make_float4(x0, x1, x2, x3);
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(o4 + idx));
        } else {
            o4[idx] = o;
        }
    }
}

// b and sum_out intentionally allow in-place aliasing (b == sum_out); keep a/gamma/norm_out restricted.
template <bool SILU, bool NT_OUT>
__global__ void __launch_bounds__(256)
k_vae_add_rmsnorm_2d_2pass_f4_f32(const float *__restrict__ a, const float *b, float *sum_out,
                                  const float *__restrict__ gamma, float *__restrict__ norm_out,
                                  int64_t C, int64_t HW4, float eps) {
    const int64_t p4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p4 >= HW4) return;
    const float4 *a4 = reinterpret_cast<const float4 *>(a);
    const float4 *b4 = reinterpret_cast<const float4 *>(b);
    float4 *s4 = reinterpret_cast<float4 *>(sum_out);
    float4 *n4 = reinterpret_cast<float4 *>(norm_out);
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (int64_t c = 0; c < C; ++c) {
        int64_t idx = c * HW4 + p4;
        float4 va = a4[idx], vb = b4[idx];
        float4 v = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
        s4[idx] = v;
        ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
    }
    const float sc = sqrtf((float)C);
    const float i0 = sc / fmaxf(sqrtf(ss0), eps), i1 = sc / fmaxf(sqrtf(ss1), eps);
    const float i2 = sc / fmaxf(sqrtf(ss2), eps), i3 = sc / fmaxf(sqrtf(ss3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    for (int64_t c = 0; c < C; ++c) {
        int64_t idx = c * HW4 + p4;
        float4 v = s4[idx];
        float g = gamma[c];
        float x0 = v.x * i0 * g, x1 = v.y * i1 * g, x2 = v.z * i2 * g, x3 = v.w * i3 * g;
        float4 o = SILU ? make_float4(silu_f(x0), silu_f(x1), silu_f(x2), silu_f(x3)) : make_float4(x0, x1, x2, x3);
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(n4 + idx));
        } else {
            n4[idx] = o;
        }
    }
}

__global__ void k_vae_rmsnorm_2d_f32(const float *x, const float *gamma, float *out,
                                     int64_t C, int64_t HW, float eps, bool apply_silu) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    float ss = 0.0f;
    for (int64_t c = 0; c < C; ++c) {
        float v = x[c * HW + p];
        ss += v * v;
    }
    float inv = sqrtf((float)C) / fmaxf(sqrtf(ss), eps);
    for (int64_t c = 0; c < C; ++c) {
        float v = x[c * HW + p] * inv * gamma[c];
        out[c * HW + p] = apply_silu ? silu_f(v) : v;
    }
}

__global__ void k_vae_conv2d_bf16w_f32(const float *x, const uint16_t *w, const float *bias, float *out,
                                       int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                                       int64_t kh, int64_t kw, int64_t pad) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t HW = H * W;
    int64_t total = Cout * HW;
    if (idx >= total) return;
    int64_t co = idx / HW;
    int64_t rem = idx % HW;
    int64_t oh = rem / W;
    int64_t ow = rem % W;

    float acc = bias ? bias[co] : 0.0f;
    int64_t w_co = co * Cin * kh * kw;
    for (int64_t ci = 0; ci < Cin; ++ci) {
        const float *x_ci = x + ci * HW;
        const uint16_t *w_ci = w + w_co + ci * kh * kw;
        for (int64_t fy = 0; fy < kh; ++fy) {
            int64_t ih = oh + fy - pad;
            if ((uint64_t)ih >= (uint64_t)H) continue;
            for (int64_t fx = 0; fx < kw; ++fx) {
                int64_t iw = ow + fx - pad;
                if ((uint64_t)iw >= (uint64_t)W) continue;
                acc += x_ci[ih * W + iw] * bf16_to_f32(w_ci[fy * kw + fx]);
            }
        }
    }
    out[idx] = acc;
}

__global__ void k_vae_upsample2x_f32(const float *x, float *out, int64_t C, int64_t H, int64_t W) {
    int64_t H2 = H * 2, W2 = W * 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = C * H2 * W2;
    if (idx >= total) return;
    int64_t c = idx / (H2 * W2);
    int64_t rem = idx % (H2 * W2);
    int64_t oh = rem / W2, ow = rem % W2;
    out[idx] = x[(c * H + (oh >> 1)) * W + (ow >> 1)];
}

__global__ void k_vae_upsample2x_strip_f32(const float *x, float *out, int64_t C,
                                          int64_t H_src, int64_t y_src0, int64_t H_strip, int64_t W) {
    int64_t H2 = H_strip * 2, W2 = W * 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = C * H2 * W2;
    if (idx >= total) return;
    int64_t c = idx / (H2 * W2);
    int64_t rem = idx % (H2 * W2);
    int64_t oh = rem / W2, ow = rem % W2;
    out[idx] = x[(c * H_src + y_src0 + (oh >> 1)) * W + (ow >> 1)];
}

__global__ void k_vae_upsample2x_f2_f32(const float *__restrict__ x, float *__restrict__ out,
                                        int64_t H_src, int64_t y_src0, int64_t H_strip, int64_t W) {
    int64_t c = blockIdx.z;
    int64_t ih = blockIdx.y;
    int64_t iw = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (iw >= W) return;
    float v = x[(c * H_src + y_src0 + ih) * W + iw];
    float2 v2 = make_float2(v, v);
    int64_t W2 = W * 2;
    int64_t base = (c * (H_strip * 2) + ih * 2) * W2 + iw * 2;
    *reinterpret_cast<float2 *>(out + base) = v2;
    *reinterpret_cast<float2 *>(out + base + W2) = v2;
}

__global__ void k_vae_dup_up2x_add_f4_f32(const float *__restrict__ x, float *__restrict__ out,
                                          int64_t Cin, int64_t Cout, int64_t H_src,
                                          int64_t y_src0, int64_t H_strip, int64_t W, int64_t factor_t) {
    int64_t co = blockIdx.z;
    int64_t oh = blockIdx.y;
    int64_t iw2 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (iw2 >= (W >> 1)) return;
    int64_t fs_h = oh & 1, ih = y_src0 + (oh >> 1);
    int64_t repeats = (Cout * factor_t * 4) / Cin;
    int64_t k0 = ((co * factor_t + (factor_t - 1)) * 2 + fs_h) * 2;
    int64_t ci0 = k0 / repeats, ci1 = (k0 + 1) / repeats;
    int64_t W2 = W * 2;
    float4 *o4 = reinterpret_cast<float4 *>(out + (co * (H_strip * 2) + oh) * W2) + iw2;
    float4 ov = *o4;
    if (ci0 == ci1) {
        float2 s = reinterpret_cast<const float2 *>(x + (ci0 * H_src + ih) * W)[iw2];
        *o4 = make_float4(ov.x + s.x, ov.y + s.x, ov.z + s.y, ov.w + s.y);
    } else {
        float2 s0 = reinterpret_cast<const float2 *>(x + (ci0 * H_src + ih) * W)[iw2];
        float2 s1 = reinterpret_cast<const float2 *>(x + (ci1 * H_src + ih) * W)[iw2];
        *o4 = make_float4(ov.x + s0.x, ov.y + s1.x, ov.z + s0.y, ov.w + s1.y);
    }
}

// Fused DupUp3D shortcut (updates upc in-place) + 1-pass RMSNorm+SiLU (s3up: Cin=576, Cout=288, ft=1 -> repeats=2).
template <int TP, int NCH, bool SILU, bool NT_OUT>
__global__ void __launch_bounds__(TP * 32)
k_vae_dup_up2x_add_rmsnorm_2d_1pass_f4_f32(const float *__restrict__ stage_in, float *__restrict__ upc,
                                           const float *__restrict__ gamma, float *__restrict__ norm_out,
                                           int64_t H_src, int64_t y_src0, int64_t H_strip, int64_t W_src, float eps) {
    constexpr int C = TP * NCH;
    const int64_t H2 = H_strip * 2, W2 = W_src * 2, W2_4 = W2 >> 2, HW4 = H2 * W2_4;
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int64_t p4 = (int64_t)blockIdx.x * 32 + lane;
    const int64_t oh = (p4 < HW4) ? (p4 / W2_4) : 0;
    const int64_t iw2 = (p4 < HW4) ? (p4 - oh * W2_4) : 0;
    const int64_t fs_h = oh & 1, ih = y_src0 + (oh >> 1);
    float4 vs[NCH];
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    float4 *u4 = reinterpret_cast<float4 *>(upc);
    float4 *o4 = reinterpret_cast<float4 *>(norm_out);
    if (p4 < HW4) {
        #pragma unroll
        for (int k = 0; k < NCH; ++k) {
            int64_t co = wid + k * TP;
            int64_t ci = co * 2 + fs_h;
            float2 s = reinterpret_cast<const float2 *>(stage_in + (ci * H_src + ih) * W_src)[iw2];
            int64_t idx = co * HW4 + p4;
            float4 ov = u4[idx];
            float4 v = make_float4(ov.x + s.x, ov.y + s.x, ov.z + s.y, ov.w + s.y);
            u4[idx] = v;
            vs[k] = v;
            ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
        }
    }
    __shared__ float sm[TP][32][4];
    sm[wid][lane][0] = ss0; sm[wid][lane][1] = ss1; sm[wid][lane][2] = ss2; sm[wid][lane][3] = ss3;
    __syncthreads();
    if (p4 >= HW4) return;
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (int w = 0; w < TP; ++w) {
        t0 += sm[w][lane][0]; t1 += sm[w][lane][1]; t2 += sm[w][lane][2]; t3 += sm[w][lane][3];
    }
    const float sc = sqrtf((float)C);
    const float i0 = sc / fmaxf(sqrtf(t0), eps), i1 = sc / fmaxf(sqrtf(t1), eps);
    const float i2 = sc / fmaxf(sqrtf(t2), eps), i3 = sc / fmaxf(sqrtf(t3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    #pragma unroll
    for (int k = 0; k < NCH; ++k) {
        int64_t c = wid + k * TP;
        float g = gamma[c];
        float4 v = vs[k];
        float x0 = v.x * i0 * g, x1 = v.y * i1 * g, x2 = v.z * i2 * g, x3 = v.w * i3 * g;
        float4 o = SILU ? make_float4(silu_f(x0), silu_f(x1), silu_f(x2), silu_f(x3)) : make_float4(x0, x1, x2, x3);
        int64_t idx = c * HW4 + p4;
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(o4 + idx));
        } else {
            o4[idx] = o;
        }
    }
}

// Fused DupUp3D shortcut + exact sequential 2-pass float4 RMSNorm+SiLU (s0up, s1up, s2up; 0-ULP exact).
template <bool NT_OUT>
__global__ void __launch_bounds__(256)
k_vae_dup_up2x_add_rmsnorm_2d_2pass_f4_f32(const float *__restrict__ stage_in, float *__restrict__ upc,
                                           const float *__restrict__ gamma, float *__restrict__ norm_out,
                                           int64_t Cin, int64_t Cout, int64_t H_src, int64_t y_src0,
                                           int64_t H_strip, int64_t W_src, int64_t ft, float eps) {
    const int64_t H2 = H_strip * 2, W2 = W_src * 2, W2_4 = W2 >> 2, HW4 = H2 * W2_4;
    const int64_t p4 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p4 >= HW4) return;
    const int64_t oh = p4 / W2_4, iw2 = p4 - oh * W2_4, fs_h = oh & 1, ih = y_src0 + (oh >> 1);
    const int64_t repeats = (Cout * ft * 4) / Cin;
    float4 *u4 = reinterpret_cast<float4 *>(upc);
    float4 *o4 = reinterpret_cast<float4 *>(norm_out);
    float ss0 = 0.0f, ss1 = 0.0f, ss2 = 0.0f, ss3 = 0.0f;
    for (int64_t co = 0; co < Cout; ++co) {
        int64_t k0 = ((co * ft + (ft - 1)) * 2 + fs_h) * 2;
        int64_t ci0 = k0 / repeats, ci1 = (k0 + 1) / repeats;
        int64_t idx = co * HW4 + p4;
        float4 ov = u4[idx];
        float4 v;
        if (ci0 == ci1) {
            float2 s = reinterpret_cast<const float2 *>(stage_in + (ci0 * H_src + ih) * W_src)[iw2];
            v = make_float4(ov.x + s.x, ov.y + s.x, ov.z + s.y, ov.w + s.y);
        } else {
            float2 s0 = reinterpret_cast<const float2 *>(stage_in + (ci0 * H_src + ih) * W_src)[iw2];
            float2 s1 = reinterpret_cast<const float2 *>(stage_in + (ci1 * H_src + ih) * W_src)[iw2];
            v = make_float4(ov.x + s0.x, ov.y + s1.x, ov.z + s0.y, ov.w + s1.y);
        }
        u4[idx] = v;
        ss0 += v.x * v.x; ss1 += v.y * v.y; ss2 += v.z * v.z; ss3 += v.w * v.w;
    }
    const float sc = sqrtf((float)Cout);
    const float i0 = sc / fmaxf(sqrtf(ss0), eps), i1 = sc / fmaxf(sqrtf(ss1), eps);
    const float i2 = sc / fmaxf(sqrtf(ss2), eps), i3 = sc / fmaxf(sqrtf(ss3), eps);
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    for (int64_t co = 0; co < Cout; ++co) {
        int64_t idx = co * HW4 + p4;
        float4 v = u4[idx];
        float g = gamma[co];
        float4 o = make_float4(silu_f(v.x * i0 * g), silu_f(v.y * i1 * g), silu_f(v.z * i2 * g), silu_f(v.w * i3 * g));
        if constexpr (NT_OUT) {
            qi_u32x4 uv = {__float_as_uint(o.x), __float_as_uint(o.y), __float_as_uint(o.z), __float_as_uint(o.w)};
            __builtin_nontemporal_store(uv, reinterpret_cast<qi_u32x4 *>(o4 + idx));
        } else {
            o4[idx] = o;
        }
    }
}

__global__ void k_vae_dup_up2x_add_f32(const float *x, float *out,
                                       int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                                       int64_t factor_t) {
    int64_t H2 = H * 2, W2 = W * 2;
    int64_t HW2 = H2 * W2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Cout * HW2) return;
    int64_t co = idx / HW2;
    int64_t rem = idx % HW2;
    int64_t oh = rem / W2, ow = rem % W2;
    int64_t fs_h = oh & 1, fs_w = ow & 1;
    int64_t ih = oh >> 1, iw = ow >> 1;
    int64_t repeats = (Cout * factor_t * 4) / Cin;
    int64_t k = ((co * factor_t + (factor_t - 1)) * 2 + fs_h) * 2 + fs_w;
    int64_t ci = k / repeats;
    out[idx] += x[(ci * H + ih) * W + iw];
}

__global__ void k_vae_dup_up2x_add_strip_f32(const float *x, float *out,
                                             int64_t Cin, int64_t Cout, int64_t H_src,
                                             int64_t y_src0, int64_t H_strip, int64_t W,
                                             int64_t factor_t) {
    int64_t H2 = H_strip * 2, W2 = W * 2;
    int64_t HW2 = H2 * W2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Cout * HW2) return;
    int64_t co = idx / HW2;
    int64_t rem = idx % HW2;
    int64_t oh = rem / W2, ow = rem % W2;
    int64_t fs_h = oh & 1, fs_w = ow & 1;
    int64_t ih = y_src0 + (oh >> 1), iw = ow >> 1;
    int64_t repeats = (Cout * factor_t * 4) / Cin;
    int64_t k = ((co * factor_t + (factor_t - 1)) * 2 + fs_h) * 2 + fs_w;
    int64_t ci = k / repeats;
    out[idx] += x[(ci * H_src + ih) * W + iw];
}

// Callers alias out with either a or b for in-place residual adds; do not mark __restrict__.
__global__ void k_vae_add_f32(const float *a, const float *b, float *out, int64_t n) {
    int64_t i4 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i4 + 4 <= n) {
        float4 va = *reinterpret_cast<const float4 *>(a + i4);
        float4 vb = *reinterpret_cast<const float4 *>(b + i4);
        *reinterpret_cast<float4 *>(out + i4) = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else {
        for (int64_t i = i4; i < n; ++i) out[i] = a[i] + b[i];
    }
}

__global__ void k_vae_mid_attn_f32(const float *qkv, float *out, int64_t C, int64_t HW) {
    int64_t qi = blockIdx.x;
    if (qi >= HW) return;
    const float *Q = qkv;
    const float *K = qkv + C * HW;
    const float *V = qkv + 2 * C * HW;
    float scale = 1.0f / sqrtf((float)C);
    float m = -INFINITY, l = 0.0f;
    // Two-pass softmax for exact precision over any C
    for (int64_t j = 0; j < HW; ++j) {
        float dot = 0.0f;
        for (int64_t c = threadIdx.x; c < C; c += blockDim.x) dot += Q[c * HW + qi] * K[c * HW + j];
        __shared__ float smem[8];
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        dot = warp_reduce_sum(dot);
        if (lane == 0) smem[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) smem[0] = tot * scale;
        }
        __syncthreads();
        float s = smem[0];
        __syncthreads();
        float mn = fmaxf(m, s);
        l = l * ((m == -INFINITY) ? 0.0f : expf(m - mn)) + expf(s - mn);
        m = mn;
    }
    for (int64_t c = threadIdx.x; c < C; c += blockDim.x) out[c * HW + qi] = 0.0f;
    for (int64_t j = 0; j < HW; ++j) {
        float dot = 0.0f;
        for (int64_t c = threadIdx.x; c < C; c += blockDim.x) dot += Q[c * HW + qi] * K[c * HW + j];
        __shared__ float smem[8];
        int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        dot = warp_reduce_sum(dot);
        if (lane == 0) smem[wid] = dot;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) smem[0] = expf(tot * scale - m) / l;
        }
        __syncthreads();
        float p = smem[0];
        __syncthreads();
        for (int64_t c = threadIdx.x; c < C; c += blockDim.x) out[c * HW + qi] += p * V[c * HW + j];
    }
}

__global__ void k_qi_pack_q_head_bf16(const uint16_t *__restrict__ q, uint16_t *__restrict__ qh,
                                      int64_t N, int64_t H, int64_t h) {
    // 16 uint4s (128 bf16) per row -> coalesced 128-bit transactions
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = N * 16;
    if (idx >= tot) return;
    int64_t t = idx >> 4, c = idx & 15;
    reinterpret_cast<uint4 *>(qh)[idx] = reinterpret_cast<const uint4 *>(q + (t * H + h) * 128)[c];
}

__global__ void __launch_bounds__(128)
k_qi_pack_kv_head_pad_bf16(const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                           const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                           uint16_t *__restrict__ kh, uint16_t *__restrict__ vth,
                           int64_t P, int64_t I, int64_t KV_pad, int64_t H, int64_t h,
                           bool prefix_cached) {
    // Tile: 32 keys (blockIdx.y) x 32 dims (blockIdx.x). KV_pad % 64 == 0, D=128.
    // K is written straight out coalesced (uint4). V is transposed through +16 B padded LDS (0 bank conflicts)
    // and written coalesced (uint4) along the KV_pad axis.
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[32][32 + 8];
    const int tid = (int)threadIdx.x;      // 0..127
    const int64_t j_blk = (int64_t)blockIdx.y * 32;
    const int64_t d_blk = (int64_t)blockIdx.x * 32;
    const int j_in = tid >> 2;             // 0..31
    const int c_in = tid & 3;              // 0..3 (8 bf16 per uint4 -> 32 dims)
    const int64_t j = j_blk + j_in;
    const int64_t d = d_blk + c_in * 8;

    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (prefix_cached) {
        if (j < P) {
            kv = *reinterpret_cast<const uint4 *>(ck + (j * H + h) * 128 + d);
            vv = *reinterpret_cast<const uint4 *>(cv + (j * H + h) * 128 + d);
        } else if (j < P + I) {
            int64_t ij = j - P;
            kv = *reinterpret_cast<const uint4 *>(k + (ij * H + h) * 128 + d);
            vv = *reinterpret_cast<const uint4 *>(v + (ij * H + h) * 128 + d);
        }
    } else if (j < P + I) {
        kv = *reinterpret_cast<const uint4 *>(k + (j * H + h) * 128 + d);
        vv = *reinterpret_cast<const uint4 *>(v + (j * H + h) * 128 + d);
    }
    *reinterpret_cast<uint4 *>(kh + j * 128 + d) = kv;
    const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
    #pragma unroll
    for (int e = 0; e < 8; ++e) vt_lds[c_in * 8 + e][j_in] = vb[e];
    __syncthreads();

    const int d_out = tid >> 2;            // 0..31
    const int j_out = (tid & 3) * 8;       // 0, 8, 16, 24
    *reinterpret_cast<uint4 *>(vth + (d_blk + d_out) * KV_pad + j_blk + j_out) =
        *reinterpret_cast<const uint4 *>(&vt_lds[d_out][j_out]);
}

// Fast 1-pass exact softmax (reads s[] once, preserves fmaf(s, scale, -mx) for 0-ULP vs 3-pass fallback).
__global__ void __launch_bounds__(256)
k_qi_softmax_mask_1pass_bf16x2(const float *__restrict__ s, uint16_t *__restrict__ p_hi, uint16_t *__restrict__ p_lo,
                               int64_t m0, int64_t ms, int64_t P, int64_t KV_valid, int64_t KV_pad,
                               bool prefix_cached, float scale) {
    int64_t r = blockIdx.x;
    if (r >= ms) return;
    int64_t qi = m0 + r;
    int64_t lim = (!prefix_cached && qi < P) ? (qi + 1) : KV_valid;
    int64_t off = r * KV_pad;
    constexpr int kMaxPerThr = 20;  // 20 * 256 = 5120 >= max KV_pad (4608)
    float sv[kMaxPerThr];
    float ev[kMaxPerThr];

    __shared__ float smem[8];
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    float mx = -INFINITY;
    int cnt = 0;
    for (int64_t j = tid; j < lim; j += 256) {
        float sr = s[off + j];
        sv[cnt++] = sr;
        mx = fmaxf(mx, sr * scale);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor(t, o, 32));
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int k = 0; k < cnt; ++k) {
        float e = expf(fmaf(sv[k], scale, -mx));
        ev[k] = e;
        sum += e;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    int k = 0;
    for (int64_t j = tid; j < KV_pad; j += 256) {
        if (j < lim) {
            float p = ev[k++] * inv;
            uint16_t hi = f32_to_bf16(p);
            uint16_t lo = f32_to_bf16(p - bf16_to_f32(hi));
            p_hi[off + j] = hi;
            p_lo[off + j] = lo;
        } else {
            p_hi[off + j] = 0;
            p_lo[off + j] = 0;
        }
    }
}

__global__ void k_qi_softmax_mask_bf16x2(const float *s, uint16_t *p_hi, uint16_t *p_lo,
                                         int64_t m0, int64_t ms, int64_t P, int64_t KV_valid, int64_t KV_pad,
                                         bool prefix_cached, float scale) {
    int64_t r = blockIdx.x;
    if (r >= ms) return;
    int64_t qi = m0 + r;
    int64_t lim = (!prefix_cached && qi < P) ? (qi + 1) : KV_valid;
    int64_t off = r * KV_pad;
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float mx = -INFINITY;
    for (int64_t j = threadIdx.x; j < lim; j += blockDim.x) mx = fmaxf(mx, s[off + j] * scale);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor(mx, o, 32));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) t = fmaxf(t, __shfl_xor(t, o, 32));
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int64_t j = threadIdx.x; j < lim; j += blockDim.x) sum += expf(s[off + j] * scale - mx);
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = (t > 0.0f) ? (1.0f / t) : 0.0f;
    }
    __syncthreads();
    float inv = smem[0];
    for (int64_t j = threadIdx.x; j < KV_pad; j += blockDim.x) {
        if (j < lim) {
            float p = expf(s[off + j] * scale - mx) * inv;
            uint16_t hi = f32_to_bf16(p);
            uint16_t lo = f32_to_bf16(p - bf16_to_f32(hi));
            p_hi[off + j] = hi;
            p_lo[off + j] = lo;
        } else {
            p_hi[off + j] = 0;
            p_lo[off + j] = 0;
        }
    }
}

__global__ void k_qi_unpack_o_sum2_bf16(const float *__restrict__ oh, const float *__restrict__ ol,
                                        uint16_t *__restrict__ out,
                                        int64_t m0, int64_t ms, int64_t H, int64_t h) {
    // 16 chunks of 8 elements per row (128 dims) -> coalesced uint4 writes
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = ms * 16;
    if (idx >= tot) return;
    int64_t r = idx >> 4, c = idx & 15;
    int64_t base = idx * 8;
    const float4 h0 = reinterpret_cast<const float4 *>(oh + base)[0];
    const float4 h1 = reinterpret_cast<const float4 *>(oh + base)[1];
    const float4 l0 = reinterpret_cast<const float4 *>(ol + base)[0];
    const float4 l1 = reinterpret_cast<const float4 *>(ol + base)[1];
    uint16_t b[8];
    b[0] = f32_to_bf16(h0.x + l0.x); b[1] = f32_to_bf16(h0.y + l0.y);
    b[2] = f32_to_bf16(h0.z + l0.z); b[3] = f32_to_bf16(h0.w + l0.w);
    b[4] = f32_to_bf16(h1.x + l1.x); b[5] = f32_to_bf16(h1.y + l1.y);
    b[6] = f32_to_bf16(h1.z + l1.z); b[7] = f32_to_bf16(h1.w + l1.w);
    reinterpret_cast<uint4 *>(out + ((m0 + r) * H + h) * 128)[c] = *reinterpret_cast<const uint4 *>(b);
}

// ---- Fused Q8_G64 Panel16 Dual-W Gate/Up -> SwiGLU -> Packed F16 (0-ULP vs opt3/opt4, VGPR=191, 0 spills) ----
__device__ __forceinline__ uint32_t qi_bf16_pair_to_f16x2(uint32_t bf16_pair) {
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__uint_as_float(bf16_pair << 16),
                                                                   __uint_as_float(bf16_pair & 0xffff0000u)));
}

template <bool P16, bool NT_CODES = false>
__global__ void __launch_bounds__(256)
k_qi_expand_single_q8_g64(const uint8_t *__restrict__ codes, const uint16_t *__restrict__ scale,
                          const uint16_t *__restrict__ minv, uint16_t *__restrict__ out_f16,
                          int64_t n0, int64_t N_strip, int64_t N_full, int64_t K) {
    const int64_t KT32 = K >> 5, KT16 = K >> 4, np_s = N_strip >> 4;
    const int64_t total_rows = np_s * KT32 * 16;
    const int64_t tid = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (tid >= total_rows) return;
    const int64_t rr = tid & 15, t = tid >> 4, c = t % KT32, p_local = t / KT32;
    const int64_t p = (n0 >> 4) + p_local;
    if (p * 16 >= N_full) return;
    uint4 q0, q1;
    int64_t at;
    using qi_u32x4 = uint32_t __attribute__((ext_vector_type(4)));
    auto load_q = [](const void *ptr) -> uint4 {
        if constexpr (NT_CODES) {
            qi_u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const qi_u32x4 *>(ptr));
            return make_uint4(v[0], v[1], v[2], v[3]);
        } else {
            return *reinterpret_cast<const uint4 *>(ptr);
        }
    };
    if constexpr (P16) {
        const uint8_t *tp0 = codes + (p * KT16 + (c << 1)) * 256;
        q0 = load_q(tp0 + rr * 16);
        q1 = load_q(tp0 + 256 + rr * 16);
        at = (p * (K / 64) + (c * 32) / 64) * 16 + rr;
    } else {
        const int64_t raw_row = p * 16 + rr;
        const int64_t n_row = raw_row < N_full ? raw_row : (N_full - 1);
        const uint8_t *rp = codes + n_row * K;
        q0 = load_q(rp + c * 32);
        q1 = load_q(rp + c * 32 + 16);
        at = n_row * (K / 64) + (c * 32) / 64;
    }
    const wmma_f16x2 sc = wmma_bf16_bits_to_f16x2(scale[at]);
    const wmma_f16x2 mn = wmma_bf16_bits_to_f16x2(minv[at]);
    uint32_t d0[8], d1[8];
    wmma_q8_word_to_f16(q0.x, sc, mn, d0);     wmma_q8_word_to_f16(q0.y, sc, mn, d0 + 2);
    wmma_q8_word_to_f16(q0.z, sc, mn, d0 + 4); wmma_q8_word_to_f16(q0.w, sc, mn, d0 + 6);
    wmma_q8_word_to_f16(q1.x, sc, mn, d1);     wmma_q8_word_to_f16(q1.y, sc, mn, d1 + 2);
    wmma_q8_word_to_f16(q1.z, sc, mn, d1 + 4); wmma_q8_word_to_f16(q1.w, sc, mn, d1 + 6);
    uint4 *dst0 = reinterpret_cast<uint4 *>(out_f16 + (((c << 1) * np_s + p_local) * 256)) + rr * 2;
    dst0[0] = make_uint4(d0[0], d0[1], d0[2], d0[3]);
    dst0[1] = make_uint4(d0[4], d0[5], d0[6], d0[7]);
    uint4 *dst1 = reinterpret_cast<uint4 *>(out_f16 + ((((c << 1) + 1) * np_s + p_local) * 256)) + rr * 2;
    dst1[0] = make_uint4(d1[0], d1[1], d1[2], d1[3]);
    dst1[1] = make_uint4(d1[4], d1[5], d1[6], d1[7]);
}

// Fused 4x4 FP16 WMMA + per-head RMSNorm(128) + 3-axis RoPE epilogue (BN=128 = 1 complete head!).
// Requires single strip covering all N (N % 128 == 0). Never early-returns a subset of waves before __syncthreads.
// Uses SW_MODE=1 transposed grid (blockIdx.x=M, blockIdx.y=N) for higher MALL reuse (-27 ms across Q/K/V/O).
// SW_MODE=0 (blockIdx.x=N, blockIdx.y=M) beat SW_MODE=1 on to_q/to_k in opt12 microbench (-24 ms across 512 calls).
template <bool FullM, bool HKVD = false>
__global__ void __launch_bounds__(128, 2)
k_qi_wmma_4x4_norm_rope_3axis(const uint16_t *__restrict__ xp, const uint16_t *__restrict__ wb,
                              const float *__restrict__ norm_w, const float *__restrict__ pos3,
                              const float *__restrict__ freqs64,
                              const float *__restrict__ p_cs, const float *__restrict__ hw_cs,
                              int64_t rope_lh, int64_t rope_lw,
                              uint16_t *__restrict__ out, uint16_t *__restrict__ cache_out,
                              int64_t M, int64_t R_pad, int64_t N, int64_t K,
                              int64_t prefix_len, float eps) {
    const int64_t bx = (int64_t)blockIdx.x, by = (int64_t)blockIdx.y;
    if (by * 128 >= M) return;
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int wm = wave >> 1, wn = wave & 1;
    const int64_t m0 = by * 128 + (int64_t)wm * 64;
    const int64_t n_tile_w = bx * 8 + wn * 4;
    const int64_t ns_tiles = N >> 4, K16 = K >> 4;
    wmma_f32x8 acc[4][4] = {};
    if (m0 < M) {
        const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
#if defined(__gfx1151__)
        wmma_f16_4x4_packed_kloop_3bank(
            xp + (m0 + (lane & 15)) * 16, wb + (n_tile_w * 16 + (lane & 15)) * 16,
            (uint64_t)R_pad * 32, (uint64_t)ns_tiles * 512, K16, acc, live_r);
#else
        (void)live_r; (void)ns_tiles; (void)K16;
#endif
    }

    auto pick_acc = [&](int r, int c) -> wmma_f32x8 {
        int t = (c << 2) | r;
        switch (t) {
            case 0: return acc[0][0]; case 1: return acc[1][0]; case 2: return acc[2][0]; case 3: return acc[3][0];
            case 4: return acc[0][1]; case 5: return acc[1][1]; case 6: return acc[2][1]; case 7: return acc[3][1];
            case 8: return acc[0][2]; case 9: return acc[1][2]; case 10: return acc[2][2]; case 11: return acc[3][2];
            case 12: return acc[0][3]; case 13: return acc[1][3]; case 14: return acc[2][3]; default: return acc[3][3];
        }
    };

    __shared__ __attribute__((aligned(16))) uint16_t out_lds[2][16][136];
    const int col_c = lane & 15;
    const int base = lane * 4;
    const float w0 = norm_w[base + 0], w1 = norm_w[base + 1], w2 = norm_w[base + 2], w3 = norm_w[base + 3];
    const float fq0 = freqs64[lane * 2 + 0], fq1 = freqs64[lane * 2 + 1];
    const int p_idx0 = lane * 2 + 0, p_idx1 = lane * 2 + 1;
    const int ax0 = (p_idx0 < 8) ? 0 : ((p_idx0 < 36) ? 1 : 2);
    const int ax1 = (p_idx1 < 8) ? 0 : ((p_idx1 < 36) ? 1 : 2);
    const int64_t h_off = bx * 128 + base;

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int64_t m_base = m0 + r * 16;
        if (m_base < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                wmma_f32x8 cur = pick_acc(r, c);
                int col_lds = wn * 64 + c * 16 + col_c;
                #pragma unroll
                for (int v = 0; v < 8; ++v)
                    out_lds[wm][wmma_c_row(v)][col_lds] = f32_to_bf16(cur[v]);
            }
        }
        __syncthreads();
        if (m_base < M) {
            #pragma unroll 1
            for (int rr = 0; rr < 8; ++rr) {
                int lr = wn * 8 + rr;
                int64_t gm = m_base + lr;
                if (gm < M) {
                    uint2 u = *reinterpret_cast<const uint2 *>(&out_lds[wm][lr][base]);
                    const uint16_t *ub = reinterpret_cast<const uint16_t *>(&u);
                    float x0 = bf16_to_f32(ub[0]), x1 = bf16_to_f32(ub[1]);
                    float x2 = bf16_to_f32(ub[2]), x3 = bf16_to_f32(ub[3]);
                    float ss = warp_reduce_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
                    float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
                    x0 = x0 * inv * w0; x1 = x1 * inv * w1;
                    x2 = x2 * inv * w2; x3 = x3 * inv * w3;
                    float c0, s0, c1, s1;
                    if (hw_cs) {
                        float4 cs4;
                        if (gm < prefix_len) {
                            cs4 = *reinterpret_cast<const float4 *>(p_cs + (gm * 64 + p_idx0) * 2);
                        } else {
                            const int64_t ig = gm - prefix_len;
                            const int64_t gy = (rope_lw == 64) ? (ig >> 6) : (ig / rope_lw);
                            const int64_t gx = (rope_lw == 64) ? (ig & 63) : (ig - gy * rope_lw);
                            const int64_t ho = (ax0 == 0) ? p_idx0
                                             : (ax0 == 1) ? (8 + gy * 28 + (p_idx0 - 8))
                                                          : (8 + rope_lh * 28 + gx * 28 + (p_idx0 - 36));
                            cs4 = *reinterpret_cast<const float4 *>(hw_cs + ho * 2);
                        }
                        c0 = cs4.x; s0 = cs4.y; c1 = cs4.z; s1 = cs4.w;
                    } else {
                        float p0 = pos3[gm * 3 + ax0];
                        float p1 = pos3[gm * 3 + ax1];
                        float ang0 = p0 * fq0, ang1 = p1 * fq1;
                        c0 = cosf(ang0); s0 = sinf(ang0);
                        c1 = cosf(ang1); s1 = sinf(ang1);
                    }
                    uint16_t ob[4] = {
                        f32_to_bf16(x0 * c0 - x1 * s0), f32_to_bf16(x0 * s0 + x1 * c0),
                        f32_to_bf16(x2 * c1 - x3 * s1), f32_to_bf16(x2 * s1 + x3 * c1),
                    };
                    uint2 ov = *reinterpret_cast<const uint2 *>(ob);
                    if constexpr (HKVD) {
                        *reinterpret_cast<uint2 *>(out + (bx * M + gm) * 128 + base) = ov;
                        if (cache_out && gm < prefix_len) {
                            *reinterpret_cast<uint2 *>(cache_out + (bx * prefix_len + gm) * 128 + base) = ov;
                        }
                    } else {
                        *reinterpret_cast<uint2 *>(out + gm * N + h_off) = ov;
                        if (cache_out && gm < prefix_len) {
                            *reinterpret_cast<uint2 *>(cache_out + gm * N + h_off) = ov;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Fused 4x4 FP16 WMMA storing contiguous [H, M, 128] heads (plus optional [H, P, 128] cache_v mirror).
template <bool FullM>
__global__ void __launch_bounds__(128, 2)
k_qi_wmma_4x4_store_hkvd(const uint16_t *__restrict__ xp, const uint16_t *__restrict__ wb,
                         uint16_t *__restrict__ out, uint16_t *__restrict__ cache_out,
                         int64_t M, int64_t R_pad, int64_t N, int64_t K, int64_t prefix_len) {
    const int64_t bx = (int64_t)blockIdx.y, by = (int64_t)blockIdx.x;
    if (by * 128 >= M) return;
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int wm = wave >> 1, wn = wave & 1;
    const int64_t m0 = by * 128 + (int64_t)wm * 64;
    const int64_t n_tile_w = bx * 8 + wn * 4;
    const int64_t ns_tiles = N >> 4, K16 = K >> 4;
    wmma_f32x8 acc[4][4] = {};
    if (m0 < M) {
        const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
#if defined(__gfx1151__)
        wmma_f16_4x4_packed_kloop_3bank(
            xp + (m0 + (lane & 15)) * 16, wb + (n_tile_w * 16 + (lane & 15)) * 16,
            (uint64_t)R_pad * 32, (uint64_t)ns_tiles * 512, K16, acc, live_r);
#else
        (void)live_r; (void)ns_tiles; (void)K16;
#endif
    }
    auto pick_acc = [&](int r, int c) -> wmma_f32x8 {
        int t = (c << 2) | r;
        switch (t) {
            case 0: return acc[0][0]; case 1: return acc[1][0]; case 2: return acc[2][0]; case 3: return acc[3][0];
            case 4: return acc[0][1]; case 5: return acc[1][1]; case 6: return acc[2][1]; case 7: return acc[3][1];
            case 8: return acc[0][2]; case 9: return acc[1][2]; case 10: return acc[2][2]; case 11: return acc[3][2];
            case 12: return acc[0][3]; case 13: return acc[1][3]; case 14: return acc[2][3]; default: return acc[3][3];
        }
    };
    __shared__ __attribute__((aligned(16))) uint16_t out_lds[2][16][136];
    const int col_c = lane & 15;
    const int row_half = lane >> 4;
    const int col8 = (lane & 15) * 8;
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        const int64_t m_base = m0 + r * 16;
        if (m_base < M) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                wmma_f32x8 cur = pick_acc(r, c);
                int col_lds = wn * 64 + c * 16 + col_c;
                #pragma unroll
                for (int v = 0; v < 8; ++v)
                    out_lds[wm][wmma_c_row(v)][col_lds] = f32_to_bf16(cur[v]);
            }
        }
        __syncthreads();
        if (m_base < M) {
            #pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                int lr = wn * 8 + rr * 2 + row_half;
                int64_t gm = m_base + lr;
                if (gm < M) {
                    uint4 ov = *reinterpret_cast<const uint4 *>(&out_lds[wm][lr][col8]);
                    *reinterpret_cast<uint4 *>(out + (bx * M + gm) * 128 + col8) = ov;
                    if (cache_out && gm < prefix_len) {
                        *reinterpret_cast<uint4 *>(cache_out + (bx * prefix_len + gm) * 128 + col8) = ov;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Fused 4x4 FP16 WMMA + in-place gated residual: x[m,n] = bf16(x[m,n] + gate[m,n] * bf16(acc)).
template <int SW_MODE, int SW_COLS, bool FullM>
__global__ void __launch_bounds__(128, 2)
k_qi_wmma_4x4_gated_res(const uint16_t *__restrict__ xp, const uint16_t *__restrict__ wb,
                        uint16_t *__restrict__ x_inout, const float *__restrict__ gate_p,
                        const float *__restrict__ gate_i,
                        int64_t M, int64_t R_pad, int64_t N_full, int64_t n0_strip,
                        int64_t Ns, int64_t K, int64_t prefix_len) {
    int64_t bx = (int64_t)blockIdx.x, by = (int64_t)blockIdx.y;
    if constexpr (SW_MODE == 1) {
        int64_t tmp = bx; bx = by; by = tmp;
    } else if constexpr (SW_MODE == 2 && SW_COLS > 0) {
        const int64_t gx = (int64_t)gridDim.x, gy = (int64_t)gridDim.y;
        const int64_t pid = by * gx + bx, gs = gx * SW_COLS;
        const int64_t gid = pid / gs, fr = gid * SW_COLS;
        const int64_t rw = (gy - fr < SW_COLS) ? (gy - fr) : SW_COLS;
        const int64_t rem = pid - gid * gs;
        bx = rem / rw; by = fr + (rem - bx * rw);
    }
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int wm = wave >> 1, wn = wave & 1;
    const int64_t m0 = by * 128 + (int64_t)wm * 64;
    const int64_t n_tile_w = bx * 8 + wn * 4;
    const int64_t nw0 = n0_strip + n_tile_w * 16;
    if (m0 >= M || nw0 >= N_full) return;

    const int64_t ns_tiles = Ns >> 4, K16 = K >> 4;
    wmma_f32x8 acc[4][4] = {};
    const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
#if defined(__gfx1151__)
    wmma_f16_4x4_packed_kloop_3bank(
        xp + (m0 + (lane & 15)) * 16, wb + (n_tile_w * 16 + (lane & 15)) * 16,
        (uint64_t)R_pad * 32, (uint64_t)ns_tiles * 512, K16, acc, live_r);
#else
    (void)live_r; (void)ns_tiles; (void)K16;
#endif

    auto pick_acc = [&](int t) -> wmma_f32x8 {
        switch (t) {
            case 0: return acc[0][0]; case 1: return acc[1][0]; case 2: return acc[2][0]; case 3: return acc[3][0];
            case 4: return acc[0][1]; case 5: return acc[1][1]; case 6: return acc[2][1]; case 7: return acc[3][1];
            case 8: return acc[0][2]; case 9: return acc[1][2]; case 10: return acc[2][2]; case 11: return acc[3][2];
            case 12: return acc[0][3]; case 13: return acc[1][3]; case 14: return acc[2][3]; default: return acc[3][3];
        }
    };

    __shared__ __attribute__((aligned(16))) uint16_t out_lds[4][16][72];
    const int col_c = lane & 15;
    const int rw_lane = lane >> 3;        // 0..3 (4 rows per iter)
    const int rc_lane = (lane & 7) * 8;   // 0,8..56 (8 lanes x 16 B = 128 B contiguous cache line!)
    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        if (!FullM && m0 + r * 16 >= M) continue;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (nw0 + c * 16 >= N_full) break;
            const wmma_f32x8 cur = pick_acc(c * 4 + r);
            #pragma unroll
            for (int v = 0; v < 8; ++v)
                out_lds[wave][wmma_c_row(v)][c * 16 + col_c] = f32_to_bf16(cur[v]);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const int64_t gn = nw0 + rc_lane;
        if (gn < N_full) {
            #pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                const int lr = rr * 4 + rw_lane;
                const int64_t gm = m0 + r * 16 + lr;
                if (gm < M) {
                    const float *gp = (gm < prefix_len) ? gate_p : gate_i;
                    uint4 uy = *reinterpret_cast<const uint4 *>(&out_lds[wave][lr][rc_lane]);
                    uint4 ux = *reinterpret_cast<const uint4 *>(x_inout + gm * N_full + gn);
                    float4 g0 = *reinterpret_cast<const float4 *>(gp + gn);
                    float4 g1 = *reinterpret_cast<const float4 *>(gp + gn + 4);
                    const uint16_t *yb = reinterpret_cast<const uint16_t *>(&uy);
                    const uint16_t *xb = reinterpret_cast<const uint16_t *>(&ux);
                    const float gv[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
                    uint16_t ob[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) ob[e] = f32_to_bf16(bf16_to_f32(xb[e]) + gv[e] * bf16_to_f32(yb[e]));
                    *reinterpret_cast<uint4 *>(x_inout + gm * N_full + gn) = *reinterpret_cast<const uint4 *>(ob);
                }
            }
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
}

// Single-read LayerNorm(no affine)*(1+scale) + F16 x_packed [KB][R_pad][16] (D=4096).
__global__ void __launch_bounds__(256)
k_modnorm_pack_f16_d4096(const uint16_t *__restrict__ x,
                         const float *__restrict__ scale_p, const float *__restrict__ scale_i,
                         uint16_t *__restrict__ x_packed, int64_t M, int64_t R_pad,
                         int64_t prefix_len, float eps) {
    constexpr int D = 4096;
    const int64_t r = blockIdx.x;
    const int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (r >= M) {
        uint4 *dst = reinterpret_cast<uint4 *>(x_packed + ((int64_t)tid * R_pad + r) * 16);
        dst[0] = make_uint4(0, 0, 0, 0);
        dst[1] = make_uint4(0, 0, 0, 0);
        return;
    }
    const float *sc = (r < prefix_len) ? scale_p : scale_i;
    const int base = tid * 16;
    uint4 ux0 = *reinterpret_cast<const uint4 *>(x + r * D + base);
    uint4 ux1 = *reinterpret_cast<const uint4 *>(x + r * D + base + 8);
    const uint16_t *xa = reinterpret_cast<const uint16_t *>(&ux0);
    const uint16_t *xb = reinterpret_cast<const uint16_t *>(&ux1);
    float vals[16], sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { vals[i] = bf16_to_f32(xa[i]); sum += vals[i]; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) { vals[8 + i] = bf16_to_f32(xb[i]); sum += vals[8 + i]; }

    __shared__ float smem[8];
    __shared__ float sm_mean;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sm_mean = tot / (float)D;
    }
    __syncthreads();
    const float mean = sm_mean;

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float d = vals[i] - mean; vals[i] = d; ss += d * d; }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float4 sf0 = *reinterpret_cast<const float4 *>(sc + base);
    float4 sf1 = *reinterpret_cast<const float4 *>(sc + base + 4);
    float4 sf2 = *reinterpret_cast<const float4 *>(sc + base + 8);
    float4 sf3 = *reinterpret_cast<const float4 *>(sc + base + 12);
    float sv[16] = {sf0.x,sf0.y,sf0.z,sf0.w, sf1.x,sf1.y,sf1.z,sf1.w,
                    sf2.x,sf2.y,sf2.z,sf2.w, sf3.x,sf3.y,sf3.z,sf3.w};
    uint32_t pk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint16_t b0 = f32_to_bf16(vals[2 * i] * inv * (1.0f + sv[2 * i]));
        uint16_t b1 = f32_to_bf16(vals[2 * i + 1] * inv * (1.0f + sv[2 * i + 1]));
        uint32_t bp = (uint32_t)b0 | ((uint32_t)b1 << 16);
        pk[i] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__uint_as_float(bp << 16),
                                                                        __uint_as_float(bp & 0xffff0000u)));
    }
    uint4 *dst = reinterpret_cast<uint4 *>(x_packed + ((int64_t)tid * R_pad + r) * 16);
    dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
}

template <bool P16>
__global__ void __launch_bounds__(256)
k_qi_expand_gu_q8_g64(const uint8_t *__restrict__ g_codes, const uint16_t *__restrict__ g_scale,
                      const uint16_t *__restrict__ g_minv,
                      const uint8_t *__restrict__ u_codes, const uint16_t *__restrict__ u_scale,
                      const uint16_t *__restrict__ u_minv,
                      uint16_t *__restrict__ out_f16,
                      int64_t n0, int64_t N_strip, int64_t N_full, int64_t K) {
    const int64_t KT32 = K >> 5, KT16 = K >> 4;
    const int64_t np_s_tot = (2 * N_strip) >> 4;
    const int64_t total_rows = np_s_tot * KT32 * 16;
    const int64_t tid = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (tid >= total_rows) return;
    const int64_t rr = tid & 15, t = tid >> 4, c = t % KT32, p_inter = t / KT32;
    const int64_t grp = p_inter >> 2, sub = p_inter & 3;
    const bool is_up = (sub >= 2);
    const int64_t p_local = grp * 2 + (sub & 1);
    const int64_t p = (n0 >> 4) + p_local;
    if (p * 16 >= N_full) return;

    const uint8_t *codes = is_up ? u_codes : g_codes;
    const uint16_t *scale = is_up ? u_scale : g_scale;
    const uint16_t *minv = is_up ? u_minv : g_minv;
    uint4 q0, q1;
    int64_t at;
    if constexpr (P16) {
        const uint8_t *tp0 = codes + (p * KT16 + (c << 1)) * 256;
        q0 = reinterpret_cast<const uint4 *>(tp0)[rr];
        q1 = reinterpret_cast<const uint4 *>(tp0 + 256)[rr];
        at = (p * (K / 64) + (c * 32) / 64) * 16 + rr;
    } else {
        const int64_t raw_row = p * 16 + rr;
        const int64_t n_row = raw_row < N_full ? raw_row : (N_full - 1);
        const uint8_t *rp = codes + n_row * K;
        q0 = *reinterpret_cast<const uint4 *>(rp + c * 32);
        q1 = *reinterpret_cast<const uint4 *>(rp + c * 32 + 16);
        at = n_row * (K / 64) + (c * 32) / 64;
    }
    const wmma_f16x2 sc = wmma_bf16_bits_to_f16x2(scale[at]);
    const wmma_f16x2 mn = wmma_bf16_bits_to_f16x2(minv[at]);
    uint32_t d0[8], d1[8];
    wmma_q8_word_to_f16(q0.x, sc, mn, d0);     wmma_q8_word_to_f16(q0.y, sc, mn, d0 + 2);
    wmma_q8_word_to_f16(q0.z, sc, mn, d0 + 4); wmma_q8_word_to_f16(q0.w, sc, mn, d0 + 6);
    wmma_q8_word_to_f16(q1.x, sc, mn, d1);     wmma_q8_word_to_f16(q1.y, sc, mn, d1 + 2);
    wmma_q8_word_to_f16(q1.z, sc, mn, d1 + 4); wmma_q8_word_to_f16(q1.w, sc, mn, d1 + 6);
    uint4 *dst0 = reinterpret_cast<uint4 *>(out_f16 + (((c << 1) * np_s_tot + p_inter) * 256)) + rr * 2;
    dst0[0] = make_uint4(d0[0], d0[1], d0[2], d0[3]);
    dst0[1] = make_uint4(d0[4], d0[5], d0[6], d0[7]);
    uint4 *dst1 = reinterpret_cast<uint4 *>(out_f16 + ((((c << 1) + 1) * np_s_tot + p_inter) * 256)) + rr * 2;
    dst1[0] = make_uint4(d1[0], d1[1], d1[2], d1[3]);
    dst1[1] = make_uint4(d1[4], d1[5], d1[6], d1[7]);
}

template <bool FullM>
__global__ void __launch_bounds__(128, 2)
k_qi_gate_up_swiglu_pack_4x4(const uint16_t *__restrict__ xp, const uint16_t *__restrict__ wb,
                             uint16_t *__restrict__ xp_out,
                             int64_t M, int64_t R_pad, int64_t N_full, int64_t n0_strip, int64_t N_strip, int64_t K) {
    const int64_t bx = (int64_t)blockIdx.x, by = (int64_t)blockIdx.y;
    const int wave = (int)(threadIdx.x >> 5), lane = (int)(threadIdx.x & 31);
    const int wm = wave >> 1, wn = wave & 1;
    const int64_t m0 = by * 128 + (int64_t)wm * 64;
    const int64_t n_tile_inter = bx * 8 + wn * 4;
    const int64_t nw0 = n0_strip + (bx * 2 + wn) * 32;
    if (m0 >= M || nw0 >= N_full) return;

    const int64_t ns_tiles_inter = (2 * N_strip) >> 4, K16 = K >> 4;
    wmma_f32x8 acc[4][4] = {};
    const int live_r = FullM ? 4 : (int)(((R_pad - m0) >> 4) < 4 ? ((R_pad - m0) >> 4) : 4);
#if defined(__gfx1151__)
    wmma_f16_4x4_packed_kloop_3bank(
        xp + (m0 + (lane & 15)) * 16, wb + (n_tile_inter * 16 + (lane & 15)) * 16,
        (uint64_t)R_pad * 32, (uint64_t)ns_tiles_inter * 512, K16, acc, live_r);
#else
    (void)live_r; (void)ns_tiles_inter; (void)K16;
#endif

    auto pick_acc = [&](int t) -> wmma_f32x8 {
        switch (t) {
            case 0: return acc[0][0]; case 1: return acc[1][0]; case 2: return acc[2][0]; case 3: return acc[3][0];
            case 4: return acc[0][1]; case 5: return acc[1][1]; case 6: return acc[2][1]; case 7: return acc[3][1];
            case 8: return acc[0][2]; case 9: return acc[1][2]; case 10: return acc[2][2]; case 11: return acc[3][2];
            case 12: return acc[0][3]; case 13: return acc[1][3]; case 14: return acc[2][3]; default: return acc[3][3];
        }
    };

    __shared__ __attribute__((aligned(16))) uint16_t out_lds[4][16][24];
    const int col_c = lane & 15, out_r = lane >> 1, out_c = (lane & 1) * 8;
    #pragma unroll 1
    for (int t = 0; t < 8; ++t) {
        const int c = t >> 2, r = t & 3;
        const int64_t out_kb = (nw0 >> 4) + c;
        if (nw0 + c * 16 >= N_full) break;
        if (!FullM && m0 + r * 16 >= R_pad) continue;
        const wmma_f32x8 gcur = pick_acc(t);
        const wmma_f32x8 ucur = pick_acc(t + 8);
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            float g = bf16_to_f32(f32_to_bf16(gcur[v]));
            float u = bf16_to_f32(f32_to_bf16(ucur[v]));
            out_lds[wave][wmma_c_row(v)][col_c] = f32_to_bf16(silu_f(g) * u);
        }
        const int64_t gm = m0 + r * 16 + out_r;
        if (gm < R_pad) {
            uint4 u_out;
            if (gm < M) {
                const uint4 u = *reinterpret_cast<const uint4 *>(&out_lds[wave][out_r][out_c]);
                u_out = make_uint4(qi_bf16_pair_to_f16x2(u.x), qi_bf16_pair_to_f16x2(u.y),
                                   qi_bf16_pair_to_f16x2(u.z), qi_bf16_pair_to_f16x2(u.w));
            } else {
                u_out = make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4 *>(xp_out + (out_kb * R_pad + gm) * 16 + out_c) = u_out;
        }
    }
}

__global__ void k_vae_pad_w_bf16(const uint16_t *w, uint16_t *w_pad, int64_t Cout, int64_t K_raw, int64_t K_pad) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= Cout * K_pad) return;
    int64_t co = idx / K_pad;
    int64_t k = idx % K_pad;
    w_pad[idx] = (k < K_raw) ? w[co * K_raw + k] : 0;
}

__global__ void k_vae_im2col_f32_to_bf16x2(const float *x, uint16_t *col_hi, uint16_t *col_lo,
                                           int64_t Cin, int64_t H, int64_t W,
                                           int64_t kh, int64_t kw, int64_t pad,
                                           int64_t oh0, int64_t sh, int64_t K_pad) {
    int64_t M = sh * W;
    int64_t K_raw = Cin * kh * kw;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * K_pad) return;
    int64_t m = idx / K_pad;
    int64_t k = idx % K_pad;
    if (k >= K_raw) {
        col_hi[idx] = 0;
        col_lo[idx] = 0;
        return;
    }
    int64_t oh = oh0 + m / W;
    int64_t ow = m % W;
    int64_t ksz = kh * kw;
    int64_t ci = k / ksz;
    int64_t f = k % ksz;
    int64_t fy = f / kw;
    int64_t fx = f % kw;
    int64_t ih = oh + fy - pad;
    int64_t iw = ow + fx - pad;
    float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W) ? x[(ci * H + ih) * W + iw] : 0.0f;
    uint16_t hi = f32_to_bf16(v);
    uint16_t lo = f32_to_bf16(v - bf16_to_f32(hi));
    col_hi[idx] = hi;
    col_lo[idx] = lo;
}

__global__ void k_vae_scatter_sum_bias_f32(const float *y_hi, const float *y_lo, const float *bias, float *out,
                                           int64_t Cout, int64_t H, int64_t W,
                                           int64_t oh0, int64_t sh) {
    int64_t M = sh * W;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * Cout) return;
    int64_t m = idx / Cout;
    int64_t co = idx % Cout;
    int64_t oh = oh0 + m / W;
    int64_t ow = m % W;
    float b = bias ? bias[co] : 0.0f;
    out[(co * H + oh) * W + ow] = y_hi[idx] + y_lo[idx] + b;
}

__global__ void k_vae_qkv_split_bf16x2(const float *qkv, uint16_t *q_hi, uint16_t *q_lo,
                                       uint16_t *k_hi, uint16_t *k_lo, uint16_t *vt_hi, uint16_t *vt_lo,
                                       int64_t C, int64_t HW) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= C * HW) return;
    int64_t c = idx / HW;
    int64_t p = idx % HW;
    float qv = qkv[idx];
    float kv = qkv[C * HW + idx];
    float vv = qkv[2 * C * HW + idx];
    uint16_t qh = f32_to_bf16(qv), ql = f32_to_bf16(qv - bf16_to_f32(qh));
    uint16_t kh = f32_to_bf16(kv), kl = f32_to_bf16(kv - bf16_to_f32(kh));
    uint16_t vh = f32_to_bf16(vv), vl = f32_to_bf16(vv - bf16_to_f32(vh));
    q_hi[p * C + c] = qh; q_lo[p * C + c] = ql;
    k_hi[p * C + c] = kh; k_lo[p * C + c] = kl;
    vt_hi[idx] = vh;      vt_lo[idx] = vl;
}

__global__ void k_vae_softmax_sum3_bf16x2(const float *s1, const float *s2, const float *s3,
                                          uint16_t *p_hi, uint16_t *p_lo, int64_t M, int64_t N, float scale) {
    int64_t r = blockIdx.x;
    if (r >= M) return;
    int64_t off = r * N;
    __shared__ float smem[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    float mx = -INFINITY;
    for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
        float v = (s1[off + j] + s2[off + j] + s3[off + j]) * scale;
        mx = fmaxf(mx, v);
    }
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) mx = fmaxf(mx, __shfl_xor(mx, s, 32));
    if (lane == 0) smem[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : -INFINITY;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) t = fmaxf(t, __shfl_xor(t, s, 32));
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    mx = smem[0];
    __syncthreads();

    float sum = 0.0f;
    for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
        float v = (s1[off + j] + s2[off + j] + s3[off + j]) * scale;
        sum += expf(v - mx);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        t = warp_reduce_sum(t);
        if (lane == 0) smem[0] = 1.0f / t;
    }
    __syncthreads();
    float inv = smem[0];
    for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
        float v = (s1[off + j] + s2[off + j] + s3[off + j]) * scale;
        float p = expf(v - mx) * inv;
        uint16_t hi = f32_to_bf16(p);
        uint16_t lo = f32_to_bf16(p - bf16_to_f32(hi));
        p_hi[off + j] = hi;
        p_lo[off + j] = lo;
    }
}

__global__ void k_vae_scatter_sum3_f32(const float *o1, const float *o2, const float *o3, float *out,
                                       int64_t C, int64_t HW, int64_t m0, int64_t M_strip) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M_strip * C) return;
    int64_t r = idx / C;
    int64_t c = idx % C;
    out[c * HW + m0 + r] = o1[idx] + o2[idx] + o3[idx];
}

__device__ __forceinline__ float qi_hw_exp2_f32(float x) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <bool HKVD = false>
__global__ void __launch_bounds__(256)
k_qi_flash_attn_8w_bf16x2(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k, const uint16_t *__restrict__ v,
                          const uint16_t *__restrict__ ck, const uint16_t *__restrict__ cv,
                          uint16_t *__restrict__ out, int64_t prefix_len, int64_t img_len, int64_t H,
                          bool prefix_cached, int64_t qkv_h_stride = 0) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int WAVES = 8, D = 128, BC = 32, BR = WAVES * 16;
    constexpr int K_LD = D + 8, P_LD = BC + 8, P_STR = 32;
    constexpr int kKVBytes = BC * K_LD * 2;
    constexpr int kPBytes  = WAVES * 2 * 16 * P_STR * 2;
    constexpr int kAliasU16 = (kKVBytes > kPBytes ? kKVBytes : kPBytes) / 2;
    __shared__ __attribute__((aligned(16))) uint16_t kp_lds[kAliasU16];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D][P_LD];

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    const int64_t kv_total = prefix_len + img_len;
    const int64_t q_block_base = (int64_t)blockIdx.x * BR;
    const int64_t q_wave_base = q_block_base + (int64_t)wid * 16;
    const int64_t h = blockIdx.y, stride = HKVD ? D : (H * D);
    const int64_t out_stride = H * D;
    const int64_t q_h_base = HKVD ? (h * qkv_h_stride) : (h * D);
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;

    int64_t j_limit_block = kv_total;
    if (!prefix_cached) {
        int64_t q_max_blk = q_block_base + BR - 1;
        if (q_max_blk >= q_total) q_max_blk = q_total - 1;
        if (q_max_blk < prefix_len) j_limit_block = q_max_blk + 1;
    }

    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_bf16x16 qr[8];
    const int64_t q_row_me = q_wave_base + col16;
    if (q_row_me < q_total) {
        const uint16_t *qp = q + q_h_base + q_row_me * stride;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = load_b128(qp + kd * 16);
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

    for (int64_t j0 = 0; j0 < j_limit_block; j0 += BC) {
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int lin = (it * 256 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0,0,0,0), vv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if (prefix_cached && jg < prefix_len) {
                    int64_t off = jg * stride + q_h_base + dc;
                    kv = *reinterpret_cast<const uint4 *>(ck + off);
                    vv = *reinterpret_cast<const uint4 *>(cv + off);
                } else {
                    int64_t off = (prefix_cached ? (jg - prefix_len) : jg) * stride + q_h_base + dc;
                    kv = *reinterpret_cast<const uint4 *>(k + off);
                    vv = *reinterpret_cast<const uint4 *>(v + off);
                }
            }
            *reinterpret_cast<uint4 *>(kp_lds + jr * K_LD + dc) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[dc + e][jr] = vb[e];
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 0  * K_LD + kd * 16, K_LD), s0);
            s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 16 * K_LD + kd * 16, K_LD), s1);
        }
        lds_barrier();

        const bool unm = wave_unm && (j0 + 31 < kv_total);
        #define QI_FA8_SM(RV, MR, LR) do { \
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
            uint16_t _ha = f32_to_bf16(_pa), _hb = f32_to_bf16(_pb); \
            p_hi_w[_lr * P_STR + col16] = _ha; p_hi_w[_lr * P_STR + col16 + 16] = _hb; \
            p_lo_w[_lr * P_STR + col16] = f32_to_bf16(_pa - bf16_to_f32(_ha)); \
            p_lo_w[_lr * P_STR + col16 + 16] = f32_to_bf16(_pb - bf16_to_f32(_hb)); \
        } while (0)
        QI_FA8_SM(0,m0,l0); QI_FA8_SM(1,m1,l1); QI_FA8_SM(2,m2,l2); QI_FA8_SM(3,m3,l3);
        QI_FA8_SM(4,m4,l4); QI_FA8_SM(5,m5,l5); QI_FA8_SM(6,m6,l6); QI_FA8_SM(7,m7,l7);
        #undef QI_FA8_SM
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

    #define QI_FA8_ST(RV, LR) do { \
        int _lr = 2 * (RV) + (lane >> 4); \
        int64_t _qi = q_wave_base + _lr; \
        if (_qi < q_total) { \
            float _inv = (LR > 0.0f) ? (1.0f / LR) : 0.0f; \
            uint16_t *_dst = out + _qi * out_stride + h * D + col16; \
            _dst[0] = f32_to_bf16(o[0][RV]*_inv); _dst[16] = f32_to_bf16(o[1][RV]*_inv); \
            _dst[32] = f32_to_bf16(o[2][RV]*_inv); _dst[48] = f32_to_bf16(o[3][RV]*_inv); \
            _dst[64] = f32_to_bf16(o[4][RV]*_inv); _dst[80] = f32_to_bf16(o[5][RV]*_inv); \
            _dst[96] = f32_to_bf16(o[6][RV]*_inv); _dst[112] = f32_to_bf16(o[7][RV]*_inv); \
        } \
    } while (0)
    QI_FA8_ST(0,l0); QI_FA8_ST(1,l1); QI_FA8_ST(2,l2); QI_FA8_ST(3,l3);
    QI_FA8_ST(4,l4); QI_FA8_ST(5,l5); QI_FA8_ST(6,l6); QI_FA8_ST(7,l7);
    #undef QI_FA8_ST
#endif
}

__device__ __forceinline__ float dpp_max16_f32(float x) {
    float t;
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
    asm("v_max_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(x) : "v"(t));
    asm("v_max_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
    asm("v_max_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(x) : "v"(t));
    return x;
}

__device__ __forceinline__ float dpp_sum16_f32(float x) {
    float t;
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
    asm("v_add_f32_dpp %0, %1, %1 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(x) : "v"(t));
    asm("v_add_f32_dpp %0, %1, %1 row_half_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(t) : "v"(x));
    asm("v_add_f32_dpp %0, %1, %1 row_mirror row_mask:0xf bank_mask:0xf bound_ctrl:1" : "=v"(x) : "v"(t));
    return x;
}

__device__ __forceinline__ wmma_bf16x16 wmma_load_rows_b32(const uint16_t *p, int ld) {
    const uint32_t *r = reinterpret_cast<const uint32_t *>(p + (threadIdx.x % 16) * ld);
    wmma_u32x8 u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = r[i];
    return __builtin_bit_cast(wmma_bf16x16, u);
}

// opt7 fast cached-prefix 8-wave FlashAttention-2 (exact bf16x2 P_hi+P_lo, 0 spills):
// split unmasked main loop, zero-LDS DPP 16-lane max/sum, skewed vt_lds (P_LD=36 + (d>>3)*4, b64),
// and P_STR=34 (b32) to eliminate LDS bank conflicts and lgkmcnt stalls.
// Dedicated minimal-VGPR contiguous [H, KV, 128] 8-wave FlashAttention-2 (PackOut=true, stride=128).
// STEP0=true reads contiguous [H, P+I, 128] k/v with zero branch; branchless rm>m[r] ternary skips exp2f (0-ULP).
template <bool USE_HW_EXP2, bool STEP0 = false>
__global__ void __launch_bounds__(256)
k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k,
                                           const uint16_t *__restrict__ v, const uint16_t *__restrict__ ck,
                                           const uint16_t *__restrict__ cv, uint16_t *__restrict__ out,
                                           int64_t prefix_len, int64_t img_len, int64_t H, int64_t R_pad) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int WAVES = 8, D = 128, BC = 32, BR = 128, K_LD = D + 8, P_LD = 36, P_STR = 34, SKEW = 4;
    __shared__ __attribute__((aligned(16))) uint16_t k_lds[BC * K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_lds[WAVES * 2 * 16 * P_STR];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D * P_LD + 16 * SKEW];

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = img_len, kv_total = prefix_len + img_len;
    const int64_t q_wave_base = (int64_t)blockIdx.x * BR + (int64_t)wid * 16;
    const int64_t h = blockIdx.y;
    const int64_t q_h_off = STEP0 ? (h * kv_total * D + prefix_len * D) : (h * img_len * D);
    const int64_t k_h_off = STEP0 ? (h * kv_total * D) : (h * img_len * D);
    const int64_t ck_h_off = h * prefix_len * D;
    const int64_t out_row_off = STEP0 ? prefix_len : 0;
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    auto vt_off = [](int d) -> int { return d * P_LD + (d >> 3) * SKEW; };
    auto load_vt = [&](int dt, int ks) -> wmma_bf16x16 {
        const uint2 *r = reinterpret_cast<const uint2 *>(vt_lds + vt_off(dt * 16 + col16) + ks * 16);
        uint2 a = r[0], b = r[1], c = r[2], dd = r[3];
        wmma_u32x8 u = {a.x, a.y, b.x, b.y, c.x, c.y, dd.x, dd.y};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    auto do_exp2 = [](float x) -> float {
        return USE_HW_EXP2 ? qi_hw_exp2_f32(x) : exp2f(x);
    };

    wmma_bf16x16 qr[8];
    const int64_t q_row_me = q_wave_base + col16;
    if (q_row_me < q_total) {
        const uint16_t *qp = q + q_h_off + q_row_me * D;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = load_b128(qp + kd * 16);
    } else {
        wmma_u32x8 z = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = __builtin_bit_cast(wmma_bf16x16, z);
    }

    float m[8] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    float l[8] = {0,0,0,0,0,0,0,0};
    wmma_f32x8 o[8] = {};
    uint16_t *p_hi_w = p_lds + wid * (16 * P_STR);
    uint16_t *p_lo_w = p_hi_w + WAVES * (16 * P_STR);
    const int64_t kv_full = (kv_total >= BC) ? (kv_total & ~int64_t(BC - 1)) : 0;
    const int64_t pref_tiles_end = ((prefix_len + BC - 1) & ~int64_t(BC - 1));
    const int64_t p_end = STEP0 ? 0 : (pref_tiles_end < kv_full ? pref_tiles_end : kv_full);

    if constexpr (!STEP0) {
        // Loop 1: only tiles overlapping prefix_len (reads cached ck/cv + tail into k/v).
        for (int64_t j0 = 0; j0 < p_end; j0 += BC) {
            #pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                int lin = (it * 256 + tid) * 8, jr = lin >> 7, dc = lin & 127;
                int64_t jg = j0 + jr;
                uint4 kv, vv;
                if (jg < prefix_len) {
                    int64_t off = ck_h_off + jg * D + dc;
                    kv = *reinterpret_cast<const uint4 *>(ck + off);
                    vv = *reinterpret_cast<const uint4 *>(cv + off);
                } else {
                    int64_t off = k_h_off + (jg - prefix_len) * D + dc;
                    kv = *reinterpret_cast<const uint4 *>(k + off);
                    vv = *reinterpret_cast<const uint4 *>(v + off);
                }
                *reinterpret_cast<uint4 *>(k_lds + jr * K_LD + dc) = kv;
                const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
                #pragma unroll
                for (int e = 0; e < 8; ++e) vt_lds[vt_off(dc + e) + jr] = vb[e];
            }
            lds_barrier();

            wmma_f32x8 s0 = {}, s1 = {};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 0  * K_LD + kd * 16, K_LD), s0);
                s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 16 * K_LD + kd * 16, K_LD), s1);
            }

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int lr = 2 * r + (lane >> 4);
                float va = s0[r] * sc_use, vb = s1[r] * sc_use;
                float rm = dpp_max16_f32(fmaxf(va, vb));
                float mn = fmaxf(m[r], rm);
                float al = (rm > m[r]) ? ((m[r] == -INFINITY) ? 0.0f : do_exp2(m[r] - mn)) : 1.0f;
                float pa = do_exp2(va - mn), pb = do_exp2(vb - mn);
                float rs = dpp_sum16_f32(pa + pb);
                o[0][r] *= al; o[1][r] *= al; o[2][r] *= al; o[3][r] *= al;
                o[4][r] *= al; o[5][r] *= al; o[6][r] *= al; o[7][r] *= al;
                l[r] = l[r] * al + rs; m[r] = mn;
                uint16_t ha = f32_to_bf16(pa), hb = f32_to_bf16(pb);
                p_hi_w[lr * P_STR + col16] = ha; p_hi_w[lr * P_STR + col16 + 16] = hb;
                p_lo_w[lr * P_STR + col16] = f32_to_bf16(pa - bf16_to_f32(ha));
                p_lo_w[lr * P_STR + col16 + 16] = f32_to_bf16(pb - bf16_to_f32(hb));
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma_bf16x16 ph = wmma_load_rows_b32(p_hi_w + ks * 16, P_STR);
                wmma_bf16x16 pl = wmma_load_rows_b32(p_lo_w + ks * 16, P_STR);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma_bf16x16 vf = load_vt(dt, ks);
                    o[dt] = wmma_bf16(ph, vf, o[dt]);
                    o[dt] = wmma_bf16(pl, vf, o[dt]);
                }
            }
            lds_barrier();
        }
    }

    // Loop 2: zero-branch pure contiguous K/V with register prefetch overlapped across P@V (exact 0-ULP, VGPR<=232).
    {
        const int lin0 = tid * 8, jr0 = lin0 >> 7, dc0 = lin0 & 127;
        const int lin1 = (256 + tid) * 8, jr1 = lin1 >> 7, dc1 = lin1 & 127;
        const int64_t kv_base_off = STEP0 ? k_h_off : (k_h_off - prefix_len * D);
        const uint16_t *kb0 = k + kv_base_off + jr0 * D + dc0;
        const uint16_t *vb0 = v + kv_base_off + jr0 * D + dc0;
        const uint16_t *kb1 = k + kv_base_off + jr1 * D + dc1;
        const uint16_t *vb1 = v + kv_base_off + jr1 * D + dc1;
        uint4 pkv0 = {}, pvv0 = {}, pkv1 = {}, pvv1 = {};
        if (p_end < kv_full) {
            pkv0 = *reinterpret_cast<const uint4 *>(kb0 + p_end * D);
            pvv0 = *reinterpret_cast<const uint4 *>(vb0 + p_end * D);
            pkv1 = *reinterpret_cast<const uint4 *>(kb1 + p_end * D);
            pvv1 = *reinterpret_cast<const uint4 *>(vb1 + p_end * D);
        }
        for (int64_t j0 = p_end; j0 < kv_full; j0 += BC) {
            *reinterpret_cast<uint4 *>(k_lds + jr0 * K_LD + dc0) = pkv0;
            *reinterpret_cast<uint4 *>(k_lds + jr1 * K_LD + dc1) = pkv1;
            const uint16_t *vp0 = reinterpret_cast<const uint16_t *>(&pvv0);
            const uint16_t *vp1 = reinterpret_cast<const uint16_t *>(&pvv1);
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                vt_lds[vt_off(dc0 + e) + jr0] = vp0[e];
                vt_lds[vt_off(dc1 + e) + jr1] = vp1[e];
            }
            lds_barrier();

            wmma_f32x8 s0 = {}, s1 = {};
            #pragma unroll
            for (int kd = 0; kd < 8; ++kd) {
                s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 0  * K_LD + kd * 16, K_LD), s0);
                s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 16 * K_LD + kd * 16, K_LD), s1);
            }

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int lr = 2 * r + (lane >> 4);
                float va = s0[r] * sc_use, vb = s1[r] * sc_use;
                float rm = dpp_max16_f32(fmaxf(va, vb));
                float mn = fmaxf(m[r], rm);
                float al = (rm > m[r]) ? ((m[r] == -INFINITY) ? 0.0f : do_exp2(m[r] - mn)) : 1.0f;
                float pa = do_exp2(va - mn), pb = do_exp2(vb - mn);
                float rs = dpp_sum16_f32(pa + pb);
                o[0][r] *= al; o[1][r] *= al; o[2][r] *= al; o[3][r] *= al;
                o[4][r] *= al; o[5][r] *= al; o[6][r] *= al; o[7][r] *= al;
                l[r] = l[r] * al + rs; m[r] = mn;
                uint16_t ha = f32_to_bf16(pa), hb = f32_to_bf16(pb);
                p_hi_w[lr * P_STR + col16] = ha; p_hi_w[lr * P_STR + col16 + 16] = hb;
                p_lo_w[lr * P_STR + col16] = f32_to_bf16(pa - bf16_to_f32(ha));
                p_lo_w[lr * P_STR + col16 + 16] = f32_to_bf16(pb - bf16_to_f32(hb));
            }
            if (j0 + BC < kv_full) {
                pkv0 = *reinterpret_cast<const uint4 *>(kb0 + (j0 + BC) * D);
                pvv0 = *reinterpret_cast<const uint4 *>(vb0 + (j0 + BC) * D);
                pkv1 = *reinterpret_cast<const uint4 *>(kb1 + (j0 + BC) * D);
                pvv1 = *reinterpret_cast<const uint4 *>(vb1 + (j0 + BC) * D);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                wmma_bf16x16 ph = wmma_load_rows_b32(p_hi_w + ks * 16, P_STR);
                wmma_bf16x16 pl = wmma_load_rows_b32(p_lo_w + ks * 16, P_STR);
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    wmma_bf16x16 vf = load_vt(dt, ks);
                    o[dt] = wmma_bf16(ph, vf, o[dt]);
                    o[dt] = wmma_bf16(pl, vf, o[dt]);
                }
            }
            lds_barrier();
        }
    }

    if (kv_full < kv_total) {
        int64_t j0 = kv_full;
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int lin = (it * 256 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0,0,0,0), vv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if constexpr (STEP0) {
                    int64_t off = k_h_off + jg * D + dc;
                    kv = *reinterpret_cast<const uint4 *>(k + off);
                    vv = *reinterpret_cast<const uint4 *>(v + off);
                } else {
                    if (jg < prefix_len) {
                        int64_t off = ck_h_off + jg * D + dc;
                        kv = *reinterpret_cast<const uint4 *>(ck + off);
                        vv = *reinterpret_cast<const uint4 *>(cv + off);
                    } else {
                        int64_t off = k_h_off + (jg - prefix_len) * D + dc;
                        kv = *reinterpret_cast<const uint4 *>(k + off);
                        vv = *reinterpret_cast<const uint4 *>(v + off);
                    }
                }
            }
            *reinterpret_cast<uint4 *>(k_lds + jr * K_LD + dc) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[vt_off(dc + e) + jr] = vb[e];
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 0  * K_LD + kd * 16, K_LD), s0);
            s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(k_lds + 16 * K_LD + kd * 16, K_LD), s1);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lr = 2 * r + (lane >> 4);
            float va = (j0 + col16 < kv_total) ? (s0[r] * sc_use) : -INFINITY;
            float vb = (j0 + 16 + col16 < kv_total) ? (s1[r] * sc_use) : -INFINITY;
            float rm = dpp_max16_f32(fmaxf(va, vb));
            float mn = fmaxf(m[r], rm);
            float al = (m[r] == -INFINITY || mn == -INFINITY) ? 0.0f : do_exp2(m[r] - mn);
            float pa = (va == -INFINITY || mn == -INFINITY) ? 0.0f : do_exp2(va - mn);
            float pb = (vb == -INFINITY || mn == -INFINITY) ? 0.0f : do_exp2(vb - mn);
            float rs = dpp_sum16_f32(pa + pb);
            o[0][r] *= al; o[1][r] *= al; o[2][r] *= al; o[3][r] *= al;
            o[4][r] *= al; o[5][r] *= al; o[6][r] *= al; o[7][r] *= al;
            l[r] = l[r] * al + rs; m[r] = mn;
            uint16_t ha = f32_to_bf16(pa), hb = f32_to_bf16(pb);
            p_hi_w[lr * P_STR + col16] = ha; p_hi_w[lr * P_STR + col16 + 16] = hb;
            p_lo_w[lr * P_STR + col16] = f32_to_bf16(pa - bf16_to_f32(ha));
            p_lo_w[lr * P_STR + col16 + 16] = f32_to_bf16(pb - bf16_to_f32(hb));
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_b32(p_hi_w + ks * 16, P_STR);
            wmma_bf16x16 pl = wmma_load_rows_b32(p_lo_w + ks * 16, P_STR);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = load_vt(dt, ks);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int lr = 2 * r + (lane >> 4);
        int64_t qi = q_wave_base + lr, qo = out_row_off + qi;
        if (qi < q_total) {
            float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                uint16_t b = f32_to_bf16(o[dt][r] * inv);
                uint32_t pk = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16_to_f32(b), 0.0f));
                out[((h * 8 + dt) * R_pad + qo) * 16 + col16] = (uint16_t)(pk & 0xffffu);
            }
        } else if (qo < R_pad) {
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                out[((h * 8 + dt) * R_pad + qo) * 16 + col16] = 0;
            }
        }
    }
    (void)H;
#else
    (void)q; (void)k; (void)v; (void)ck; (void)cv; (void)out; (void)prefix_len; (void)img_len; (void)H; (void)R_pad;
#endif
}

template <bool PackOut, bool HKVD = false>
__global__ void __launch_bounds__(256)
k_qi_flash_attn_8w_cached_fast_bf16x2(const uint16_t *__restrict__ q, const uint16_t *__restrict__ k,
                                      const uint16_t *__restrict__ v, const uint16_t *__restrict__ ck,
                                      const uint16_t *__restrict__ cv, uint16_t *__restrict__ out,
                                      int64_t prefix_len, int64_t img_len, int64_t H,
                                      int64_t out_row_off, int64_t R_pad, int64_t M_total,
                                      int64_t q_h_stride = 0, int64_t c_h_stride = 0, int64_t k_h_stride = 0) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int WAVES = 8, D = 128, BC = 32, BR = 128, K_LD = D + 8, P_LD = 36, P_STR = 34, SKEW = 4;
    // Separate p_lds (total 35,456 B <= 64 KiB; 1 CTA/CU at VGPR=221 anyway) removes 130 lds_barrier() calls/launch.
    __shared__ __attribute__((aligned(16))) uint16_t kp_lds[BC * K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t p_lds[WAVES * 2 * 16 * P_STR];
    __shared__ __attribute__((aligned(16))) uint16_t vt_lds[D * P_LD + 16 * SKEW];

    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t q_total = img_len, kv_total = prefix_len + img_len;
    const int64_t q_wave_base = (int64_t)blockIdx.x * BR + (int64_t)wid * 16;
    const int64_t h = blockIdx.y, stride = HKVD ? D : (H * D), out_stride = H * D;
    const int64_t q_hb = HKVD ? (h * q_h_stride) : (h * D);
    const int64_t c_hb = HKVD ? (h * c_h_stride) : (h * D);
    const int64_t k_hb = HKVD ? (h * k_h_stride) : (h * D);
    const float sc_use = (1.0f / sqrtf((float)D)) * 1.4426950408889634f;

    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    auto vt_off = [](int d) -> int { return d * P_LD + (d >> 3) * SKEW; };
    auto load_vt = [&](int dt, int ks) -> wmma_bf16x16 {
        const uint2 *r = reinterpret_cast<const uint2 *>(vt_lds + vt_off(dt * 16 + col16) + ks * 16);
        uint2 a = r[0], b = r[1], c = r[2], dd = r[3];
        wmma_u32x8 u = {a.x, a.y, b.x, b.y, c.x, c.y, dd.x, dd.y};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };

    wmma_bf16x16 qr[8];
    const int64_t q_row_me = q_wave_base + col16;
    if (q_row_me < q_total) {
        const uint16_t *qp = q + q_hb + q_row_me * stride;
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = load_b128(qp + kd * 16);
    } else {
        wmma_u32x8 z = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) qr[kd] = __builtin_bit_cast(wmma_bf16x16, z);
    }

    float m[8] = {-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY,-INFINITY};
    float l[8] = {0,0,0,0,0,0,0,0};
    wmma_f32x8 o[8] = {};
    uint16_t *p_hi_w = p_lds + wid * (16 * P_STR);
    uint16_t *p_lo_w = p_hi_w + WAVES * (16 * P_STR);
    const int64_t kv_full = (kv_total >= BC) ? (kv_total & ~int64_t(BC - 1)) : 0;

    for (int64_t j0 = 0; j0 < kv_full; j0 += BC) {
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int lin = (it * 256 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv, vv;
            if (jg < prefix_len) {
                int64_t off = c_hb + jg * stride + dc;
                kv = *reinterpret_cast<const uint4 *>(ck + off);
                vv = *reinterpret_cast<const uint4 *>(cv + off);
            } else {
                int64_t off = k_hb + (jg - prefix_len) * stride + dc;
                kv = *reinterpret_cast<const uint4 *>(k + off);
                vv = *reinterpret_cast<const uint4 *>(v + off);
            }
            *reinterpret_cast<uint4 *>(kp_lds + jr * K_LD + dc) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[vt_off(dc + e) + jr] = vb[e];
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 0  * K_LD + kd * 16, K_LD), s0);
            s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 16 * K_LD + kd * 16, K_LD), s1);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lr = 2 * r + (lane >> 4);
            float va = s0[r] * sc_use, vb = s1[r] * sc_use;
            float rm = dpp_max16_f32(fmaxf(va, vb));
            float mn = fmaxf(m[r], rm);
            float al = (m[r] == -INFINITY) ? 0.0f : exp2f(m[r] - mn);
            float pa = exp2f(va - mn), pb = exp2f(vb - mn);
            float rs = dpp_sum16_f32(pa + pb);
            o[0][r] *= al; o[1][r] *= al; o[2][r] *= al; o[3][r] *= al;
            o[4][r] *= al; o[5][r] *= al; o[6][r] *= al; o[7][r] *= al;
            l[r] = l[r] * al + rs;
            m[r] = mn;
            uint16_t ha = f32_to_bf16(pa), hb = f32_to_bf16(pb);
            p_hi_w[lr * P_STR + col16] = ha;
            p_hi_w[lr * P_STR + col16 + 16] = hb;
            p_lo_w[lr * P_STR + col16] = f32_to_bf16(pa - bf16_to_f32(ha));
            p_lo_w[lr * P_STR + col16 + 16] = f32_to_bf16(pb - bf16_to_f32(hb));
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_b32(p_hi_w + ks * 16, P_STR);
            wmma_bf16x16 pl = wmma_load_rows_b32(p_lo_w + ks * 16, P_STR);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = load_vt(dt, ks);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
        lds_barrier();
    }

    if (kv_full < kv_total) {
        int64_t j0 = kv_full;
        #pragma unroll 1
        for (int it = 0; it < 2; ++it) {
            int lin = (it * 256 + tid) * 8, jr = lin >> 7, dc = lin & 127;
            int64_t jg = j0 + jr;
            uint4 kv = make_uint4(0,0,0,0), vv = make_uint4(0,0,0,0);
            if (jg < kv_total) {
                if (jg < prefix_len) {
                    int64_t off = c_hb + jg * stride + dc;
                    kv = *reinterpret_cast<const uint4 *>(ck + off);
                    vv = *reinterpret_cast<const uint4 *>(cv + off);
                } else {
                    int64_t off = k_hb + (jg - prefix_len) * stride + dc;
                    kv = *reinterpret_cast<const uint4 *>(k + off);
                    vv = *reinterpret_cast<const uint4 *>(v + off);
                }
            }
            *reinterpret_cast<uint4 *>(kp_lds + jr * K_LD + dc) = kv;
            const uint16_t *vb = reinterpret_cast<const uint16_t *>(&vv);
            #pragma unroll
            for (int e = 0; e < 8; ++e) vt_lds[vt_off(dc + e) + jr] = vb[e];
        }
        lds_barrier();

        wmma_f32x8 s0 = {}, s1 = {};
        #pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            s0 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 0  * K_LD + kd * 16, K_LD), s0);
            s1 = wmma_bf16(qr[kd], wmma_load_rows_a16(kp_lds + 16 * K_LD + kd * 16, K_LD), s1);
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lr = 2 * r + (lane >> 4);
            float va = (j0 + col16 < kv_total) ? (s0[r] * sc_use) : -INFINITY;
            float vb = (j0 + 16 + col16 < kv_total) ? (s1[r] * sc_use) : -INFINITY;
            float rm = dpp_max16_f32(fmaxf(va, vb));
            float mn = fmaxf(m[r], rm);
            float al = (m[r] == -INFINITY || mn == -INFINITY) ? 0.0f : exp2f(m[r] - mn);
            float pa = (va == -INFINITY || mn == -INFINITY) ? 0.0f : exp2f(va - mn);
            float pb = (vb == -INFINITY || mn == -INFINITY) ? 0.0f : exp2f(vb - mn);
            float rs = dpp_sum16_f32(pa + pb);
            o[0][r] *= al; o[1][r] *= al; o[2][r] *= al; o[3][r] *= al;
            o[4][r] *= al; o[5][r] *= al; o[6][r] *= al; o[7][r] *= al;
            l[r] = l[r] * al + rs;
            m[r] = mn;
            uint16_t ha = f32_to_bf16(pa), hb = f32_to_bf16(pb);
            p_hi_w[lr * P_STR + col16] = ha;
            p_hi_w[lr * P_STR + col16 + 16] = hb;
            p_lo_w[lr * P_STR + col16] = f32_to_bf16(pa - bf16_to_f32(ha));
            p_lo_w[lr * P_STR + col16 + 16] = f32_to_bf16(pb - bf16_to_f32(hb));
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma_bf16x16 ph = wmma_load_rows_b32(p_hi_w + ks * 16, P_STR);
            wmma_bf16x16 pl = wmma_load_rows_b32(p_lo_w + ks * 16, P_STR);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                wmma_bf16x16 vf = load_vt(dt, ks);
                o[dt] = wmma_bf16(ph, vf, o[dt]);
                o[dt] = wmma_bf16(pl, vf, o[dt]);
            }
        }
    }

    if constexpr (PackOut) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lr = 2 * r + (lane >> 4);
            int64_t qi = q_wave_base + lr;
            int64_t rg = out_row_off + qi;
            if (qi < q_total) {
                float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    uint16_t b = f32_to_bf16(o[dt][r] * inv);
                    uint32_t pk = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16_to_f32(b), 0.0f));
                    out[((h * 8 + dt) * R_pad + rg) * 16 + col16] = (uint16_t)(pk & 0xffffu);
                }
            } else if (rg < R_pad && rg >= M_total) {
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    out[((h * 8 + dt) * R_pad + rg) * 16 + col16] = 0;
                }
            }
        }
    } else {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int lr = 2 * r + (lane >> 4);
            int64_t qi = q_wave_base + lr;
            if (qi < q_total) {
                float inv = (l[r] > 0.0f) ? (1.0f / l[r]) : 0.0f;
                uint16_t *dst = out + qi * out_stride + h * D + col16;
                dst[0] = f32_to_bf16(o[0][r] * inv); dst[16] = f32_to_bf16(o[1][r] * inv);
                dst[32] = f32_to_bf16(o[2][r] * inv); dst[48] = f32_to_bf16(o[3][r] * inv);
                dst[64] = f32_to_bf16(o[4][r] * inv); dst[80] = f32_to_bf16(o[5][r] * inv);
                dst[96] = f32_to_bf16(o[6][r] * inv); dst[112] = f32_to_bf16(o[7][r] * inv);
            }
        }
    }
#endif
}

__global__ void k_qi_pack_prefix_rows_f16(const uint16_t *__restrict__ src_bf16,
                                          uint16_t *__restrict__ dst_packed_f16,
                                          int64_t P, int64_t R_pad, int64_t K) {
    int64_t kb_tot = K >> 4;
    int64_t total = P * kb_tot * 16;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t col = idx & 15, t = idx >> 4;
    int64_t kb = t % kb_tot, r = t / kb_tot;
    uint16_t b = src_bf16[r * K + kb * 16 + col];
    uint32_t pk = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(bf16_to_f32(b), 0.0f));
    dst_packed_f16[(kb * R_pad + r) * 16 + col] = (uint16_t)(pk & 0xffffu);
}

// Fused gated residual (in-place x) + LayerNorm(no affine)*(1+scale) + F16 x_packed [KB][R_pad][16] (D=4096).
__global__ void __launch_bounds__(256)
k_gated_res_modnorm_pack_f16_d4096(uint16_t *__restrict__ x, const uint16_t *__restrict__ y,
                                   const float *__restrict__ gate_p, const float *__restrict__ gate_i,
                                   const float *__restrict__ scale_p, const float *__restrict__ scale_i,
                                   uint16_t *__restrict__ x_packed, int64_t M, int64_t R_pad,
                                   int64_t prefix_len, float eps) {
    constexpr int D = 4096;
    const int64_t r = blockIdx.x;
    const int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (r >= M) {
        uint4 *dst = reinterpret_cast<uint4 *>(x_packed + ((int64_t)tid * R_pad + r) * 16);
        dst[0] = make_uint4(0, 0, 0, 0);
        dst[1] = make_uint4(0, 0, 0, 0);
        return;
    }
    const float *g = (r < prefix_len) ? gate_p : gate_i;
    const float *sc = (r < prefix_len) ? scale_p : scale_i;
    const int base = tid * 16;

    uint4 ux0 = *reinterpret_cast<const uint4 *>(x + r * D + base);
    uint4 ux1 = *reinterpret_cast<const uint4 *>(x + r * D + base + 8);
    uint4 uy0 = *reinterpret_cast<const uint4 *>(y + r * D + base);
    uint4 uy1 = *reinterpret_cast<const uint4 *>(y + r * D + base + 8);
    float4 gf0 = *reinterpret_cast<const float4 *>(g + base);
    float4 gf1 = *reinterpret_cast<const float4 *>(g + base + 4);
    float4 gf2 = *reinterpret_cast<const float4 *>(g + base + 8);
    float4 gf3 = *reinterpret_cast<const float4 *>(g + base + 12);
    float gv[16] = {gf0.x,gf0.y,gf0.z,gf0.w, gf1.x,gf1.y,gf1.z,gf1.w,
                    gf2.x,gf2.y,gf2.z,gf2.w, gf3.x,gf3.y,gf3.z,gf3.w};
    const uint16_t *xa = reinterpret_cast<const uint16_t *>(&ux0);
    const uint16_t *xb = reinterpret_cast<const uint16_t *>(&ux1);
    const uint16_t *ya = reinterpret_cast<const uint16_t *>(&uy0);
    const uint16_t *yb = reinterpret_cast<const uint16_t *>(&uy1);

    float vals[16], sum = 0.0f;
    uint16_t bo[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bo[i] = f32_to_bf16(bf16_to_f32(xa[i]) + gv[i] * bf16_to_f32(ya[i]));
        vals[i] = bf16_to_f32(bo[i]);
        sum += vals[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bo[8 + i] = f32_to_bf16(bf16_to_f32(xb[i]) + gv[8 + i] * bf16_to_f32(yb[i]));
        vals[8 + i] = bf16_to_f32(bo[8 + i]);
        sum += vals[8 + i];
    }
    *reinterpret_cast<uint4 *>(x + r * D + base) = *reinterpret_cast<const uint4 *>(bo);
    *reinterpret_cast<uint4 *>(x + r * D + base + 8) = *reinterpret_cast<const uint4 *>(bo + 8);

    __shared__ float smem[8];
    __shared__ float sm_mean;
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) sm_mean = tot / (float)D;
    }
    __syncthreads();
    const float mean = sm_mean;

    float ss = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float d = vals[i] - mean; vals[i] = d; ss += d * d; }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 8) ? smem[lane] : 0.0f;
        tot = warp_reduce_sum(tot);
        if (lane == 0) smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float inv = smem[0];

    float4 sf0 = *reinterpret_cast<const float4 *>(sc + base);
    float4 sf1 = *reinterpret_cast<const float4 *>(sc + base + 4);
    float4 sf2 = *reinterpret_cast<const float4 *>(sc + base + 8);
    float4 sf3 = *reinterpret_cast<const float4 *>(sc + base + 12);
    float sv[16] = {sf0.x,sf0.y,sf0.z,sf0.w, sf1.x,sf1.y,sf1.z,sf1.w,
                    sf2.x,sf2.y,sf2.z,sf2.w, sf3.x,sf3.y,sf3.z,sf3.w};
    uint32_t pk[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint16_t b0 = f32_to_bf16(vals[2 * i] * inv * (1.0f + sv[2 * i]));
        uint16_t b1 = f32_to_bf16(vals[2 * i + 1] * inv * (1.0f + sv[2 * i + 1]));
        uint32_t bp = (uint32_t)b0 | ((uint32_t)b1 << 16);
        pk[i] = __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(__uint_as_float(bp << 16),
                                                                        __uint_as_float(bp & 0xffff0000u)));
    }
    uint4 *dst = reinterpret_cast<uint4 *>(x_packed + ((int64_t)tid * R_pad + r) * 16);
    dst[0] = make_uint4(pk[0], pk[1], pk[2], pk[3]);
    dst[1] = make_uint4(pk[4], pk[5], pk[6], pk[7]);
}

__global__ void k_vae_pack_conv3x3_w_bf16(const uint16_t *__restrict__ w_src, uint16_t *__restrict__ w_pk,
                                          int64_t Cin, int64_t Cout) {
    int64_t ci_t = Cin >> 4, co_t = (Cout + 15) >> 4;
    int64_t total = co_t * ci_t * 9 * 256;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t cil = idx & 15, t1 = idx >> 4;
    int64_t cl = t1 & 15, t2 = t1 >> 4;
    int64_t tap = t2 % 9, t3 = t2 / 9;
    int64_t cti = t3 % ci_t, ct = t3 / ci_t;
    int64_t co = ct * 16 + cl, ci = cti * 16 + cil;
    w_pk[idx] = (co < Cout) ? w_src[(co * Cin + ci) * 9 + tap] : 0;
}

// 4-wave, 1-row/wave conv3x3 (TH=4, TW=16, NT=9 -> 144 Cout/CTA, 72 acc VGPRs, 0 spills, 3x fewer x reads on s4).
template <int NT>
__global__ void __launch_bounds__(128)
k_vae_conv3x3_direct_pk_v2_4w1r_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                           const float *__restrict__ bias, float *__restrict__ out,
                                           int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 4, TW = 16, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W, ci_tiles = Cin >> 4, co_tiles = (Cout + 15) >> 4;
    const bool aligned_16 = ((W & 3) == 0) && (tx + TW <= W);
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[NT] = {};
    wmma_u32x8 z = {};
    wmma_bf16x16 wz = __builtin_bit_cast(wmma_bf16x16, z);
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        if (aligned_16) {
            #pragma unroll 1
            for (int idx = tid; idx < 16 * HH * 4; idx += 128) {
                int fx4 = idx & 3, r1 = idx >> 2, hy = r1 % HH, ch = r1 / HH;
                int64_t ih = ty + hy - 1;
                float4 f = ((uint64_t)ih < (uint64_t)H)
                           ? *reinterpret_cast<const float4 *>(x + ((ci0 + ch) * H + ih) * W + tx + fx4 * 4)
                           : make_float4(0, 0, 0, 0);
                int hx = 1 + fx4 * 4;
                uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
                x_hi[hy][hx + 0][ch] = h0; x_lo[hy][hx + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
                x_hi[hy][hx + 1][ch] = h1; x_lo[hy][hx + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
                x_hi[hy][hx + 2][ch] = h2; x_lo[hy][hx + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
                x_hi[hy][hx + 3][ch] = h3; x_lo[hy][hx + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
            }
            #pragma unroll 1
            for (int idx = tid; idx < 16 * HH * 2; idx += 128) {
                int side = idx & 1, r1 = idx >> 1, hy = r1 % HH, ch = r1 / HH;
                int hx = side ? (TW + 1) : 0;
                int64_t ih = ty + hy - 1, iw = tx + hx - 1;
                float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                          ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
                uint16_t hi = f32_to_bf16(v);
                x_hi[hy][hx][ch] = hi;
                x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
            }
        } else {
            for (int idx = tid; idx < 16 * HH * HW_T; idx += 128) {
                int ch = idx / (HH * HW_T), r1 = idx - ch * (HH * HW_T);
                int hy = r1 / HW_T, hx = r1 - hy * HW_T;
                int64_t ih = ty + hy - 1, iw = tx + hx - 1;
                float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                          ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
                uint16_t hi = f32_to_bf16(v);
                x_hi[hy][hx][ch] = hi;
                x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
            }
        }
        __syncthreads();
        const uint16_t *wb[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            wb[t] = (n_tile0 + t < co_tiles)
                    ? (w_pk + (((n_tile0 + t) * ci_tiles + ct_i) * 9 * 256) + col16 * 16) : nullptr;
        }
        #pragma unroll
        for (int fy = 0; fy < 3; ++fy) {
            #pragma unroll
            for (int fx = 0; fx < 3; ++fx) {
                int ot = (fy * 3 + fx) * 256;
                wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[wave + fy][fx][0], K_LD);
                wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[wave + fy][fx][0], K_LD);
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    wmma_bf16x16 wf = wb[t] ? load_b128(wb[t] + ot) : wz;
                    acc[t] = wmma_bf16(ah, wf, acc[t]);
                    acc[t] = wmma_bf16(al, wf, acc[t]);
                }
            }
        }
        __syncthreads();
    }
    int64_t oh = ty + wave;
    if (oh >= H) return;
    #pragma unroll
    for (int ct = 0; ct < NT; ++ct) {
        int64_t co = n0 + ct * 16 + col16;
        if (co >= Cout) continue;
        float b = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            int64_t ow = tx + wmma_c_row(v);
            if (ow < W) out[co * img_hw + oh * W + ow] = acc[ct][v] + b;
        }
    }
#else
    (void)x; (void)w_pk; (void)bias; (void)out; (void)Cin; (void)Cout; (void)H; (void)W;
#endif
}

// 8-wave, 1-row/wave conv3x3 with double-buffered weight prefetch (TH=8, TW=16, NT=9, 158 VGPRs, 17,280 B LDS).
// Exact 0-ULP vs v2 (same ct_i, fy, fx summation order and bf16x2 split). Requires Cout%144==0, Cin%16==0, W%16==0, H%8==0.
template <int NT>
__global__ void __launch_bounds__(256)
k_vae_conv3x3_direct_pk_v2_8w1r_pw_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                              const float *__restrict__ bias, float *__restrict__ out,
                                              int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 8, TW = 16, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W, ci_tiles = Cin >> 4;
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[NT] = {};
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        #pragma unroll 1
        for (int idx = tid; idx < 16 * HH * 4; idx += 256) {
            int fx4 = idx & 3, r1 = idx >> 2, hy = r1 % HH, ch = r1 / HH;
            int64_t ih = ty + hy - 1;
            float4 f = ((uint64_t)ih < (uint64_t)H)
                       ? *reinterpret_cast<const float4 *>(x + ((ci0 + ch) * H + ih) * W + tx + fx4 * 4)
                       : make_float4(0, 0, 0, 0);
            int hx = 1 + fx4 * 4;
            uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
            x_hi[hy][hx + 0][ch] = h0; x_lo[hy][hx + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
            x_hi[hy][hx + 1][ch] = h1; x_lo[hy][hx + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
            x_hi[hy][hx + 2][ch] = h2; x_lo[hy][hx + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
            x_hi[hy][hx + 3][ch] = h3; x_lo[hy][hx + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
        }
        #pragma unroll 1
        for (int idx = tid; idx < 16 * HH * 2; idx += 256) {
            int side = idx & 1, r1 = idx >> 1, hy = r1 % HH, ch = r1 / HH;
            int hx = side ? (TW + 1) : 0;
            int64_t ih = ty + hy - 1, iw = tx + hx - 1;
            float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                      ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
            uint16_t hi = f32_to_bf16(v);
            x_hi[hy][hx][ch] = hi; x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
        }
        __syncthreads();
        const uint16_t *wb[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) wb[t] = w_pk + (((n_tile0 + t) * ci_tiles + ct_i) * 9 * 256) + col16 * 16;
        wmma_bf16x16 wc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) wc[t] = load_b128(wb[t]);
        #pragma unroll
        for (int k9 = 0; k9 < 9; ++k9) {
            int fy = k9 / 3, fx = k9 - fy * 3;
            wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[wave + fy][fx][0], K_LD);
            wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[wave + fy][fx][0], K_LD);
            wmma_bf16x16 wn[NT];
            if (k9 + 1 < 9) {
                int ot = (k9 + 1) * 256;
                #pragma unroll
                for (int t = 0; t < NT; ++t) wn[t] = load_b128(wb[t] + ot);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[t] = wmma_bf16(ah, wc[t], acc[t]);
                acc[t] = wmma_bf16(al, wc[t], acc[t]);
            }
            if (k9 + 1 < 9) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) wc[t] = wn[t];
            }
        }
        __syncthreads();
    }
    int64_t oh = ty + wave;
    if (oh >= H) return;
    #pragma unroll
    for (int ct = 0; ct < NT; ++ct) {
        int64_t co = n0 + ct * 16 + col16;
        float b = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) out[co * img_hw + oh * W + tx + wmma_c_row(v)] = acc[ct][v] + b;
    }
#else
    (void)x; (void)w_pk; (void)bias; (void)out; (void)Cin; (void)Cout; (void)H; (void)W;
#endif
}

// 8-wave, 4x2 (TH=4, TW=32) conv3x3 with double-buffered weight prefetch (NT=9, 152 VGPRs, 19,584 B LDS).
// Exact 0-ULP vs v2; wins on H>512 strip stages (s3up_524, s4_524, s4b_524). Requires Cout%144==0, Cin%16==0, W%32==0, H%4==0.
template <int NT>
__global__ void __launch_bounds__(256)
k_vae_conv3x3_direct_pk_v2_4x2_tw32_pw_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                                  const float *__restrict__ bias, float *__restrict__ out,
                                                  int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 4, TW = 32, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int wy = wave >> 1, wx = wave & 1;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W, ci_tiles = Cin >> 4;
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[NT] = {};
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        #pragma unroll 1
        for (int idx = tid; idx < 16 * HH * 8; idx += 256) {
            int fx4 = idx & 7, r1 = idx >> 3, hy = r1 % HH, ch = r1 / HH;
            int64_t ih = ty + hy - 1;
            float4 f = ((uint64_t)ih < (uint64_t)H)
                       ? *reinterpret_cast<const float4 *>(x + ((ci0 + ch) * H + ih) * W + tx + fx4 * 4)
                       : make_float4(0, 0, 0, 0);
            int hx = 1 + fx4 * 4;
            uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
            x_hi[hy][hx + 0][ch] = h0; x_lo[hy][hx + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
            x_hi[hy][hx + 1][ch] = h1; x_lo[hy][hx + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
            x_hi[hy][hx + 2][ch] = h2; x_lo[hy][hx + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
            x_hi[hy][hx + 3][ch] = h3; x_lo[hy][hx + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
        }
        if (tid < 16 * HH * 2) {
            int side = tid & 1, r1 = tid >> 1, hy = r1 % HH, ch = r1 / HH;
            int hx = side ? (TW + 1) : 0;
            int64_t ih = ty + hy - 1, iw = tx + hx - 1;
            float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                      ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
            uint16_t hi = f32_to_bf16(v);
            x_hi[hy][hx][ch] = hi; x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
        }
        __syncthreads();
        const uint16_t *wb[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) wb[t] = w_pk + (((n_tile0 + t) * ci_tiles + ct_i) * 9 * 256) + col16 * 16;
        wmma_bf16x16 wc[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) wc[t] = load_b128(wb[t]);
        #pragma unroll
        for (int k9 = 0; k9 < 9; ++k9) {
            int fy = k9 / 3, fx = k9 - fy * 3;
            wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[wy + fy][wx * 16 + fx][0], K_LD);
            wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[wy + fy][wx * 16 + fx][0], K_LD);
            wmma_bf16x16 wn[NT];
            if (k9 + 1 < 9) {
                int ot = (k9 + 1) * 256;
                #pragma unroll
                for (int t = 0; t < NT; ++t) wn[t] = load_b128(wb[t] + ot);
            }
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                acc[t] = wmma_bf16(ah, wc[t], acc[t]);
                acc[t] = wmma_bf16(al, wc[t], acc[t]);
            }
            if (k9 + 1 < 9) {
                #pragma unroll
                for (int t = 0; t < NT; ++t) wc[t] = wn[t];
            }
        }
        __syncthreads();
    }
    int64_t oh = ty + wy;
    if (oh >= H) return;
    #pragma unroll
    for (int ct = 0; ct < NT; ++ct) {
        int64_t co = n0 + ct * 16 + col16;
        float b = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) out[co * img_hw + oh * W + tx + wx * 16 + wmma_c_row(v)] = acc[ct][v] + b;
    }
#else
    (void)x; (void)w_pk; (void)bias; (void)out; (void)Cin; (void)Cout; (void)H; (void)W;
#endif
}

template <int NT, bool STREAM_WF = false>
__global__ void __launch_bounds__(128)
k_vae_conv3x3_direct_pk_v2_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                      const float *__restrict__ bias, float *__restrict__ out,
                                      int64_t Cin, int64_t Cout, int64_t H, int64_t W) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int TH = 8, TW = 16, HH = TH + 2, HW_T = TW + 2, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[HH][HW_T][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[HH][HW_T][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t tx = (int64_t)blockIdx.y * TW, ty = (int64_t)blockIdx.z * TH;
    const int64_t img_hw = H * W, ci_tiles = Cin >> 4, co_tiles = (Cout + 15) >> 4;
    const bool aligned_16 = ((W & 3) == 0) && (tx + TW <= W);
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[2][NT] = {};
    wmma_u32x8 z = {};
    wmma_bf16x16 wz = __builtin_bit_cast(wmma_bf16x16, z);
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        if (aligned_16) {
            #pragma unroll 1
            for (int idx = tid; idx < 16 * HH * 4; idx += 128) {
                int fx4 = idx & 3, r1 = idx >> 2, hy = r1 % HH, ch = r1 / HH;
                int64_t ih = ty + hy - 1;
                float4 f = ((uint64_t)ih < (uint64_t)H)
                           ? *reinterpret_cast<const float4 *>(x + ((ci0 + ch) * H + ih) * W + tx + fx4 * 4)
                           : make_float4(0, 0, 0, 0);
                int hx = 1 + fx4 * 4;
                uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
                x_hi[hy][hx + 0][ch] = h0; x_lo[hy][hx + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
                x_hi[hy][hx + 1][ch] = h1; x_lo[hy][hx + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
                x_hi[hy][hx + 2][ch] = h2; x_lo[hy][hx + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
                x_hi[hy][hx + 3][ch] = h3; x_lo[hy][hx + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
            }
            #pragma unroll 1
            for (int idx = tid; idx < 16 * HH * 2; idx += 128) {
                int side = idx & 1, r1 = idx >> 1, hy = r1 % HH, ch = r1 / HH;
                int hx = side ? (TW + 1) : 0;
                int64_t ih = ty + hy - 1, iw = tx + hx - 1;
                float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                          ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
                uint16_t hi = f32_to_bf16(v);
                x_hi[hy][hx][ch] = hi;
                x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
            }
        } else {
            for (int idx = tid; idx < 16 * HH * HW_T; idx += 128) {
                int ch = idx / (HH * HW_T), r1 = idx - ch * (HH * HW_T);
                int hy = r1 / HW_T, hx = r1 - hy * HW_T;
                int64_t ih = ty + hy - 1, iw = tx + hx - 1;
                float v = ((uint64_t)ih < (uint64_t)H && (uint64_t)iw < (uint64_t)W)
                          ? x[((ci0 + ch) * H + ih) * W + iw] : 0.0f;
                uint16_t hi = f32_to_bf16(v);
                x_hi[hy][hx][ch] = hi;
                x_lo[hy][hx][ch] = f32_to_bf16(v - bf16_to_f32(hi));
            }
        }
        __syncthreads();
        const uint16_t *wb[NT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            wb[t] = (n_tile0 + t < co_tiles)
                    ? (w_pk + (((n_tile0 + t) * ci_tiles + ct_i) * 9 * 256) + col16 * 16) : nullptr;
        }
        #pragma unroll
        for (int fy = 0; fy < 3; ++fy) {
            #pragma unroll
            for (int fx = 0; fx < 3; ++fx) {
                int ot = (fy * 3 + fx) * 256;
                if constexpr (STREAM_WF) {
                    wmma_bf16x16 ah0 = wmma_load_rows_a16(&x_hi[wave * 2 + 0 + fy][fx][0], K_LD);
                    wmma_bf16x16 al0 = wmma_load_rows_a16(&x_lo[wave * 2 + 0 + fy][fx][0], K_LD);
                    wmma_bf16x16 ah1 = wmma_load_rows_a16(&x_hi[wave * 2 + 1 + fy][fx][0], K_LD);
                    wmma_bf16x16 al1 = wmma_load_rows_a16(&x_lo[wave * 2 + 1 + fy][fx][0], K_LD);
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        wmma_bf16x16 wf = wb[t] ? load_b128(wb[t] + ot) : wz;
                        acc[0][t] = wmma_bf16(ah0, wf, acc[0][t]);
                        acc[0][t] = wmma_bf16(al0, wf, acc[0][t]);
                        acc[1][t] = wmma_bf16(ah1, wf, acc[1][t]);
                        acc[1][t] = wmma_bf16(al1, wf, acc[1][t]);
                    }
                } else {
                    wmma_bf16x16 wf[NT];
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) wf[t] = wb[t] ? load_b128(wb[t] + ot) : wz;
                    #pragma unroll
                    for (int ri = 0; ri < 2; ++ri) {
                        int oy = wave * 2 + ri;
                        wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[oy + fy][fx][0], K_LD);
                        wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[oy + fy][fx][0], K_LD);
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) acc[ri][t] = wmma_bf16(ah, wf[t], acc[ri][t]);
                        #pragma unroll
                        for (int t = 0; t < NT; ++t) acc[ri][t] = wmma_bf16(al, wf[t], acc[ri][t]);
                    }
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
        for (int ct = 0; ct < NT; ++ct) {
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

__global__ void k_vae_pack_conv1x1_w_bf16(const uint16_t *__restrict__ w_src, uint16_t *__restrict__ w_pk,
                                          int64_t Cin, int64_t Cout) {
    int64_t ci_t = Cin >> 4, co_t = (Cout + 15) >> 4;
    int64_t total = co_t * ci_t * 256;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t cil = idx & 15, t1 = idx >> 4, cl = t1 & 15, t2 = t1 >> 4;
    int64_t cti = t2 % ci_t, ct = t2 / ci_t;
    int64_t co = ct * 16 + cl, ci = cti * 16 + cil;
    w_pk[idx] = (co < Cout) ? w_src[co * Cin + ci] : 0;
}

template <int NT>
__global__ void __launch_bounds__(128)
k_vae_conv1x1_direct_pk_pw_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                      const float *__restrict__ bias, float *__restrict__ out,
                                      int64_t Cin, int64_t Cout, int64_t HW) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int MP = 64, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[MP][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[MP][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t p0 = (int64_t)blockIdx.y * MP;
    const int64_t ci_tiles = Cin >> 4, co_tiles = (Cout + 15) >> 4;
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[NT] = {};
    wmma_u32x8 z = {};
    wmma_bf16x16 wz = __builtin_bit_cast(wmma_bf16x16, z);
    const uint16_t *wb[NT];
    wmma_bf16x16 wc[NT];
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        wb[t] = (n_tile0 + t < co_tiles) ? (w_pk + ((n_tile0 + t) * ci_tiles) * 256 + col16 * 16) : nullptr;
        wc[t] = wb[t] ? load_b128(wb[t]) : wz;
    }
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int idx = it * 128 + tid;
            int px4 = idx & 15, ch = idx >> 4;
            float4 f = *reinterpret_cast<const float4 *>(x + (ci0 + ch) * HW + p0 + px4 * 4);
            int mp = px4 * 4;
            uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
            x_hi[mp + 0][ch] = h0; x_lo[mp + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
            x_hi[mp + 1][ch] = h1; x_lo[mp + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
            x_hi[mp + 2][ch] = h2; x_lo[mp + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
            x_hi[mp + 3][ch] = h3; x_lo[mp + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
        }
        __syncthreads();
        wmma_bf16x16 wn[NT];
        if (ct_i + 1 < ci_tiles) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) wn[t] = wb[t] ? load_b128(wb[t] + (ct_i + 1) * 256) : wz;
        }
        wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[wave * 16][0], K_LD);
        wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[wave * 16][0], K_LD);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            acc[t] = wmma_bf16(ah, wc[t], acc[t]);
            acc[t] = wmma_bf16(al, wc[t], acc[t]);
        }
        if (ct_i + 1 < ci_tiles) {
            #pragma unroll
            for (int t = 0; t < NT; ++t) wc[t] = wn[t];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int64_t co = n0 + t * 16 + col16;
        if (co >= Cout) continue;
        float b = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) out[co * HW + p0 + wave * 16 + wmma_c_row(v)] = acc[t][v] + b;
    }
#else
    (void)x; (void)w_pk; (void)bias; (void)out; (void)Cin; (void)Cout; (void)HW;
#endif
}

template <int NT>
__global__ void __launch_bounds__(128)
k_vae_conv1x1_direct_pk_bf16x2_f32(const float *__restrict__ x, const uint16_t *__restrict__ w_pk,
                                   const float *__restrict__ bias, float *__restrict__ out,
                                   int64_t Cin, int64_t Cout, int64_t HW) {
#if defined(__gfx1151__) || defined(__HIP_DEVICE_COMPILE__)
    constexpr int MP = 64, K_LD = 24;
    __shared__ __attribute__((aligned(16))) uint16_t x_hi[MP][K_LD];
    __shared__ __attribute__((aligned(16))) uint16_t x_lo[MP][K_LD];
    const int tid = (int)threadIdx.x, wave = tid >> 5, lane = tid & 31, col16 = lane & 15;
    const int64_t n_tile0 = (int64_t)blockIdx.x * NT, n0 = n_tile0 * 16;
    const int64_t p0 = (int64_t)blockIdx.y * MP;
    const int64_t ci_tiles = Cin >> 4, co_tiles = (Cout + 15) >> 4;
    const bool aligned_f4 = ((HW & 3) == 0 && p0 + MP <= HW);
    auto load_b128 = [](const uint16_t *p) -> wmma_bf16x16 {
        const uint4 *u4 = reinterpret_cast<const uint4 *>(p);
        uint4 lo = u4[0], hi = u4[1];
        wmma_u32x8 u = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        return __builtin_bit_cast(wmma_bf16x16, u);
    };
    wmma_f32x8 acc[NT] = {};
    wmma_u32x8 z = {};
    wmma_bf16x16 wz = __builtin_bit_cast(wmma_bf16x16, z);
    for (int64_t ct_i = 0; ct_i < ci_tiles; ++ct_i) {
        const int64_t ci0 = ct_i << 4;
        if (aligned_f4) {
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                int idx = it * 128 + tid;
                int px4 = idx & 15, ch = idx >> 4;
                float4 f = *reinterpret_cast<const float4 *>(x + (ci0 + ch) * HW + p0 + px4 * 4);
                int mp = px4 * 4;
                uint16_t h0 = f32_to_bf16(f.x), h1 = f32_to_bf16(f.y), h2 = f32_to_bf16(f.z), h3 = f32_to_bf16(f.w);
                x_hi[mp + 0][ch] = h0; x_lo[mp + 0][ch] = f32_to_bf16(f.x - bf16_to_f32(h0));
                x_hi[mp + 1][ch] = h1; x_lo[mp + 1][ch] = f32_to_bf16(f.y - bf16_to_f32(h1));
                x_hi[mp + 2][ch] = h2; x_lo[mp + 2][ch] = f32_to_bf16(f.z - bf16_to_f32(h2));
                x_hi[mp + 3][ch] = h3; x_lo[mp + 3][ch] = f32_to_bf16(f.w - bf16_to_f32(h3));
            }
        } else {
            for (int idx = tid; idx < 16 * MP; idx += 128) {
                int mp = idx & 63, ch = idx >> 6;
                int64_t gp = p0 + mp;
                float v = (gp < HW) ? x[(ci0 + ch) * HW + gp] : 0.0f;
                uint16_t hi = f32_to_bf16(v);
                x_hi[mp][ch] = hi;
                x_lo[mp][ch] = f32_to_bf16(v - bf16_to_f32(hi));
            }
        }
        __syncthreads();
        wmma_bf16x16 ah = wmma_load_rows_a16(&x_hi[wave * 16][0], K_LD);
        wmma_bf16x16 al = wmma_load_rows_a16(&x_lo[wave * 16][0], K_LD);
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const uint16_t *wb = (n_tile0 + t < co_tiles)
                                 ? (w_pk + ((n_tile0 + t) * ci_tiles + ct_i) * 256 + col16 * 16) : nullptr;
            wmma_bf16x16 wf = wb ? load_b128(wb) : wz;
            acc[t] = wmma_bf16(ah, wf, acc[t]);
            acc[t] = wmma_bf16(al, wf, acc[t]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < NT; ++t) {
        int64_t co = n0 + t * 16 + col16;
        if (co >= Cout) continue;
        float b = bias ? bias[co] : 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            int64_t gp = p0 + wave * 16 + wmma_c_row(v);
            if (gp < HW) out[co * HW + gp] = acc[t][v] + b;
        }
    }
#endif
}

__global__ void k_vae_nchw_to_rgba_u8(const float *x, uint8_t *rgba, int64_t HW) {
    int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= HW) return;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = (x[c * HW + p] * 0.5f + 0.5f) * 255.0f + 0.5f;
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        rgba[p * 4 + c] = (uint8_t)v;
    }
}

__global__ void k_vae_nchw_to_rgba_u8_strip(const float *x, uint8_t *rgba, int64_t H_src,
                                            int64_t y_src0, int64_t H_out, int64_t y_dst0, int64_t W) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = H_out * W;
    if (idx >= total) return;
    int64_t ry = idx / W, rx = idx - ry * W;
    int64_t HW_src = H_src * W;
    int64_t p_src = (y_src0 + ry) * W + rx;
    int64_t p_dst = (y_dst0 + ry) * W + rx;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = (x[c * HW_src + p_src] * 0.5f + 0.5f) * 255.0f + 0.5f;
        if (v < 0.0f) v = 0.0f;
        if (v > 255.0f) v = 255.0f;
        rgba[p_dst * 4 + c] = (uint8_t)v;
    }
}

__global__ void k_qi_build_rope_factored_3axis(int64_t P, int64_t lh, int64_t lw,
                                               const float *__restrict__ freqs64,
                                               float *__restrict__ p_cs, float *__restrict__ hw_cs) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t n_p = P * 64;
    const int64_t n_hw = 8 + lh * 28 + lw * 28;
    if (idx < n_p) {
        int64_t gm = idx >> 6, pi = idx & 63;
        float ang = (float)gm * freqs64[pi];
        p_cs[idx * 2 + 0] = cosf(ang);
        p_cs[idx * 2 + 1] = sinf(ang);
        return;
    }
    int64_t j = idx - n_p;
    if (j >= n_hw) return;
    float ang = 0.0f;
    if (j < 8) {
        ang = (float)P * freqs64[j];
    } else if (j < 8 + lh * 28) {
        int64_t r = j - 8, y = r / 28, d = r - y * 28;
        ang = ((float)y - (float)(lh - lh / 2)) * freqs64[8 + d];
    } else {
        int64_t r = j - (8 + lh * 28), x = r / 28, d = r - x * 28;
        ang = ((float)x - (float)(lw - lw / 2)) * freqs64[36 + d];
    }
    hw_cs[j * 2 + 0] = cosf(ang);
    hw_cs[j * 2 + 1] = sinf(ang);
}

__global__ void k_qi_bf16_to_f32(const uint16_t *__restrict__ src, float *__restrict__ dst, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32(src[i]);
}

}  // namespace

void qi_rmsnorm_zc_bf16(const uint16_t *x, const float *w, uint16_t *out, int64_t rows, int64_t D,
                        float eps, hipStream_t stream) {
    k_rmsnorm_zc_bf16<<<rows, 256, 0, stream>>>(x, w, out, D, eps);
}

void qi_modulated_rmsnorm_bf16(const uint16_t *x, const float *scale_p, const float *scale_i,
                               uint16_t *out, int64_t N, int64_t prefix_len, int64_t D,
                               float eps, hipStream_t stream) {
    k_modulated_rmsnorm_bf16<<<N, 256, 0, stream>>>(x, scale_p, scale_i, out, prefix_len, D, eps);
}

void qi_gated_residual_bf16(uint16_t *x, const uint16_t *y, const float *gate_p, const float *gate_i,
                            int64_t N, int64_t prefix_len, int64_t D, hipStream_t stream) {
    k_gated_residual_bf16<<<N, 256, 0, stream>>>(x, y, gate_p, gate_i, prefix_len, D);
}

void qi_gated_res_modnorm_pack_f16_d4096(uint16_t *x, const uint16_t *y,
                                         const float *gate_p, const float *gate_i,
                                         const float *scale_p, const float *scale_i,
                                         uint16_t *x_packed, int64_t M, int64_t prefix_len,
                                         float eps, hipStream_t stream) {
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    k_gated_res_modnorm_pack_f16_d4096<<<(unsigned)R_pad, 256, 0, stream>>>(
        x, y, gate_p, gate_i, scale_p, scale_i, x_packed, M, R_pad, prefix_len, eps);
}

void qi_modnorm_pack_f16_d4096(const uint16_t *x, const float *scale_p, const float *scale_i,
                               uint16_t *x_packed, int64_t M, int64_t prefix_len,
                               float eps, hipStream_t stream) {
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    k_modnorm_pack_f16_d4096<<<(unsigned)R_pad, 256, 0, stream>>>(
        x, scale_p, scale_i, x_packed, M, R_pad, prefix_len, eps);
}

__global__ void k_qi_init_rope_freqs_3axis(float *__restrict__ fq, float theta) {
    int p = (int)threadIdx.x;
    if (p >= 64) return;
    int local = (p < 8) ? p : ((p < 36) ? (p - 8) : (p - 36));
    int axis_d = (p < 8) ? 16 : 56;
    fq[p] = 1.0f / powf(theta, (float)(2 * local) / (float)axis_d);
}

void qi_init_rope_freqs_3axis(float *freqs64, float theta, hipStream_t stream) {
    k_qi_init_rope_freqs_3axis<<<1, 64, 0, stream>>>(freqs64, theta);
}

void qi_build_rope_factored_3axis(int64_t P, int64_t lh, int64_t lw, const float *freqs64,
                                  float *p_cs, float *hw_cs, hipStream_t stream) {
    int64_t tot = P * 64 + 8 + lh * 28 + lw * 28;
    k_qi_build_rope_factored_3axis<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(P, lh, lw, freqs64, p_cs, hw_cs);
}

void qi_bf16_to_f32(const uint16_t *src, float *dst, int64_t n, hipStream_t stream) {
    k_qi_bf16_to_f32<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(src, dst, n);
}

bool qi_linear_q8_norm_rope_3axis(const uint16_t *x_packed,
                                  const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                                  const float *norm_w, const float *pos3, const float *freqs64,
                                  uint16_t *out, uint16_t *cache_out,
                                  uint16_t *expand_ws, size_t expand_ws_bytes,
                                  int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                                  float eps, bool panel16, hipStream_t stream, bool hkvd,
                                  const float *p_cs, const float *hw_cs,
                                  int64_t rope_lh, int64_t rope_lw) {
    if (M < 512 || (N % 128) != 0 || (K % 64) != 0 || expand_ws_bytes < (size_t)N * (size_t)K * 2) return false;
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const int64_t rows = (N >> 4) * (K >> 5) * 16;
    if (panel16)
        k_qi_expand_single_q8_g64<true, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, 0, N, N, K);
    else
        k_qi_expand_single_q8_g64<false, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, 0, N, N, K);
    dim3 g((unsigned)(N / 128), (unsigned)((M + 127) / 128));
    if (hkvd) {
        if (M % 128 == 0)
            k_qi_wmma_4x4_norm_rope_3axis<true, true><<<g, 128, 0, stream>>>(
                x_packed, expand_ws, norm_w, pos3, freqs64, p_cs, hw_cs, rope_lh, rope_lw, out, cache_out, M, R_pad, N, K, prefix_len, eps);
        else
            k_qi_wmma_4x4_norm_rope_3axis<false, true><<<g, 128, 0, stream>>>(
                x_packed, expand_ws, norm_w, pos3, freqs64, p_cs, hw_cs, rope_lh, rope_lw, out, cache_out, M, R_pad, N, K, prefix_len, eps);
    } else {
        if (M % 128 == 0)
            k_qi_wmma_4x4_norm_rope_3axis<true, false><<<g, 128, 0, stream>>>(
                x_packed, expand_ws, norm_w, pos3, freqs64, p_cs, hw_cs, rope_lh, rope_lw, out, cache_out, M, R_pad, N, K, prefix_len, eps);
        else
            k_qi_wmma_4x4_norm_rope_3axis<false, false><<<g, 128, 0, stream>>>(
                x_packed, expand_ws, norm_w, pos3, freqs64, p_cs, hw_cs, rope_lh, rope_lw, out, cache_out, M, R_pad, N, K, prefix_len, eps);
    }
    return true;
}

bool qi_linear_q8_store_hkvd(const uint16_t *x_packed,
                             const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                             uint16_t *out, uint16_t *cache_out,
                             uint16_t *expand_ws, size_t expand_ws_bytes,
                             int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                             bool panel16, hipStream_t stream) {
    if (M < 512 || (N % 128) != 0 || (K % 64) != 0 || expand_ws_bytes < (size_t)N * (size_t)K * 2) return false;
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const int64_t rows = (N >> 4) * (K >> 5) * 16;
    if (panel16)
        k_qi_expand_single_q8_g64<true, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, 0, N, N, K);
    else
        k_qi_expand_single_q8_g64<false, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, 0, N, N, K);
    dim3 g((unsigned)((M + 127) / 128), (unsigned)(N / 128));
    if (M % 128 == 0)
        k_qi_wmma_4x4_store_hkvd<true><<<g, 128, 0, stream>>>(x_packed, expand_ws, out, cache_out, M, R_pad, N, K, prefix_len);
    else
        k_qi_wmma_4x4_store_hkvd<false><<<g, 128, 0, stream>>>(x_packed, expand_ws, out, cache_out, M, R_pad, N, K, prefix_len);
    return true;
}

bool qi_linear_q8_gated_residual(const uint16_t *x_packed,
                                 const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                                 uint16_t *x_inout, const float *gate_p, const float *gate_i,
                                 uint16_t *expand_ws, size_t expand_ws_bytes,
                                 int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                                 bool panel16, hipStream_t stream) {
    if (M < 512 || (N % 128) != 0 || (K % 64) != 0 || expand_ws_bytes < (size_t)(128 * K) * 2) return false;
    int64_t max_ns = (int64_t)(expand_ws_bytes / ((size_t)K * 2)) & ~int64_t(127);
    if (max_ns < 128) return false;
    const int64_t n_strips = (N + max_ns - 1) / max_ns;
    int64_t strip_n = (((N + n_strips - 1) / n_strips) + 127) & ~int64_t(127);
    if (strip_n > max_ns) strip_n = max_ns;
    const int64_t m_blks = (M + 127) / 128;
    if ((strip_n / 128) * m_blks < 120) return false;
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const bool full_m = (M % 128 == 0);
    const bool use_sw2 = (N <= 4096 && K >= 8192);
    for (int64_t n0 = 0; n0 < N; n0 += strip_n) {
        const int64_t cur = (n0 + strip_n <= N) ? strip_n : (N - n0);
        const int64_t rows = (cur >> 4) * (K >> 5) * 16;
        const bool nt_codes = (N * K <= (16ll << 20));
        if (panel16) {
            if (nt_codes) k_qi_expand_single_q8_g64<true, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, n0, cur, N, K);
            else          k_qi_expand_single_q8_g64<true, false><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, n0, cur, N, K);
        } else {
            if (nt_codes) k_qi_expand_single_q8_g64<false, true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, n0, cur, N, K);
            else          k_qi_expand_single_q8_g64<false, false><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(w_q, w_s, w_m, expand_ws, n0, cur, N, K);
        }
        dim3 g((unsigned)(cur / 128), (unsigned)m_blks);
        if (full_m) {
            if (use_sw2) k_qi_wmma_4x4_gated_res<2, 16, true><<<g, 128, 0, stream>>>(x_packed, expand_ws, x_inout, gate_p, gate_i, M, R_pad, N, n0, cur, K, prefix_len);
            else         k_qi_wmma_4x4_gated_res<0,  0, true><<<g, 128, 0, stream>>>(x_packed, expand_ws, x_inout, gate_p, gate_i, M, R_pad, N, n0, cur, K, prefix_len);
        } else {
            if (use_sw2) k_qi_wmma_4x4_gated_res<2, 16, false><<<g, 128, 0, stream>>>(x_packed, expand_ws, x_inout, gate_p, gate_i, M, R_pad, N, n0, cur, K, prefix_len);
            else         k_qi_wmma_4x4_gated_res<0,  0, false><<<g, 128, 0, stream>>>(x_packed, expand_ws, x_inout, gate_p, gate_i, M, R_pad, N, n0, cur, K, prefix_len);
        }
    }
    return true;
}

void qi_gelu_tanh_bf16(const uint16_t *x, uint16_t *out, int64_t n, hipStream_t stream) {
    k_gelu_tanh_bf16<<<(n + 255) / 256, 256, 0, stream>>>(x, out, n);
}

void qi_silu_bf16(const uint16_t *x, uint16_t *out, int64_t n, hipStream_t stream) {
    k_silu_bf16<<<(n + 255) / 256, 256, 0, stream>>>(x, out, n);
}

void qi_swiglu_sep_bf16(const uint16_t *gate, const uint16_t *proj, uint16_t *out, int64_t n, hipStream_t stream) {
    k_swiglu_sep_bf16<<<(n + 255) / 256, 256, 0, stream>>>(gate, proj, out, n);
}

void qi_timestep_embed_256(float t_img_scaled, uint16_t *out_bf16, hipStream_t stream) {
    k_timestep_embed_256<<<1, 128, 0, stream>>>(t_img_scaled, out_bf16);
}

void qi_unpack_mod_f32(const uint16_t *mod_bf16, int64_t D,
                       float *scale1_i, float *gate1_i, float *scale2_i, float *gate2_i,
                       float *scale1_p, float *gate1_p, float *scale2_p, float *gate2_p,
                       hipStream_t stream) {
    k_unpack_mod_f32<<<(D + 255) / 256, 256, 0, stream>>>(
        mod_bf16, D, scale1_i, gate1_i, scale2_i, gate2_i, scale1_p, gate1_p, scale2_p, gate2_p);
}

void qi_qk_norm_rope_3axis_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                                const float *pos3, int64_t N, int64_t H, float eps, float theta,
                                hipStream_t stream) {
    int64_t blocks = (N * H + 3) / 4;
    k_qk_norm_rope_3axis_bf16<<<blocks, 128, 0, stream>>>(q, k, wq, wk, pos3, N, H, eps, theta);
}

void qi_block_causal_attn_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               const uint16_t *cache_k, const uint16_t *cache_v,
                               uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                               bool prefix_cached, hipStream_t stream) {
    int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    dim3 grid((unsigned)((q_total + 31) / 32), (unsigned)H);
    k_block_causal_attn_wmma_bf16<<<grid, 128, 0, stream>>>(
        q, k, v, cache_k, cache_v, out, prefix_len, img_len, H, prefix_cached);
}

void qi_block_causal_attn_bf16_ref(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                   const uint16_t *cache_k, const uint16_t *cache_v,
                                   uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                                   bool prefix_cached, hipStream_t stream) {
    int64_t q_total = prefix_cached ? img_len : (prefix_len + img_len);
    dim3 grid((unsigned)((q_total + 3) / 4), (unsigned)H);
    k_block_causal_attn_bf16<<<grid, 128, 0, stream>>>(
        q, k, v, cache_k, cache_v, out, prefix_len, img_len, H, prefix_cached);
}

void qi_pack_q_head_bf16(const uint16_t *q, uint16_t *qh, int64_t N, int64_t H, int64_t h, hipStream_t stream) {
    int64_t tot = N * 16;
    k_qi_pack_q_head_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(q, qh, N, H, h);
}

void qi_pack_kv_head_pad_bf16(const uint16_t *ck, const uint16_t *cv,
                              const uint16_t *k, const uint16_t *v,
                              uint16_t *kh, uint16_t *vth,
                              int64_t P, int64_t I, int64_t KV_pad, int64_t H, int64_t h,
                              bool prefix_cached, hipStream_t stream) {
    dim3 grid(128 / 32, (unsigned)(KV_pad / 32));
    k_qi_pack_kv_head_pad_bf16<<<grid, 128, 0, stream>>>(ck, cv, k, v, kh, vth, P, I, KV_pad, H, h, prefix_cached);
}

void qi_softmax_mask_bf16x2(const float *s, uint16_t *p_hi, uint16_t *p_lo,
                            int64_t m0, int64_t ms, int64_t P, int64_t KV_valid, int64_t KV_pad,
                            bool prefix_cached, float scale, hipStream_t stream) {
    if (KV_pad <= 5120) {
        k_qi_softmax_mask_1pass_bf16x2<<<ms, 256, 0, stream>>>(s, p_hi, p_lo, m0, ms, P, KV_valid, KV_pad, prefix_cached, scale);
    } else {
        k_qi_softmax_mask_bf16x2<<<ms, 256, 0, stream>>>(s, p_hi, p_lo, m0, ms, P, KV_valid, KV_pad, prefix_cached, scale);
    }
}

void qi_unpack_o_sum2_bf16(const float *oh, const float *ol, uint16_t *out,
                           int64_t m0, int64_t ms, int64_t H, int64_t h, hipStream_t stream) {
    int64_t tot = ms * 16;
    k_qi_unpack_o_sum2_bf16<<<(tot + 255) / 256, 256, 0, stream>>>(oh, ol, out, m0, ms, H, h);
}

void qi_flash_attn_8w_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                             const uint16_t *cache_k, const uint16_t *cache_v,
                             uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                             bool prefix_cached, hipStream_t stream) {
    if (!prefix_cached && prefix_len > 0 && img_len > 0) {
        const int64_t stride = prefix_len * H * 128;
        dim3 grid_p((unsigned)((prefix_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_bf16x2<<<grid_p, 256, 0, stream>>>(q, k, v, nullptr, nullptr, out, prefix_len, 0, H, false);
        dim3 grid_i((unsigned)((img_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_fast_bf16x2<false><<<grid_i, 256, 0, stream>>>(
            q + stride, k + stride, v + stride, k, v, out + stride, prefix_len, img_len, H, 0, 0, 0);
        return;
    }
    if (prefix_cached) {
        dim3 grid((unsigned)((img_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_fast_bf16x2<false><<<grid, 256, 0, stream>>>(
            q, k, v, cache_k, cache_v, out, prefix_len, img_len, H, 0, 0, 0);
        return;
    }
    const int64_t q_total = prefix_len + img_len;
    dim3 grid((unsigned)((q_total + 127) / 128), (unsigned)H);
    k_qi_flash_attn_8w_bf16x2<<<grid, 256, 0, stream>>>(q, k, v, cache_k, cache_v, out, prefix_len, img_len, H, false);
}

void qi_flash_attn_8w_pack_f16_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                      const uint16_t *cache_k, const uint16_t *cache_v,
                                      uint16_t *prefix_tmp_bf16, uint16_t *x_packed_out,
                                      int64_t prefix_len, int64_t img_len, int64_t H,
                                      bool prefix_cached, hipStream_t stream) {
    if (prefix_cached) {
        const int64_t R_pad = (img_len + 15) & ~int64_t(15);
        dim3 grid((unsigned)((img_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_fast_bf16x2<true><<<grid, 256, 0, stream>>>(
            q, k, v, cache_k, cache_v, x_packed_out, prefix_len, img_len, H, 0, R_pad, img_len);
        return;
    }
    const int64_t M_total = prefix_len + img_len;
    const int64_t R_pad = (M_total + 15) & ~int64_t(15);
    const int64_t K = H * 128;
    const int64_t stride = prefix_len * K;
    if (prefix_len > 0) {
        dim3 grid_p((unsigned)((prefix_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_bf16x2<<<grid_p, 256, 0, stream>>>(
            q, k, v, nullptr, nullptr, prefix_tmp_bf16, prefix_len, 0, H, false);
        int64_t tot_p = prefix_len * K;
        k_qi_pack_prefix_rows_f16<<<(unsigned)((tot_p + 255) / 256), 256, 0, stream>>>(
            prefix_tmp_bf16, x_packed_out, prefix_len, R_pad, K);
    }
    if (img_len > 0) {
        dim3 grid_i((unsigned)(((R_pad - prefix_len) + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_fast_bf16x2<true><<<grid_i, 256, 0, stream>>>(
            q + stride, k + stride, v + stride, k, v, x_packed_out, prefix_len, img_len, H, prefix_len, R_pad, M_total);
    }
}

void qi_flash_attn_8w_pack_f16_hkvd_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                           const uint16_t *cache_k, const uint16_t *cache_v,
                                           uint16_t *prefix_tmp_bf16, uint16_t *x_packed_out,
                                           int64_t prefix_len, int64_t img_len, int64_t H,
                                           bool prefix_cached, hipStream_t stream) {
    if (prefix_cached) {
        const int64_t R_pad = (img_len + 15) & ~int64_t(15);
        dim3 grid((unsigned)((img_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2<false><<<grid, 256, 0, stream>>>(
            q, k, v, cache_k, cache_v, x_packed_out, prefix_len, img_len, H, R_pad);
        return;
    }
    const int64_t M_total = prefix_len + img_len;
    const int64_t R_pad = (M_total + 15) & ~int64_t(15);
    const int64_t K = H * 128;
    const int64_t h_stride = M_total * 128;
    const int64_t p_off = prefix_len * 128;
    if (prefix_len > 0) {
        dim3 grid_p((unsigned)((prefix_len + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_bf16x2<true><<<grid_p, 256, 0, stream>>>(
            q, k, v, nullptr, nullptr, prefix_tmp_bf16, prefix_len, 0, H, false, h_stride);
        int64_t tot_p = prefix_len * K;
        k_qi_pack_prefix_rows_f16<<<(unsigned)((tot_p + 255) / 256), 256, 0, stream>>>(
            prefix_tmp_bf16, x_packed_out, prefix_len, R_pad, K);
    }
    if (img_len > 0) {
        dim3 grid_i((unsigned)(((R_pad - prefix_len) + 127) / 128), (unsigned)H);
        k_qi_flash_attn_8w_cached_hkvd_pack_bf16x2<false, true><<<grid_i, 256, 0, stream>>>(
            q, k, v, nullptr, nullptr, x_packed_out, prefix_len, img_len, H, R_pad);
    }
}

void vae_pack_conv3x3_w_bf16(const uint16_t *w_src, uint16_t *w_pk, int64_t Cin, int64_t Cout, hipStream_t stream) {
    int64_t total = ((Cout + 15) >> 4) * (Cin >> 4) * 9 * 256;
    k_vae_pack_conv3x3_w_bf16<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w_src, w_pk, Cin, Cout);
}

void vae_conv3x3_direct_pk_bf16x2_f32(const float *x, const uint16_t *w_pk, const float *bias, float *out,
                                      int64_t Cin, int64_t Cout, int64_t H, int64_t W, hipStream_t stream) {
    if (Cout >= 144 && (Cout % 144 == 0) && (Cin % 16 == 0) && H > 512 && (H % 4 == 0) && (W % 32 == 0)) {
        dim3 g((unsigned)(Cout / 144), (unsigned)(W / 32), (unsigned)(H / 4));
        k_vae_conv3x3_direct_pk_v2_4x2_tw32_pw_bf16x2_f32<9><<<g, 256, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    } else if (Cout >= 144 && (Cout % 144 == 0) && (Cin % 16 == 0) && H >= 64 && H <= 512 && (H % 8 == 0) && (W % 16 == 0)) {
        dim3 g((unsigned)(Cout / 144), (unsigned)(W / 16), (unsigned)(H / 8));
        k_vae_conv3x3_direct_pk_v2_8w1r_pw_bf16x2_f32<9><<<g, 256, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    } else if (Cout == 144 && H >= 256) {
        dim3 g(1, (unsigned)((W + 15) / 16), (unsigned)((H + 3) / 4));
        k_vae_conv3x3_direct_pk_v2_4w1r_bf16x2_f32<9><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    } else if (Cout >= 288 && Cout <= 576 && (Cout % 96 == 0) && H >= 256) {
        dim3 g((unsigned)((Cout + 95) / 96), (unsigned)((W + 15) / 16), (unsigned)((H + 7) / 8));
        k_vae_conv3x3_direct_pk_v2_bf16x2_f32<6, true><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    } else if (Cout >= 288 && (Cout % 64 == 0 || Cout >= 512)) {
        dim3 g((unsigned)((Cout + 63) / 64), (unsigned)((W + 15) / 16), (unsigned)((H + 7) / 8));
        k_vae_conv3x3_direct_pk_v2_bf16x2_f32<4, false><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    } else {
        dim3 g((unsigned)((Cout + 47) / 48), (unsigned)((W + 15) / 16), (unsigned)((H + 7) / 8));
        k_vae_conv3x3_direct_pk_v2_bf16x2_f32<3, false><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, H, W);
    }
}

void vae_pack_conv1x1_w_bf16(const uint16_t *w_src, uint16_t *w_pk, int64_t Cin, int64_t Cout, hipStream_t stream) {
    int64_t total = ((Cout + 15) >> 4) * (Cin >> 4) * 256;
    k_vae_pack_conv1x1_w_bf16<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(w_src, w_pk, Cin, Cout);
}

void vae_conv1x1_direct_pk_bf16x2_f32(const float *x, const uint16_t *w_pk, const float *bias, float *out,
                                      int64_t Cin, int64_t Cout, int64_t H, int64_t W, hipStream_t stream) {
    int64_t HW = H * W;
    dim3 g((unsigned)((Cout + 63) / 64), (unsigned)((HW + 63) / 64));
    if ((HW & 63) == 0 && (Cin & 15) == 0 && ((reinterpret_cast<uintptr_t>(x) & 15) == 0)) {
        k_vae_conv1x1_direct_pk_pw_bf16x2_f32<4><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, HW);
    } else {
        k_vae_conv1x1_direct_pk_bf16x2_f32<4><<<g, 128, 0, stream>>>(x, w_pk, bias, out, Cin, Cout, HW);
    }
}

bool qi_gate_up_swiglu_pack_q8_f16(const uint16_t *x_packed_in,
                                   const uint8_t *g_q, const uint16_t *g_s, const uint16_t *g_m,
                                   const uint8_t *u_q, const uint16_t *u_s, const uint16_t *u_m,
                                   uint16_t *x_packed_out, uint16_t *expand_ws, size_t expand_ws_bytes,
                                   int64_t M, int64_t N, int64_t K, bool panel16, hipStream_t stream) {
    if (M < 512 || N < 64 || (N % 64) != 0 || K < 128 || (K % 64) != 0) return false;
    int64_t max_ns = (int64_t)(expand_ws_bytes / ((size_t)K * 4)) & ~int64_t(63);
    if (max_ns < 64) return false;
    const int64_t n_strips = (N + max_ns - 1) / max_ns;
    int64_t strip_n = (((N + n_strips - 1) / n_strips) + 63) & ~int64_t(63);
    if (strip_n > max_ns) strip_n = max_ns;
    const int64_t R_pad = (M + 15) & ~int64_t(15);
    const bool full_m = (M % 128 == 0);
    for (int64_t n0 = 0; n0 < N; n0 += strip_n) {
        const int64_t cur = (n0 + strip_n <= N) ? strip_n : (N - n0);
        const int64_t rows = ((2 * cur) >> 4) * (K >> 5) * 16;
        if (panel16)
            k_qi_expand_gu_q8_g64<true><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(
                g_q, g_s, g_m, u_q, u_s, u_m, expand_ws, n0, cur, N, K);
        else
            k_qi_expand_gu_q8_g64<false><<<(unsigned)((rows + 255) / 256), 256, 0, stream>>>(
                g_q, g_s, g_m, u_q, u_s, u_m, expand_ws, n0, cur, N, K);
        dim3 g((unsigned)(cur / 64), (unsigned)((M + 127) / 128));
        if (full_m)
            k_qi_gate_up_swiglu_pack_4x4<true><<<g, 128, 0, stream>>>(x_packed_in, expand_ws, x_packed_out, M, R_pad, N, n0, cur, K);
        else
            k_qi_gate_up_swiglu_pack_4x4<false><<<g, 128, 0, stream>>>(x_packed_in, expand_ws, x_packed_out, M, R_pad, N, n0, cur, K);
    }
    return true;
}

void qi_pack_latent_bf16(const float *z_nchw, uint16_t *tok_bf16, int64_t C, int64_t H, int64_t W,
                         hipStream_t stream) {
    int64_t n = C * H * W;
    k_pack_latent_bf16<<<(n + 255) / 256, 256, 0, stream>>>(z_nchw, tok_bf16, C, H * W);
}

void qi_unpack_latent_f32(const uint16_t *tok_bf16, float *z_nchw, int64_t C, int64_t H, int64_t W,
                          hipStream_t stream) {
    int64_t n = C * H * W;
    k_unpack_latent_f32<<<(n + 255) / 256, 256, 0, stream>>>(tok_bf16, z_nchw, C, H * W);
}

void qi_euler_step_f32(float *z, const float *v, float dt, int64_t n, hipStream_t stream) {
    k_euler_step_f32<<<(n + 255) / 256, 256, 0, stream>>>(z, v, dt, n);
}

void q3vl_embed_lookup_bf16(const int32_t *ids, const uint16_t *embed, uint16_t *out,
                            int64_t T, int64_t D, hipStream_t stream) {
    k_embed_lookup_bf16<<<T, 256, 0, stream>>>(ids, embed, out, D);
}

void q3vl_qk_norm_rope_1d_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                               int64_t T, int64_t Hq, int64_t Hkv, float eps, float theta,
                               hipStream_t stream) {
    int64_t blocks = (T * (Hq + Hkv) + 3) / 4;
    k_q3vl_qk_norm_rope_bf16<<<blocks, 128, 0, stream>>>(q, k, wq, wk, T, Hq, Hkv, eps, theta);
}

void q3vl_causal_gqa_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *out,
                          int64_t T, int64_t Hq, int64_t Hkv, hipStream_t stream) {
    dim3 grid((T + 3) / 4, Hq);
    k_q3vl_causal_gqa_bf16<<<grid, 128, 0, stream>>>(q, k, v, out, T, Hq, Hkv);
}

void q3vl_add_inplace_bf16(uint16_t *x, const uint16_t *y, int64_t n, hipStream_t stream) {
    k_add_inplace_bf16<<<(n + 255) / 256, 256, 0, stream>>>(x, y, n);
}

void vae_rmsnorm_2d_f32(const float *x, const float *gamma, float *out,
                        int64_t C, int64_t H, int64_t W, float eps, bool apply_silu, hipStream_t stream) {
    int64_t HW = H * W;
    const bool use_f4 = ((HW & 3) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(out) & 15) == 0);
    const bool use_nt = (C * HW * 4 > (16ll << 20));
    if (C == 144) {
        if (use_f4) {
            int64_t HW4 = HW >> 2;
            unsigned g = (unsigned)((HW4 + 31) / 32);
            if (apply_silu) {
                if (use_nt) k_vae_rmsnorm_2d_1pass_f4_f32<4, 36, true, true><<<g, 128, 0, stream>>>(x, gamma, out, HW4, eps);
                else        k_vae_rmsnorm_2d_1pass_f4_f32<4, 36, true, false><<<g, 128, 0, stream>>>(x, gamma, out, HW4, eps);
            } else {
                if (use_nt) k_vae_rmsnorm_2d_1pass_f4_f32<4, 36, false, true><<<g, 128, 0, stream>>>(x, gamma, out, HW4, eps);
                else        k_vae_rmsnorm_2d_1pass_f4_f32<4, 36, false, false><<<g, 128, 0, stream>>>(x, gamma, out, HW4, eps);
            }
        } else if (apply_silu)
            k_vae_rmsnorm_2d_1pass_f32<4, 36, true><<<(unsigned)((HW + 31) / 32), 128, 0, stream>>>(x, gamma, out, HW, eps);
        else
            k_vae_rmsnorm_2d_1pass_f32<4, 36, false><<<(unsigned)((HW + 31) / 32), 128, 0, stream>>>(x, gamma, out, HW, eps);
    } else if (C == 288) {
        if (use_f4) {
            int64_t HW4 = HW >> 2;
            unsigned g = (unsigned)((HW4 + 31) / 32);
            if (apply_silu) {
                if (use_nt) k_vae_rmsnorm_2d_1pass_f4_f32<8, 36, true, true><<<g, 256, 0, stream>>>(x, gamma, out, HW4, eps);
                else        k_vae_rmsnorm_2d_1pass_f4_f32<8, 36, true, false><<<g, 256, 0, stream>>>(x, gamma, out, HW4, eps);
            } else {
                if (use_nt) k_vae_rmsnorm_2d_1pass_f4_f32<8, 36, false, true><<<g, 256, 0, stream>>>(x, gamma, out, HW4, eps);
                else        k_vae_rmsnorm_2d_1pass_f4_f32<8, 36, false, false><<<g, 256, 0, stream>>>(x, gamma, out, HW4, eps);
            }
        } else if (apply_silu)
            k_vae_rmsnorm_2d_1pass_f32<8, 36, true><<<(unsigned)((HW + 31) / 32), 256, 0, stream>>>(x, gamma, out, HW, eps);
        else
            k_vae_rmsnorm_2d_1pass_f32<8, 36, false><<<(unsigned)((HW + 31) / 32), 256, 0, stream>>>(x, gamma, out, HW, eps);
    } else if (use_f4) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 255) / 256);
        if (apply_silu) {
            if (use_nt) k_vae_rmsnorm_2d_2pass_f4_f32<true, true><<<g, 256, 0, stream>>>(x, gamma, out, C, HW4, eps);
            else        k_vae_rmsnorm_2d_2pass_f4_f32<true, false><<<g, 256, 0, stream>>>(x, gamma, out, C, HW4, eps);
        } else {
            if (use_nt) k_vae_rmsnorm_2d_2pass_f4_f32<false, true><<<g, 256, 0, stream>>>(x, gamma, out, C, HW4, eps);
            else        k_vae_rmsnorm_2d_2pass_f4_f32<false, false><<<g, 256, 0, stream>>>(x, gamma, out, C, HW4, eps);
        }
    } else {
        k_vae_rmsnorm_2d_f32<<<(HW + 255) / 256, 256, 0, stream>>>(x, gamma, out, C, HW, eps, apply_silu);
    }
}

void vae_conv2d_bf16w_f32(const float *x, const uint16_t *w, const float *bias, float *out,
                          int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                          int64_t kh, int64_t kw, int64_t pad, hipStream_t stream) {
    int64_t total = Cout * H * W;
    k_vae_conv2d_bf16w_f32<<<(total + 255) / 256, 256, 0, stream>>>(x, w, bias, out, Cin, Cout, H, W, kh, kw, pad);
}

void vae_upsample2x_f32(const float *x, float *out, int64_t C, int64_t H, int64_t W, hipStream_t stream) {
    if (((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7) == 0) && C <= 65535 && H <= 65535) {
        dim3 g((unsigned)((W + 255) / 256), (unsigned)H, (unsigned)C);
        k_vae_upsample2x_f2_f32<<<g, 256, 0, stream>>>(x, out, H, 0, H, W);
        return;
    }
    int64_t total = C * (H * 2) * (W * 2);
    k_vae_upsample2x_f32<<<(total + 255) / 256, 256, 0, stream>>>(x, out, C, H, W);
}

void vae_upsample2x_strip_f32(const float *x, float *out, int64_t C, int64_t H_src,
                              int64_t y_src0, int64_t H_strip, int64_t W, hipStream_t stream) {
    if (((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(out) & 7) == 0) && C <= 65535 && H_strip <= 65535) {
        dim3 g((unsigned)((W + 255) / 256), (unsigned)H_strip, (unsigned)C);
        k_vae_upsample2x_f2_f32<<<g, 256, 0, stream>>>(x, out, H_src, y_src0, H_strip, W);
        return;
    }
    int64_t total = C * (H_strip * 2) * (W * 2);
    k_vae_upsample2x_strip_f32<<<(total + 255) / 256, 256, 0, stream>>>(x, out, C, H_src, y_src0, H_strip, W);
}

void vae_dup_up2x_add_f32(const float *x, float *out, int64_t Cin, int64_t Cout,
                          int64_t H, int64_t W, int64_t factor_t, hipStream_t stream) {
    if (((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(x) & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
        Cout <= 65535 && (H * 2) <= 65535) {
        dim3 g((unsigned)(((W >> 1) + 127) / 128), (unsigned)(H * 2), (unsigned)Cout);
        k_vae_dup_up2x_add_f4_f32<<<g, 128, 0, stream>>>(x, out, Cin, Cout, H, 0, H, W, factor_t);
        return;
    }
    int64_t total = Cout * (H * 2) * (W * 2);
    k_vae_dup_up2x_add_f32<<<(total + 255) / 256, 256, 0, stream>>>(x, out, Cin, Cout, H, W, factor_t);
}

void vae_dup_up2x_add_strip_f32(const float *x, float *out, int64_t Cin, int64_t Cout,
                                int64_t H_src, int64_t y_src0, int64_t H_strip, int64_t W,
                                int64_t factor_t, hipStream_t stream) {
    if (((W & 1) == 0) && ((reinterpret_cast<uintptr_t>(x) & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15) == 0) &&
        Cout <= 65535 && (H_strip * 2) <= 65535) {
        dim3 g((unsigned)(((W >> 1) + 127) / 128), (unsigned)(H_strip * 2), (unsigned)Cout);
        k_vae_dup_up2x_add_f4_f32<<<g, 128, 0, stream>>>(x, out, Cin, Cout, H_src, y_src0, H_strip, W, factor_t);
        return;
    }
    int64_t total = Cout * (H_strip * 2) * (W * 2);
    k_vae_dup_up2x_add_strip_f32<<<(total + 255) / 256, 256, 0, stream>>>(x, out, Cin, Cout, H_src, y_src0, H_strip, W, factor_t);
}

void vae_dup_up2x_add_rmsnorm_2d_f32(const float *stage_in, float *upc,
                                     const float *gamma, float *norm_out,
                                     int64_t Cin, int64_t Cout, int64_t H_src,
                                     int64_t y_src0, int64_t H_strip, int64_t W_src,
                                     int64_t factor_t, float eps, hipStream_t stream) {
    const int64_t H2 = H_strip * 2, W2 = W_src * 2, HW = H2 * W2;
    const bool ok_f4 = ((W_src & 1) == 0) && ((reinterpret_cast<uintptr_t>(stage_in) & 7) == 0) &&
                       ((reinterpret_cast<uintptr_t>(upc) & 15) == 0) &&
                       ((reinterpret_cast<uintptr_t>(norm_out) & 15) == 0);
    const bool use_nt = (Cout * HW * 4 > (16ll << 20));
    if (ok_f4 && Cout == 288 && Cin == 576 && factor_t == 1) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 31) / 32);
        if (use_nt) k_vae_dup_up2x_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, true><<<g, 256, 0, stream>>>(stage_in, upc, gamma, norm_out, H_src, y_src0, H_strip, W_src, eps);
        else        k_vae_dup_up2x_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, false><<<g, 256, 0, stream>>>(stage_in, upc, gamma, norm_out, H_src, y_src0, H_strip, W_src, eps);
    } else if (ok_f4) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 255) / 256);
        if (use_nt) k_vae_dup_up2x_add_rmsnorm_2d_2pass_f4_f32<true><<<g, 256, 0, stream>>>(stage_in, upc, gamma, norm_out, Cin, Cout, H_src, y_src0, H_strip, W_src, factor_t, eps);
        else        k_vae_dup_up2x_add_rmsnorm_2d_2pass_f4_f32<false><<<g, 256, 0, stream>>>(stage_in, upc, gamma, norm_out, Cin, Cout, H_src, y_src0, H_strip, W_src, factor_t, eps);
    } else {
        vae_dup_up2x_add_strip_f32(stage_in, upc, Cin, Cout, H_src, y_src0, H_strip, W_src, factor_t, stream);
        vae_rmsnorm_2d_f32(upc, gamma, norm_out, Cout, H2, W2, eps, true, stream);
    }
}

void vae_add_f32(const float *a, const float *b, float *out, int64_t n, hipStream_t stream) {
    int64_t n4 = (n + 3) / 4;
    k_vae_add_f32<<<(unsigned)((n4 + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

void vae_add_rmsnorm_2d_f32(const float *a, const float *b, float *sum_out,
                            const float *gamma, float *norm_out,
                            int64_t C, int64_t H, int64_t W, float eps, bool apply_silu, hipStream_t stream,
                            bool write_sum) {
    int64_t HW = H * W;
    const bool use_f4 = ((HW & 3) == 0) && ((reinterpret_cast<uintptr_t>(a) & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(b) & 15) == 0) &&
                        ((reinterpret_cast<uintptr_t>(norm_out) & 15) == 0) &&
                        (!write_sum || ((reinterpret_cast<uintptr_t>(sum_out) & 15) == 0));
    const bool use_nt = (C * HW * 4 > (16ll << 20));
    if (C == 144 && use_f4) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 31) / 32);
        if (apply_silu) {
            if (write_sum) {
                if (use_nt) k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, true, true, true><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
                else        k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, true, true, false><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            } else {
                if (use_nt) k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, true, false, true><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
                else        k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, true, false, false><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            }
        } else {
            if (write_sum) k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, false, true, false><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            else           k_vae_add_rmsnorm_2d_1pass_f4_f32<4, 36, false, false, false><<<g, 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
        }
    } else if (C == 288 && use_f4) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 31) / 32);
        if (apply_silu) {
            if (write_sum) {
                if (use_nt) k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, true, true><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
                else        k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, true, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            } else {
                if (use_nt) k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, false, true><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
                else        k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, true, false, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            }
        } else {
            if (write_sum) k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, false, true, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
            else           k_vae_add_rmsnorm_2d_1pass_f4_f32<8, 36, false, false, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW4, eps);
        }
    } else if (C == 144 && write_sum) {
        if (apply_silu)
            k_vae_add_rmsnorm_2d_1pass_f32<4, 36, true><<<(unsigned)((HW + 31) / 32), 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW, eps);
        else
            k_vae_add_rmsnorm_2d_1pass_f32<4, 36, false><<<(unsigned)((HW + 31) / 32), 128, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW, eps);
    } else if (C == 288 && write_sum) {
        if (apply_silu)
            k_vae_add_rmsnorm_2d_1pass_f32<8, 36, true><<<(unsigned)((HW + 31) / 32), 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW, eps);
        else
            k_vae_add_rmsnorm_2d_1pass_f32<8, 36, false><<<(unsigned)((HW + 31) / 32), 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, HW, eps);
    } else if (use_f4 && write_sum) {
        int64_t HW4 = HW >> 2;
        unsigned g = (unsigned)((HW4 + 255) / 256);
        if (apply_silu) {
            if (use_nt) k_vae_add_rmsnorm_2d_2pass_f4_f32<true, true><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, C, HW4, eps);
            else        k_vae_add_rmsnorm_2d_2pass_f4_f32<true, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, C, HW4, eps);
        } else {
            if (use_nt) k_vae_add_rmsnorm_2d_2pass_f4_f32<false, true><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, C, HW4, eps);
            else        k_vae_add_rmsnorm_2d_2pass_f4_f32<false, false><<<g, 256, 0, stream>>>(a, b, sum_out, gamma, norm_out, C, HW4, eps);
        }
    } else {
        vae_add_f32(a, b, sum_out, C * HW, stream);
        vae_rmsnorm_2d_f32(sum_out, gamma, norm_out, C, H, W, eps, apply_silu, stream);
    }
}

void vae_mid_attn_f32(const float *qkv, float *out, int64_t C, int64_t HW, hipStream_t stream) {
    k_vae_mid_attn_f32<<<HW, 256, 0, stream>>>(qkv, out, C, HW);
}

void vae_pad_w_bf16(const uint16_t *w, uint16_t *w_pad, int64_t Cout, int64_t K_raw, int64_t K_pad, hipStream_t stream) {
    int64_t n = Cout * K_pad;
    k_vae_pad_w_bf16<<<(n + 255) / 256, 256, 0, stream>>>(w, w_pad, Cout, K_raw, K_pad);
}

void vae_im2col_f32_to_bf16x2(const float *x, uint16_t *col_hi, uint16_t *col_lo,
                              int64_t Cin, int64_t H, int64_t W,
                              int64_t kh, int64_t kw, int64_t pad,
                              int64_t oh0, int64_t sh, int64_t K_pad, hipStream_t stream) {
    int64_t n = sh * W * K_pad;
    k_vae_im2col_f32_to_bf16x2<<<(n + 255) / 256, 256, 0, stream>>>(
        x, col_hi, col_lo, Cin, H, W, kh, kw, pad, oh0, sh, K_pad);
}

void vae_scatter_sum_bias_f32(const float *y_hi, const float *y_lo, const float *bias, float *out,
                              int64_t Cout, int64_t H, int64_t W,
                              int64_t oh0, int64_t sh, hipStream_t stream) {
    int64_t n = sh * W * Cout;
    k_vae_scatter_sum_bias_f32<<<(n + 255) / 256, 256, 0, stream>>>(y_hi, y_lo, bias, out, Cout, H, W, oh0, sh);
}

void vae_qkv_split_bf16x2(const float *qkv, uint16_t *q_hi, uint16_t *q_lo,
                          uint16_t *k_hi, uint16_t *k_lo, uint16_t *vt_hi, uint16_t *vt_lo,
                          int64_t C, int64_t HW, hipStream_t stream) {
    int64_t n = C * HW;
    k_vae_qkv_split_bf16x2<<<(n + 255) / 256, 256, 0, stream>>>(qkv, q_hi, q_lo, k_hi, k_lo, vt_hi, vt_lo, C, HW);
}

void vae_softmax_sum3_bf16x2(const float *s1, const float *s2, const float *s3,
                             uint16_t *p_hi, uint16_t *p_lo, int64_t M, int64_t N,
                             float scale, hipStream_t stream) {
    k_vae_softmax_sum3_bf16x2<<<M, 256, 0, stream>>>(s1, s2, s3, p_hi, p_lo, M, N, scale);
}

void vae_scatter_sum3_f32(const float *o1, const float *o2, const float *o3, float *out,
                          int64_t C, int64_t HW, int64_t m0, int64_t M_strip, hipStream_t stream) {
    int64_t n = M_strip * C;
    k_vae_scatter_sum3_f32<<<(n + 255) / 256, 256, 0, stream>>>(o1, o2, o3, out, C, HW, m0, M_strip);
}

void vae_nchw_to_rgba_u8(const float *x, uint8_t *rgba, int64_t H, int64_t W, hipStream_t stream) {
    int64_t HW = H * W;
    k_vae_nchw_to_rgba_u8<<<(HW + 255) / 256, 256, 0, stream>>>(x, rgba, HW);
}

void vae_nchw_to_rgba_u8_strip(const float *x, uint8_t *rgba, int64_t H_src, int64_t y_src0,
                               int64_t H_out, int64_t y_dst0, int64_t W, hipStream_t stream) {
    int64_t total = H_out * W;
    k_vae_nchw_to_rgba_u8_strip<<<(total + 255) / 256, 256, 0, stream>>>(x, rgba, H_src, y_src0, H_out, y_dst0, W);
}

}  // namespace faf::kernels
