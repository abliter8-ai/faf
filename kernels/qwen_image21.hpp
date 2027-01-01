#pragma once

// Clean-room HIP kernels for Qwen-Image 2.1 Turbo (DiT, 64-ch RGBA VAE decoder, and Qwen3-VL-8B text encoder).
// Engineered for AMD Strix Halo (gfx1151, Wave32, 0 spills, FP32 accumulation, BF16 activations).
// AGPL-3.0; written from scratch against public mathematical specifications.

#include "common/hip_runtime.hpp"
#include <cstdint>

namespace faf::kernels {

// ---- DiT kernels ----

// Zero-centered RMSNorm: out[r, d] = bf16(x[r, d] * rsqrt(mean(x^2) + eps) * (1 + w[d])). w is F32.
void qi_rmsnorm_zc_bf16(const uint16_t *x, const float *w, uint16_t *out, int64_t rows, int64_t D,
                        float eps, hipStream_t stream);

// Modulated RMSNorm (no learned weight): rows [0, prefix_len) use scale_p (t=0), rows [prefix_len, N) use scale_i (t).
// out[r, d] = bf16(rms_norm(x[r, d], eps) * (1 + scale[d])).
void qi_modulated_rmsnorm_bf16(const uint16_t *x, const float *scale_p, const float *scale_i,
                               uint16_t *out, int64_t N, int64_t prefix_len, int64_t D,
                               float eps, hipStream_t stream);

// Gated residual add: x[r, d] = bf16(x[r, d] + gate[d] * y[r, d]), where gate is gate_p (rows < prefix_len) or gate_i.
void qi_gated_residual_bf16(uint16_t *x, const uint16_t *y, const float *gate_p, const float *gate_i,
                            int64_t N, int64_t prefix_len, int64_t D, hipStream_t stream);

// Fused gated residual (in-place x) + LayerNorm(no affine)*(1+scale) + F16 x_packed [KB][R_pad][16] (D=4096).
// Preserves exact BF16 rounding between residual and LayerNorm; zeroes [M, R_pad) tail rows.
void qi_gated_res_modnorm_pack_f16_d4096(uint16_t *x, const uint16_t *y,
                                         const float *gate_p, const float *gate_i,
                                         const float *scale_p, const float *scale_i,
                                         uint16_t *x_packed, int64_t M, int64_t prefix_len,
                                         float eps, hipStream_t stream);

// Single-read LayerNorm(no affine)*(1+scale) + F16 x_packed [KB][R_pad][16] (D=4096).
// Used after fused o_proj/down gated-residual epilogues (halves DRAM traffic vs reading x + y).
void qi_modnorm_pack_f16_d4096(const uint16_t *x, const float *scale_p, const float *scale_i,
                               uint16_t *x_packed, int64_t M, int64_t prefix_len,
                               float eps, hipStream_t stream);

// Precompute 64 3-axis RoPE frequencies on GPU (matches norm_and_rope_head_3axis powf bit-for-bit).
void qi_init_rope_freqs_3axis(float *freqs64, float theta, hipStream_t stream);
// Precompute factored L1-resident 3-axis RoPE (cos,sin) float2 tables once per (P, lh, lw):
//   p_cs  [P * 64] float2 (text rows 0..P-1)
//   hw_cs [8 + lh*28 + lw*28] float2 (28.7 KiB at 1024x1024; 100% L1-resident for cached steps!)
void qi_build_rope_factored_3axis(int64_t P, int64_t lh, int64_t lw, const float *freqs64,
                                  float *p_cs, float *hw_cs, hipStream_t stream);
// Cast BF16 vector -> FP32 on GPU (avoids blocking D2H+sync+H2D on norm_out_scale).
void qi_bf16_to_f32(const uint16_t *src, float *dst, int64_t n, hipStream_t stream);

// Fused Q8 G64 strip-expand WMMA + per-head RMSNorm(128) + 3-axis RoPE (factored L1 tables or pos3/freqs64 fallback).
// Eliminates the full-matrix Q/K read/write pass (~32.8 GB/image). Optionally mirrors [0, P) into cache_out.
bool qi_linear_q8_norm_rope_3axis(const uint16_t *x_packed,
                                  const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                                  const float *norm_w, const float *pos3, const float *freqs64,
                                  uint16_t *out, uint16_t *cache_out,
                                  uint16_t *expand_ws, size_t expand_ws_bytes,
                                  int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                                  float eps, bool panel16, hipStream_t stream, bool hkvd = false,
                                  const float *p_cs = nullptr, const float *hw_cs = nullptr,
                                  int64_t rope_lh = 0, int64_t rope_lw = 0);

// Fused Q8 G64 strip-expand WMMA storing [H, M, 128] contiguous heads (and optional [H, P, 128] cache_v mirror).
bool qi_linear_q8_store_hkvd(const uint16_t *x_packed,
                             const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                             uint16_t *out, uint16_t *cache_out,
                             uint16_t *expand_ws, size_t expand_ws_bytes,
                             int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                             bool panel16, hipStream_t stream);

// Fused Q8 G64 strip-expand WMMA + in-place gated residual: x[m,n] = bf16(x[m,n] + gate[m,n] * bf16(y[m,n])).
// Eliminates proj_out_ and mlp_out_ intermediate DRAM round-trips (~32.3 GB/image).
bool qi_linear_q8_gated_residual(const uint16_t *x_packed,
                                 const uint8_t *w_q, const uint16_t *w_s, const uint16_t *w_m,
                                 uint16_t *x_inout, const float *gate_p, const float *gate_i,
                                 uint16_t *expand_ws, size_t expand_ws_bytes,
                                 int64_t M, int64_t N, int64_t K, int64_t prefix_len,
                                 bool panel16, hipStream_t stream);

// GELU (tanh approximation) in-place or out-of-place on BF16.
void qi_gelu_tanh_bf16(const uint16_t *x, uint16_t *out, int64_t n, hipStream_t stream);

// SiLU on BF16 (e.g. modulation activation or SwiGLU gate).
void qi_silu_bf16(const uint16_t *x, uint16_t *out, int64_t n, hipStream_t stream);

// Split-projection SwiGLU: out[i] = bf16(silu(gate[i]) * proj[i]).
void qi_swiglu_sep_bf16(const uint16_t *gate, const uint16_t *proj, uint16_t *out, int64_t n, hipStream_t stream);

// Fused Q8_G64 Panel16 dual-W WMMA (gate + up) -> SwiGLU (exact qi_swiglu_sep_bf16 rounding) -> F16 x_packed.
// Reuses unmodified wmma_f16_4x4_packed_kloop_3bank via interleaved strip-expand in expand_ws (0 spills, VGPR<=191).
// Eliminates gate, up, and act intermediate buffers (~324 MiB) and 3 kernel launches per layer.
bool qi_gate_up_swiglu_pack_q8_f16(const uint16_t *x_packed_in,
                                   const uint8_t *g_q, const uint16_t *g_s, const uint16_t *g_m,
                                   const uint8_t *u_q, const uint16_t *u_s, const uint16_t *u_m,
                                   uint16_t *x_packed_out, uint16_t *expand_ws, size_t expand_ws_bytes,
                                   int64_t M, int64_t N, int64_t K, bool panel16, hipStream_t stream);

// Sinusoidal timestep embedding (256-dim, [cos, sin]) for 2 timesteps: t_img and 0.0 -> out[2, 256] BF16.
void qi_timestep_embed_256(float t_img_scaled, uint16_t *out_bf16, hipStream_t stream);

// Split modulation [2, 16384] BF16 into 4 FP32 vectors of length 4096 each (scale1, tanh(gate1), scale2, tanh(gate2))
// for both row 0 (image t) and row 1 (prefix t=0).
void qi_unpack_mod_f32(const uint16_t *mod_bf16, int64_t D,
                       float *scale1_i, float *gate1_i, float *scale2_i, float *gate2_i,
                       float *scale1_p, float *gate1_p, float *scale2_p, float *gate2_p,
                       hipStream_t stream);

// Per-head RMSNorm (standard weight w[128] F32) + 3-axis RoPE (16, 56, 56, theta=10000) in-place on [N, H, 128].
// pos3: device float [N, 3] = (t, h, w) coordinates per token.
void qi_qk_norm_rope_3axis_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                                const float *pos3, int64_t N, int64_t H, float eps, float theta,
                                hipStream_t stream);

// Block-causal online-softmax Flash-style attention for Qwen-Image 2.1 (head_dim=128, H=32, FP32 accum).
// Case A (prefix_cached=false): q,k,v,out are [N, H, 128], rows [0, prefix_len) are causal text, rows [prefix_len, N)
//   are bidirectional image attending to [0, N). If cache_k/v != nullptr, stores prefix [0, prefix_len).
// Case B (prefix_cached=true): q,k,v,out are [img_len, H, 128] (image rows only), cache_k/v are [prefix_len, H, 128];
//   image rows attend to all cached prefix rows + all image rows.
void qi_block_causal_attn_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               const uint16_t *cache_k, const uint16_t *cache_v,
                               uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                               bool prefix_cached, hipStream_t stream);
void qi_block_causal_attn_bf16_ref(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                   const uint16_t *cache_k, const uint16_t *cache_v,
                                   uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                                   bool prefix_cached, hipStream_t stream);

// Fast MALL-resident bf16x2 strip attention helpers (reuses faf's 3-bank gfx1151 linear_bf16w_wmma).
void qi_pack_q_head_bf16(const uint16_t *q, uint16_t *qh, int64_t N, int64_t H, int64_t h, hipStream_t stream);
void qi_pack_kv_head_pad_bf16(const uint16_t *ck, const uint16_t *cv,
                              const uint16_t *k, const uint16_t *v,
                              uint16_t *kh, uint16_t *vth,
                              int64_t P, int64_t I, int64_t KV_pad, int64_t H, int64_t h,
                              bool prefix_cached, hipStream_t stream);
void qi_softmax_mask_bf16x2(const float *s, uint16_t *p_hi, uint16_t *p_lo,
                            int64_t m0, int64_t ms, int64_t P, int64_t KV_valid, int64_t KV_pad,
                            bool prefix_cached, float scale, hipStream_t stream);
void qi_unpack_o_sum2_bf16(const float *oh, const float *ol, uint16_t *out,
                           int64_t m0, int64_t ms, int64_t H, int64_t h, hipStream_t stream);

// 8-wave (BR=128, BC=32) FlashAttention-2 bf16x2 (P_hi + P_lo) WMMA, Q+O pinned in registers.
// 0 spills, priv=0, VGPR=240, lds=26.6 KiB, 0-diff cache on==off, ~2.29x faster than opt5 strip-WMMA.
void qi_flash_attn_8w_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                             const uint16_t *cache_k, const uint16_t *cache_v,
                             uint16_t *out, int64_t prefix_len, int64_t img_len, int64_t H,
                             bool prefix_cached, hipStream_t stream);
// Same fast exact bf16x2 attention, writing F16 x_packed [K/16][R_pad][16] directly from O registers
// (skips attn_out_ write/read and eliminates linear_pack_x_f16 across all 256 transformer blocks).
void qi_flash_attn_8w_pack_f16_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                      const uint16_t *cache_k, const uint16_t *cache_v,
                                      uint16_t *prefix_tmp_bf16, uint16_t *x_packed_out,
                                      int64_t prefix_len, int64_t img_len, int64_t H,
                                      bool prefix_cached, hipStream_t stream);
// Same exact bf16x2 FlashAttention-2 reading contiguous [H, KV, 128] Q/K/V and [H, P, 128] cache_k/v.
void qi_flash_attn_8w_pack_f16_hkvd_bf16x2(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                                           const uint16_t *cache_k, const uint16_t *cache_v,
                                           uint16_t *prefix_tmp_bf16, uint16_t *x_packed_out,
                                           int64_t prefix_len, int64_t img_len, int64_t H,
                                           bool prefix_cached, hipStream_t stream);

// Pack NCHW [64, H, W] FP32 -> [H*W, 64] BF16 and unpack back.
void qi_pack_latent_bf16(const float *z_nchw, uint16_t *tok_bf16, int64_t C, int64_t H, int64_t W,
                         hipStream_t stream);
void qi_unpack_latent_f32(const uint16_t *tok_bf16, float *z_nchw, int64_t C, int64_t H, int64_t W,
                          hipStream_t stream);

// Euler step: z[i] += dt * v[i] (FP32).
void qi_euler_step_f32(float *z, const float *v, float dt, int64_t n, hipStream_t stream);

// ---- Qwen3-VL-8B Text Encoder kernels ----

// BF16 embedding row lookup: out[t, d] = embed[ids[t], d].
void q3vl_embed_lookup_bf16(const int32_t *ids, const uint16_t *embed, uint16_t *out,
                            int64_t T, int64_t D, hipStream_t stream);

// Standard per-head RMSNorm + 1D RoPE (rotate_half, theta=5e6) on q [T, Hq, 128] and k [T, Hkv, 128].
void q3vl_qk_norm_rope_1d_bf16(uint16_t *q, uint16_t *k, const float *wq, const float *wk,
                               int64_t T, int64_t Hq, int64_t Hkv, float eps, float theta,
                               hipStream_t stream);

// Exact causal GQA attention (Hq=32, Hkv=8, D=128, FP32 accum, BF16 IO).
void q3vl_causal_gqa_bf16(const uint16_t *q, const uint16_t *k, const uint16_t *v, uint16_t *out,
                          int64_t T, int64_t Hq, int64_t Hkv, hipStream_t stream);

// Residual add in-place: x[i] = bf16(x[i] + y[i]).
void q3vl_add_inplace_bf16(uint16_t *x, const uint16_t *y, int64_t n, hipStream_t stream);

// ---- 64-ch RGBA VAE Decoder kernels (FP32 NCHW activations, BF16 conv weights) ----

// Channel-wise RMSNorm across C for each spatial location (h, w): out[c,h,w] = silu?((x/rms) * gamma[c])
void vae_rmsnorm_2d_f32(const float *x, const float *gamma, float *out,
                        int64_t C, int64_t H, int64_t W, float eps, bool apply_silu, hipStream_t stream);

// Direct 2D Conv (NCHW FP32 input/output, [Cout, Cin, kh, kw] BF16 weights, optional bias F32).
// Handles 1x1 (kh=kw=1, pad=0) and 3x3 (kh=kw=3, pad=1).
void vae_conv2d_bf16w_f32(const float *x, const uint16_t *w, const float *bias, float *out,
                          int64_t Cin, int64_t Cout, int64_t H, int64_t W,
                          int64_t kh, int64_t kw, int64_t pad, hipStream_t stream);

// Fast exact bf16x2 (hi+lo) im2col + scatter epilogue helpers for linear_bf16w_wmma VAE convolutions.
void vae_pad_w_bf16(const uint16_t *w, uint16_t *w_pad, int64_t Cout, int64_t K_raw, int64_t K_pad, hipStream_t stream);
void vae_im2col_f32_to_bf16x2(const float *x, uint16_t *col_hi, uint16_t *col_lo,
                              int64_t Cin, int64_t H, int64_t W,
                              int64_t kh, int64_t kw, int64_t pad,
                              int64_t oh0, int64_t sh, int64_t K_pad, hipStream_t stream);
void vae_scatter_sum_bias_f32(const float *y_hi, const float *y_lo, const float *bias, float *out,
                              int64_t Cout, int64_t H, int64_t W,
                              int64_t oh0, int64_t sh, hipStream_t stream);

// Load-time GPU packer + direct zero-im2col bf16x2 3x3 WMMA convolution (4.27x faster, VGPR=173, 0 spills, priv=0).
// Weight layout: [Cout/16][Cin/16][9][16_co][16_ci] BF16 (requires Cin % 16 == 0).
void vae_pack_conv3x3_w_bf16(const uint16_t *w_src, uint16_t *w_pk, int64_t Cin, int64_t Cout, hipStream_t stream);
void vae_conv3x3_direct_pk_bf16x2_f32(const float *x, const uint16_t *w_pk, const float *bias, float *out,
                                      int64_t Cin, int64_t Cout, int64_t H, int64_t W, hipStream_t stream);
// Load-time GPU packer + direct zero-im2col bf16x2 1x1 WMMA convolution (13.1x faster on 6 VAE 1x1 convs).
// Weight layout: [Cout/16][Cin/16][16_co][16_ci] BF16 (requires Cin % 16 == 0).
void vae_pack_conv1x1_w_bf16(const uint16_t *w_src, uint16_t *w_pk, int64_t Cin, int64_t Cout, hipStream_t stream);
void vae_conv1x1_direct_pk_bf16x2_f32(const float *x, const uint16_t *w_pk, const float *bias, float *out,
                                      int64_t Cin, int64_t Cout, int64_t H, int64_t W, hipStream_t stream);

// Fast exact bf16x2 helpers for VAE middle self-attention via linear_bf16w_wmma.
void vae_qkv_split_bf16x2(const float *qkv, uint16_t *q_hi, uint16_t *q_lo,
                          uint16_t *k_hi, uint16_t *k_lo, uint16_t *vt_hi, uint16_t *vt_lo,
                          int64_t C, int64_t HW, hipStream_t stream);
void vae_softmax_sum3_bf16x2(const float *s1, const float *s2, const float *s3,
                             uint16_t *p_hi, uint16_t *p_lo, int64_t M, int64_t N,
                             float scale, hipStream_t stream);
void vae_scatter_sum3_f32(const float *o1, const float *o2, const float *o3, float *out,
                          int64_t C, int64_t HW, int64_t m0, int64_t M_strip, hipStream_t stream);

// 2x nearest spatial upsample [C, H, W] -> [C, 2H, 2W] (and H-strip variant for low-VRAM fused s3up+s4).
void vae_upsample2x_f32(const float *x, float *out, int64_t C, int64_t H, int64_t W, hipStream_t stream);
void vae_upsample2x_strip_f32(const float *x, float *out, int64_t C, int64_t H_src,
                              int64_t y_src0, int64_t H_strip, int64_t W, hipStream_t stream);

// Exact DupUp3D residual shortcut (T=1, first_chunk=true, factor_s=2) fused into out += shortcut(x).
void vae_dup_up2x_add_f32(const float *x, float *out, int64_t Cin, int64_t Cout,
                          int64_t H, int64_t W, int64_t factor_t, hipStream_t stream);
void vae_dup_up2x_add_strip_f32(const float *x, float *out, int64_t Cin, int64_t Cout,
                                int64_t H_src, int64_t y_src0, int64_t H_strip, int64_t W,
                                int64_t factor_t, hipStream_t stream);
// Fused DupUp3D shortcut (updates upc in-place) + next stage RMSNorm+SiLU (0-ULP; avoids re-reading upc).
void vae_dup_up2x_add_rmsnorm_2d_f32(const float *stage_in, float *upc,
                                     const float *gamma, float *norm_out,
                                     int64_t Cin, int64_t Cout, int64_t H_src,
                                     int64_t y_src0, int64_t H_strip, int64_t W_src,
                                     int64_t factor_t, float eps, hipStream_t stream);

// Residual add: out[i] = a[i] + b[i].
void vae_add_f32(const float *a, const float *b, float *out, int64_t n, hipStream_t stream);
// Fused residual add + channel RMSNorm (1-pass for C=144/288, exact sequential 2-pass float4 for other C).
void vae_add_rmsnorm_2d_f32(const float *a, const float *b, float *sum_out,
                            const float *gamma, float *norm_out,
                            int64_t C, int64_t H, int64_t W, float eps, bool apply_silu, hipStream_t stream,
                            bool write_sum = true);

// Middle block single-head spatial self-attention: qkv [3*C, H*W] -> out [C, H*W] (FP32).
void vae_mid_attn_f32(const float *qkv, float *out, int64_t C, int64_t HW, hipStream_t stream);

// Convert NCHW [4, H, W] FP32 [-1, 1] -> interleaved RGBA uint8 [H, W, 4] (and H-strip variant).
void vae_nchw_to_rgba_u8(const float *x, uint8_t *rgba, int64_t H, int64_t W, hipStream_t stream);
void vae_nchw_to_rgba_u8_strip(const float *x, uint8_t *rgba, int64_t H_src, int64_t y_src0,
                               int64_t H_out, int64_t y_dst0, int64_t W, hipStream_t stream);

}  // namespace faf::kernels
