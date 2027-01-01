#pragma once

// Clean-room Qwen-Image 2.1 Turbo 32-block Single-Stream DiT (qwen_image_turbo_dit.faf) + FlowMatch Euler scheduler.
// Reuses faf's native Panel16 Q8 strip-expand FP16 4x4 WMMA kernels (linear_q8_wmma_packed) with prefix KV caching.
// Designed around ImageJob (cancel flag + step-boundary yield_cb) for drop-in promotion to faf-server + GpuArbiter.

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/qwen_image21_cond.hpp"
#include "runtime/qweight.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace faf {

struct ImageJob {
    int64_t width = 1024;
    int64_t height = 1024;
    int64_t steps = 8;
    float mu = 0.69f;         // exponential FlowMatch shift at 1024x1024 (scheduler_config.json)
    uint64_t seed = 0;
    bool use_prefix_cache = true;  // lock explicitly across regression runs
    const std::atomic<bool> *cancel = nullptr;
    std::function<void(int64_t step, int64_t total_steps)> yield_cb = nullptr;
    int64_t block_yield_group = 0;  // 0 = disabled (step-only yield_cb); >0 = yield every N DiT blocks via HIP event
    std::function<void(int64_t step, int64_t block_end, int64_t total_blocks)> block_yield_cb = nullptr;
};

struct DitProfile {
    double embed_pack_ms = 0.0;
    double norm_ms = 0.0;
    double attn_proj_ms = 0.0;
    double qkv_pack_ms = 0.0;
    double q_proj_ms = 0.0;
    double k_proj_ms = 0.0;
    double v_proj_ms = 0.0;
    double out_pack_ms = 0.0;
    double o_proj_ms = 0.0;
    double rope_ms = 0.0;
    double attn_ms = 0.0;
    double ffn_ms = 0.0;
    double ffn_pack_in_ms = 0.0;
    double ffn_gate_ms = 0.0;
    double ffn_up_ms = 0.0;
    double ffn_swiglu_ms = 0.0;
    double ffn_pack_act_ms = 0.0;
    double ffn_down_ms = 0.0;
    double residual_ms = 0.0;
    double final_proj_ms = 0.0;
    double euler_ms = 0.0;
    double total_ms = 0.0;
    double step0_ms = 0.0;
    double cached_steps_ms = 0.0;
    int64_t steps = 0;
};

struct DitTrace {
    std::vector<uint16_t> block0_out_bf16;   // [P + I, 4096] at step 0
    int64_t block0_rows = 0;
    std::vector<float> step0_vel_f32;        // [64, lh, lw]
    std::vector<float> step0_lat_f32;        // [64, lh, lw]
    std::vector<float> sigmas;               // [steps + 1]
};

class QwenImage21Dit {
public:
    explicit QwenImage21Dit(const std::string &faf_path, int64_t max_prefix = 512,
                            int64_t max_img_h = 64, int64_t max_img_w = 64);

    // Run FlowMatch Euler sampling from initial NCHW FP32 latent z0 [64, H/16, W/16].
    // Returns denoised NCHW FP32 latent [64, H/16, W/16] on device.
    // Optional sigmas_override replaces build_sigmas(steps, mu) (must have size steps + 1).
    DeviceBuffer<float> sample(const ConditioningInput &cond, const DeviceBuffer<float> &z0_nchw,
                               const ImageJob &job, hipStream_t stream,
                               std::vector<float> *step0_vel_host = nullptr,
                               DitProfile *profile = nullptr,
                               DitTrace *trace = nullptr,
                               const std::vector<float> *sigmas_override = nullptr,
                               bool *cancelled_out = nullptr);

    // Single DiT velocity evaluation for parity tests.
    void forward_velocity(const ConditioningInput &cond, const float *z_nchw_dev,
                          float sigma, int64_t lh, int64_t lw, bool use_prefix_cache,
                          bool fill_prefix_cache, float *v_out_nchw_dev, hipStream_t stream,
                          DitProfile *profile = nullptr,
                          std::vector<uint16_t> *block0_out_host = nullptr,
                          int64_t step_idx = 0,
                          int64_t block_yield_group = 0,
                          const std::function<void(int64_t step, int64_t block_end, int64_t total_blocks)> *block_yield_cb = nullptr,
                          hipEvent_t yield_event = nullptr,
                          const std::atomic<bool> *cancel = nullptr);

    static constexpr int64_t kLayers = 32;
    static constexpr int64_t kD = 4096;
    static constexpr int64_t kInter = 12288;
    static constexpr int64_t kHeads = 32;
    static constexpr int64_t kHeadDim = 128;
    static constexpr int64_t kLatentCh = 64;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 10000.0f;

    static std::vector<float> build_sigmas(int64_t steps, float mu);

private:
    struct Block {
        const float *norm_q = nullptr;
        const float *norm_k = nullptr;
        QWeightView to_q, to_k, to_v, to_out;
        QWeightView gate_layer, proj, out;
    };

    std::unique_ptr<FafDevice> w_;
    // Globals
    const uint16_t *img_in_ = nullptr;
    const float *txt_norm_ = nullptr;
    const uint16_t *txt_in_l1_ = nullptr;
    const uint16_t *txt_in_l2_ = nullptr;
    QWeightView time_l1_, time_l2_;
    QWeightView mod_w_;
    QWeightView norm_out_w_;
    QWeightView proj_out_w_;
    std::vector<Block> blocks_;

    int64_t max_prefix_ = 512;
    int64_t max_img_ = 4096;
    int64_t max_seq_ = 4608;

    // Preallocated scratch
    DeviceBuffer<uint16_t> txt_norm_buf_, txt_h1_, txt_proj_, img_tok_, img_proj_;
    DeviceBuffer<uint16_t> x_, xn_, q_, k_, v_, attn_out_, proj_out_, gate_, up_, act_, mlp_out_;
    DeviceBuffer<uint16_t> x_packed_, x_packed_ffn_, expand_ws_;  // MALL-resident strip-expand FP16 WMMA scratch
    DeviceBuffer<uint16_t> t_freq_, t_h1_, t_emb_, t_silu_, mod_raw_;
    DeviceBuffer<uint16_t> final_norm_buf_, final_proj_buf_, out_norm_in_;
    DeviceBuffer<float> pos3_, rope_freqs_, s1i_, g1i_, s2i_, g2i_, s1p_, g1p_, s2p_, g2p_;
    int64_t last_rope_P_ = -1, last_rope_lh_ = -1, last_rope_lw_ = -1;
    bool cache_is_hkvd_ = false;
    int64_t cache_prefix_len_ = -1, cache_lh_ = -1, cache_lw_ = -1;
    DeviceBuffer<float> norm_out_mod_, norm_out_scale_, norm_out_zero_;
    // Prefix KV cache per block [max_prefix, H, 128]
    std::vector<DeviceBuffer<uint16_t>> cache_k_, cache_v_;
};

}  // namespace faf
