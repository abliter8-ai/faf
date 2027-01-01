#pragma once

// Clean-room Qwen-Image 2.1 64-channel RGBA VAE decoder (qwen_image_vae_dec.faf).
// Decodes [64, H/16, W/16] NCHW FP32 latent -> [H, W, 4] RGBA uint8 PNG via already-vendored stb_image_write.h.

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

struct VaeProfile {
    double denorm_ms = 0.0;
    double conv1x1_ms = 0.0;
    double conv3x3_ms = 0.0;
    double norm_ms = 0.0;
    double mid_attn_ms = 0.0;
    double upsample_ms = 0.0;
    double dup_up_ms = 0.0;
    double add_ms = 0.0;
    double rgba_pack_ms = 0.0;
    double total_ms = 0.0;
    int64_t conv1x1_calls = 0;
    int64_t conv3x3_calls = 0;
};

struct VaeFloatPool;

class QwenImage21VaeDecoder {
public:
    explicit QwenImage21VaeDecoder(const std::string &faf_path);
    ~QwenImage21VaeDecoder();

    QwenImage21VaeDecoder(const QwenImage21VaeDecoder &) = delete;
    QwenImage21VaeDecoder &operator=(const QwenImage21VaeDecoder &) = delete;

    // Decode latent z [64, lh, lw] NCHW FP32 on device -> host RGBA [lh*16, lw*16, 4] uint8.
    // When keep_pool=true, retains the reusable GPU scratch pool (~2.58 GiB @ 1024x1024) for subsequent calls.
    std::vector<uint8_t> decode_rgba(const float *z_nchw_dev, int64_t lh, int64_t lw, hipStream_t stream,
                                     VaeProfile *profile = nullptr,
                                     std::vector<float> *denorm_out_host = nullptr,
                                     bool keep_pool = false);

    // Explicitly free any retained GPU scratch pool (e.g., before loading Qwen3-VL-8B on a cache miss).
    void release_pool();
    size_t pool_bytes() const;

    // Helper: encode RGBA buffer as lossless PNG bytes (default level=1 compressed; 0 = stored fast option).
    static bool encode_png(std::vector<uint8_t> &out, const uint8_t *rgba, int width, int height,
                           int compression_level = 1);
    // Helper: write RGBA buffer as lossless PNG via zlib (default level=1 compressed; 0 = stored fast option).
    static bool save_png(const std::string &path, const uint8_t *rgba, int width, int height, int compression_level = 1);

    static constexpr float kRmsEps = 1e-12f;  // matches F.normalize(..., eps=1e-12) * sqrt(C)

private:
    struct ResBlock {
        const float *g0 = nullptr, *b2 = nullptr, *g3 = nullptr, *b6 = nullptr, *b_sc = nullptr;
        const uint16_t *w2 = nullptr, *w6 = nullptr, *w_sc = nullptr;
        DeviceBuffer<uint16_t> w2_pk, w6_pk, w_sc_pk;
        int64_t cin = 0, cout = 0;
    };

    struct UpStage {
        std::vector<ResBlock> res;
        bool has_upsample = false;
        int64_t in_c = 0;
        int64_t up_c = 0;
        int64_t factor_t = 1;  // DupUp3D temporal factor: [2, 2, 2, 1] for stages 0..3
        const uint16_t *up_w = nullptr;
        DeviceBuffer<uint16_t> up_w_pk;
        const float *up_b = nullptr;
    };

    ResBlock load_res(const std::string &prefix, int64_t cin, int64_t cout);
    DeviceBuffer<float> run_res(const ResBlock &rb, const float *x, int64_t H, int64_t W,
                                hipStream_t stream, VaeProfile *profile, void *ws = nullptr);
    void run_res_into(const ResBlock &rb, const float *x, float *out, int64_t H, int64_t W,
                      hipStream_t stream, VaeProfile *profile, void *pool);

    std::unique_ptr<FafDevice> w_;
    // post_quant conv2 [64, 64, 1, 1] + decoder.conv1 [1152, 64, 3, 3]
    const uint16_t *conv2_w_ = nullptr, *d_conv1_w_ = nullptr;
    DeviceBuffer<uint16_t> conv2_w_pk_, d_conv1_w_pk_;
    const float *conv2_b_ = nullptr, *d_conv1_b_ = nullptr;
    // middle
    ResBlock mid0_, mid2_;
    const float *mid_norm_g_ = nullptr, *mid_qkv_b_ = nullptr, *mid_proj_b_ = nullptr;
    const uint16_t *mid_qkv_w_ = nullptr, *mid_proj_w_ = nullptr;
    DeviceBuffer<uint16_t> mid_qkv_w_pk_, mid_proj_w_pk_;
    // upsamples 0..4
    std::vector<UpStage> stages_;
    // head
    const float *head_g_ = nullptr, *head_b_ = nullptr;
    const uint16_t *head_w_ = nullptr;
    DeviceBuffer<uint16_t> head_w_pk_;
    std::unique_ptr<VaeFloatPool> pool_;
};

}  // namespace faf
