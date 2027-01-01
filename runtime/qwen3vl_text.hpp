#pragma once

// Clean-room Qwen3-VL-8B native text encoder (qwen3vl_text.faf), implementing ConditioningSource.
// Kept strictly separate from QwenImage21Dit and QwenImage21VaeDecoder so encoders are swappable.

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/faf_loader.hpp"
#include "runtime/qwen_image21_cond.hpp"
#include "runtime/qweight.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace faf {

// Native Qwen3-VL-8B text trunk (36 standard GQA layers, d=4096, q=32, kv=8, hd=128, inter=12288).
// Outputs exact pre-final-RMSNorm hidden states (no final RMSNorm applied, matching Qwen-Image 2.1).
class Qwen3VlTextModel : public ConditioningSource {
public:
    explicit Qwen3VlTextModel(const std::string &faf_path, int64_t max_seq = 512);

    const char *source_kind() const override { return "qwen3vl_8b"; }

    ConditioningInput encode_tokens(const std::vector<int32_t> &token_ids,
                                    int64_t keep_start, hipStream_t stream) override;

    static constexpr int64_t kLayers = 36;
    static constexpr int64_t kD = 4096;
    static constexpr int64_t kInter = 12288;
    static constexpr int64_t kHq = 32;
    static constexpr int64_t kHkv = 8;
    static constexpr int64_t kHeadDim = 128;
    static constexpr int64_t kVocab = 151936;
    static constexpr float kRmsEps = 1e-6f;
    static constexpr float kRopeTheta = 5000000.0f;

private:
    struct Layer {
        const float *in_norm = nullptr;
        const float *post_norm = nullptr;
        const float *q_norm = nullptr;
        const float *k_norm = nullptr;
        QWeightView q_proj, k_proj, v_proj, o_proj;
        QWeightView gate_proj, up_proj, down_proj;
    };

    std::unique_ptr<FafDevice> w_;
    const uint16_t *embed_ = nullptr;
    std::vector<Layer> layers_;
    int64_t max_seq_ = 512;

    // Preallocated scratch (zero per-call allocation)
    DeviceBuffer<int32_t> ids_;
    DeviceBuffer<uint16_t> x_, xn_, q_, k_, v_, attn_out_, proj_out_, gate_, up_, act_, mlp_out_;
};

}  // namespace faf
