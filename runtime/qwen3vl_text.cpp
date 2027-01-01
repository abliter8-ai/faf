#include "runtime/qwen3vl_text.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "kernels/linear.hpp"
#include "kernels/linear_q8.hpp"
#include "kernels/linear_wmma.hpp"
#include "kernels/norm.hpp"
#include "kernels/qwen_image21.hpp"

#include <string>

namespace faf {

using kernels::Act;

namespace {

void linear_q8_dispatch(const uint16_t *x, const QWeightView &w, uint16_t *y, int64_t M, hipStream_t stream) {
    FAF_CHECK(w.bits == 8, "Qwen3VlTextModel: expected Q8 weight, got bits=", w.bits);
    if (M >= 17) kernels::linear_q8_wmma(x, w.q8, y, M, Act::BF16, Act::BF16, stream);
    else kernels::linear_q8(x, w.q8, y, M, Act::BF16, Act::BF16, stream);
}

}  // namespace

Qwen3VlTextModel::Qwen3VlTextModel(const std::string &faf_path, int64_t max_seq)
    : w_(std::make_unique<FafDevice>(faf_path)), max_seq_(max_seq) {
    FAF_CHECK(w_->file().meta("kind") == "qwen3vl_text",
              "Qwen3VlTextModel: expected kind=qwen3vl_text in ", faf_path);
    embed_ = w_->bf16("model.embed_tokens.weight", {kVocab, kD});
    layers_.resize(kLayers);
    for (int64_t i = 0; i < kLayers; ++i) {
        const std::string p = "model.layers." + std::to_string(i) + ".";
        Layer &l = layers_[(size_t)i];
        l.in_norm = w_->f32(p + "input_layernorm.weight", {kD});
        l.post_norm = w_->f32(p + "post_attention_layernorm.weight", {kD});
        l.q_norm = w_->f32(p + "self_attn.q_norm.weight", {kHeadDim});
        l.k_norm = w_->f32(p + "self_attn.k_norm.weight", {kHeadDim});
        l.q_proj = w_->qw(p + "self_attn.q_proj.weight", {kHq * kHeadDim, kD});
        l.k_proj = w_->qw(p + "self_attn.k_proj.weight", {kHkv * kHeadDim, kD});
        l.v_proj = w_->qw(p + "self_attn.v_proj.weight", {kHkv * kHeadDim, kD});
        l.o_proj = w_->qw(p + "self_attn.o_proj.weight", {kD, kHq * kHeadDim});
        l.gate_proj = w_->qw(p + "mlp.gate_proj.weight", {kInter, kD});
        l.up_proj = w_->qw(p + "mlp.up_proj.weight", {kInter, kD});
        l.down_proj = w_->qw(p + "mlp.down_proj.weight", {kD, kInter});
    }

    ids_ = DeviceBuffer<int32_t>((size_t)max_seq_, "q3vl ids");
    x_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "q3vl x");
    xn_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "q3vl xn");
    q_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kHq * kHeadDim), "q3vl q");
    k_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kHkv * kHeadDim), "q3vl k");
    v_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kHkv * kHeadDim), "q3vl v");
    attn_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kHq * kHeadDim), "q3vl attn_out");
    proj_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "q3vl proj_out");
    gate_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kInter), "q3vl gate");
    up_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kInter), "q3vl up");
    act_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kInter), "q3vl act");
    mlp_out_ = DeviceBuffer<uint16_t>((size_t)(max_seq_ * kD), "q3vl mlp_out");
}

ConditioningTensor Qwen3VlTextModel::encode_tokens(const std::vector<int32_t> &token_ids,
                                                   int64_t keep_start, hipStream_t stream) {
    const int64_t T = (int64_t)token_ids.size();
    FAF_CHECK(T >= 1 && T <= max_seq_, "Qwen3VlTextModel: seq len ", T, " out of 1..", max_seq_);
    FAF_CHECK(keep_start >= 0 && keep_start < T, "Qwen3VlTextModel: bad keep_start ", keep_start);

    FAF_HIP_CHECK(hipMemcpyAsync(ids_.get(), token_ids.data(), (size_t)T * sizeof(int32_t),
                                 hipMemcpyHostToDevice, stream), "q3vl ids H2D");
    kernels::q3vl_embed_lookup_bf16(ids_.get(), embed_, x_.get(), T, kD, stream);

    for (int64_t i = 0; i < kLayers; ++i) {
        const Layer &l = layers_[(size_t)i];
        kernels::rmsnorm_standard(x_.get(), l.in_norm, xn_.get(), T, kD, kRmsEps, Act::BF16, stream);
        linear_q8_dispatch(xn_.get(), l.q_proj, q_.get(), T, stream);
        linear_q8_dispatch(xn_.get(), l.k_proj, k_.get(), T, stream);
        linear_q8_dispatch(xn_.get(), l.v_proj, v_.get(), T, stream);
        kernels::q3vl_qk_norm_rope_1d_bf16(q_.get(), k_.get(), l.q_norm, l.k_norm,
                                           T, kHq, kHkv, kRmsEps, kRopeTheta, stream);
        kernels::q3vl_causal_gqa_bf16(q_.get(), k_.get(), v_.get(), attn_out_.get(), T, kHq, kHkv, stream);
        linear_q8_dispatch(attn_out_.get(), l.o_proj, proj_out_.get(), T, stream);
        kernels::q3vl_add_inplace_bf16(x_.get(), proj_out_.get(), T * kD, stream);

        kernels::rmsnorm_standard(x_.get(), l.post_norm, xn_.get(), T, kD, kRmsEps, Act::BF16, stream);
        linear_q8_dispatch(xn_.get(), l.gate_proj, gate_.get(), T, stream);
        linear_q8_dispatch(xn_.get(), l.up_proj, up_.get(), T, stream);
        kernels::qi_swiglu_sep_bf16(gate_.get(), up_.get(), act_.get(), T * kInter, stream);
        linear_q8_dispatch(act_.get(), l.down_proj, mlp_out_.get(), T, stream);
        kernels::q3vl_add_inplace_bf16(x_.get(), mlp_out_.get(), T * kD, stream);
    }

    // NOTE: No final RMSNorm applied (Qwen-Image 2.1 requires pre-final-RMSNorm states).
    const int64_t kept = T - keep_start;
    ConditioningInput out;
    out.rows = kept;
    out.cols = kD;
    out.source_kind = source_kind();
    out.source_id = "qwen3vl_text.faf";
    out.bf16 = DeviceBuffer<uint16_t>((size_t)(kept * kD), "q3vl cond out");
    FAF_HIP_CHECK(hipMemcpyAsync(out.bf16.get(), x_.get() + keep_start * kD,
                                 (size_t)(kept * kD) * sizeof(uint16_t),
                                 hipMemcpyDeviceToDevice, stream), "q3vl slice kept");
    return out;
}

}  // namespace faf
