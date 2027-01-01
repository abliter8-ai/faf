#pragma once

// Clean-room encoder-agnostic conditioning interface for Qwen-Image 2.1.
// Keeps QwenImage21Dit and QwenImage21VaeDecoder strictly independent of any specific text encoder:
// embeddings may originate from:
//   1. Precomputed reference fixtures (e.g., offline Diffusers validation or cached prompts).
//   2. Native Qwen3-VL-8B text encoder (runtime/qwen3vl_text.hpp).
//   3. A future adapter projecting hidden states from a faf-resident Qwen language model.
//
// Contract: embeddings are [rows, cols=4096] BF16 pre-final-RMSNorm hidden states (no final RMSNorm applied).

#include "common/hip_runtime.hpp"
#include "runtime/device_buffer.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace faf {

struct ConditioningInput {
    DeviceBuffer<uint16_t> bf16;     // [rows, cols] pre-final-RMSNorm embeddings on device
    DeviceBuffer<uint8_t> mask;      // optional [rows] valid mask (1=valid, 0=pad); empty => all valid
    int64_t rows = 0;
    int64_t cols = 4096;
    std::string source_kind;         // "precomputed", "qwen3vl_8b", "resident_qwen_adapter", etc.
    std::string source_id;           // provenance identifier (path, fingerprint, adapter id)
    std::vector<int64_t> img_slots;  // reserved for future editing reference-image insertion slots
};

// Backwards-compatible alias for existing callers.
using ConditioningTensor = ConditioningInput;

class ConditioningSource {
public:
    virtual ~ConditioningSource() = default;
    virtual const char *source_kind() const = 0;
    // Encodes an already-rendered/tokenized sequence, returning the kept slice starting at keep_start.
    virtual ConditioningInput encode_tokens(const std::vector<int32_t> &token_ids,
                                            int64_t keep_start, hipStream_t stream) = 0;
};

// Backwards-compatible alias matching IP-002 terminology.
using ConditioningFrontend = ConditioningSource;

// Loads precomputed [rows, 4096] BF16 embeddings (and optional [rows] uint8 mask) from disk.
// Zero encoder or tokenizer dependency.
ConditioningInput load_precomputed_conditioning(const std::string &emb_bf16_path,
                                                int64_t expected_rows,
                                                const std::string &mask_u8_path,
                                                hipStream_t stream);

}  // namespace faf
