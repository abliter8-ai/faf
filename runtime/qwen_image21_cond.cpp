#include "runtime/qwen_image21_cond.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"

#include <fstream>
#include <vector>

namespace faf {

ConditioningInput load_precomputed_conditioning(const std::string &emb_bf16_path,
                                                int64_t expected_rows,
                                                const std::string &mask_u8_path,
                                                hipStream_t stream) {
    std::ifstream f(emb_bf16_path, std::ios::binary | std::ios::ate);
    FAF_CHECK(bool(f), "load_precomputed_conditioning: cannot open ", emb_bf16_path);
    const size_t nbytes = (size_t)f.tellg();
    FAF_CHECK(nbytes % 2 == 0, "load_precomputed_conditioning: odd byte size ", nbytes);
    f.seekg(0);
    std::vector<uint16_t> raw(nbytes / 2);
    f.read(reinterpret_cast<char *>(raw.data()), (std::streamsize)nbytes);
    FAF_CHECK(bool(f), "load_precomputed_conditioning: short read on ", emb_bf16_path);

    const int64_t cols = 4096;
    const int64_t rows = (expected_rows > 0) ? expected_rows : (int64_t)(raw.size() / cols);
    FAF_CHECK(rows >= 1 && (size_t)(rows * cols) == raw.size(),
              "load_precomputed_conditioning: size mismatch for rows=", rows, " bytes=", nbytes);

    ConditioningInput out;
    out.rows = rows;
    out.cols = cols;
    out.source_kind = "precomputed";
    out.source_id = emb_bf16_path;
    out.bf16 = DeviceBuffer<uint16_t>(raw.size(), "cond precomputed");
    FAF_HIP_CHECK(hipMemcpyAsync(out.bf16.get(), raw.data(), raw.size() * sizeof(uint16_t),
                                 hipMemcpyHostToDevice, stream), "cond precomputed H2D");

    if (!mask_u8_path.empty()) {
        std::ifstream mf(mask_u8_path, std::ios::binary | std::ios::ate);
        FAF_CHECK(bool(mf), "load_precomputed_conditioning: cannot open mask ", mask_u8_path);
        const size_t mbytes = (size_t)mf.tellg();
        FAF_CHECK(mbytes == (size_t)rows, "load_precomputed_conditioning: mask len ", mbytes, " != rows ", rows);
        mf.seekg(0);
        std::vector<uint8_t> mraw(mbytes);
        mf.read(reinterpret_cast<char *>(mraw.data()), (std::streamsize)mbytes);
        FAF_CHECK(bool(mf), "load_precomputed_conditioning: short mask read ", mask_u8_path);
        for (uint8_t v : mraw) {
            FAF_CHECK(v != 0, "load_precomputed_conditioning: padded (0) mask tokens are not yet supported in DiT");
        }
        out.mask = DeviceBuffer<uint8_t>(mraw.size(), "cond mask");
        FAF_HIP_CHECK(hipMemcpyAsync(out.mask.get(), mraw.data(), mraw.size(),
                                     hipMemcpyHostToDevice, stream), "cond mask H2D");
    }
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "cond precomputed sync");
    return out;
}

}  // namespace faf
