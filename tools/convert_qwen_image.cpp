// Clean-room .faf v7 pack converter for Qwen-Image 2.1 Turbo:
//   convert_qwen_image dit     --src dit_bf16.safetensors --out qwen_image_turbo_dit.faf [--group 64]
//   convert_qwen_image vae     --src qwen_image_2.1_vae_bf16.safetensors --out qwen_image_vae_dec.faf
//   convert_qwen_image qwen3vl --src qwen3vl_8b_bf16.safetensors --out qwen3vl_text.faf [--group 64]
//
// Reads pure safetensors only (zero GGUF dependency). Quantizes 2D projection matrices with faf's own
// Q8 asymmetric per-group encoder (formats/q8.hpp) so all linears run natively on Panel16 linear_q8 /
// linear_q8_wmma_packed on gfx1151.

#include "common/bf16.hpp"
#include "common/check.hpp"
#include "formats/faf.hpp"
#include "formats/q8.hpp"
#include "formats/safetensors.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using faf::FafEncoding;
using faf::FafRole;
using faf::FafTensor;
using faf::FafWriter;
using faf::SafetensorsFile;
using faf::TensorInfo;

std::vector<float> load_as_f32(const SafetensorsFile &st, const TensorInfo &t) {
    const int64_t n = t.numel();
    std::vector<float> out((size_t)n);
    const void *raw = st.data(t);
    if (t.dtype == faf::Dtype::F32) {
        std::memcpy(out.data(), raw, (size_t)n * 4);
    } else if (t.dtype == faf::Dtype::BF16) {
        const auto *p = static_cast<const uint16_t *>(raw);
        for (int64_t i = 0; i < n; ++i) out[(size_t)i] = faf::bf16_bits_to_f32(p[i]);
    } else {
        FAF_FAIL("convert_qwen_image: unsupported dtype '", faf::dtype_name(t.dtype), "' for ", t.name);
    }
    return out;
}

std::vector<uint16_t> load_as_bf16(const SafetensorsFile &st, const TensorInfo &t) {
    const int64_t n = t.numel();
    std::vector<uint16_t> out((size_t)n);
    const void *raw = st.data(t);
    if (t.dtype == faf::Dtype::BF16) {
        std::memcpy(out.data(), raw, (size_t)n * 2);
    } else if (t.dtype == faf::Dtype::F32) {
        const auto *p = static_cast<const float *>(raw);
        for (int64_t i = 0; i < n; ++i) out[(size_t)i] = faf::f32_to_bf16_bits(p[i]);
    } else {
        FAF_FAIL("convert_qwen_image: unsupported dtype '", faf::dtype_name(t.dtype), "' for ", t.name);
    }
    return out;
}

struct PlanEntry {
    FafTensor ft;
    std::string src_name;
    FafEncoding enc;
};

void write_pack(const std::string &src_path, const std::string &out_path,
                const std::string &kind, const std::string &arch,
                const std::vector<PlanEntry> &plan,
                const std::map<std::string, std::string> &extra_meta = {}) {
    SafetensorsFile st(src_path);
    std::vector<FafTensor> fts;
    fts.reserve(plan.size());
    for (const auto &p : plan) fts.push_back(p.ft);

    std::map<std::string, std::string> meta = extra_meta;
    meta["kind"] = kind;
    meta["arch"] = arch;
    meta["complete"] = "true";

    FafWriter w(out_path, meta, fts);
    for (size_t i = 0; i < plan.size(); ++i) {
        const auto &p = plan[i];
        const auto *t = st.find(p.src_name);
        FAF_CHECK(t != nullptr, "convert_qwen_image: missing tensor '", p.src_name, "'");
        if (p.enc == FafEncoding::Q8RowMajor) {
            auto f32 = load_as_f32(st, *t);
            auto q8 = faf::quantize_q8(f32.data(), p.ft.shape[0], p.ft.shape[1], p.ft.group_size);
            w.write(i, FafRole::Q, q8.q.data(), q8.q.size());
            w.write(i, FafRole::Scale, q8.scale.data(), q8.scale.size() * 2);
            w.write(i, FafRole::Min, q8.minv.data(), q8.minv.size() * 2);
        } else if (p.enc == FafEncoding::BF16) {
            auto bf = load_as_bf16(st, *t);
            w.write(i, FafRole::Data, bf.data(), bf.size() * 2);
        } else if (p.enc == FafEncoding::F32) {
            auto f32 = load_as_f32(st, *t);
            w.write(i, FafRole::Data, f32.data(), f32.size() * 4);
        } else {
            FAF_FAIL("convert_qwen_image: unsupported output encoding");
        }
        if ((i + 1) % 32 == 0 || i + 1 == plan.size()) {
            std::fprintf(stderr, "  [%s] %zu / %zu tensors\n", kind.c_str(), i + 1, plan.size());
        }
    }
    w.finish();
    std::fprintf(stderr, "[%s] DONE: %.2f GiB -> %s\n",
                 kind.c_str(), (double)w.file_bytes() / (1024.0 * 1024.0 * 1024.0), out_path.c_str());
}

void convert_dit(const std::string &src, const std::string &out, int64_t group) {
    SafetensorsFile st(src);
    std::vector<PlanEntry> plan;
    for (const auto &t : st.tensors()) {
        FafTensor ft;
        ft.name = t.name;
        ft.shape = t.shape;
        ft.parts.push_back({t.name, 0, t.shape.empty() ? 0 : t.shape[0]});
        const bool is_norm = t.name.find("norm_") != std::string::npos && t.shape.size() == 1;
        const bool is_text_norm = t.name == "txt_in.text_norm.weight";
        const bool is_bf16_keep = (t.name == "img_in.weight" || t.name == "txt_in.in_layer.weight" ||
                                   t.name == "txt_in.out_layer.weight");
        if (is_norm || is_text_norm) {
            ft.encoding = FafEncoding::F32;
        } else if (!is_bf16_keep && t.shape.size() == 2 && (t.shape[1] % group == 0) && t.shape[0] >= 64) {
            ft.encoding = FafEncoding::Q8RowMajor;
            ft.group_size = group;
        } else {
            ft.encoding = FafEncoding::BF16;
        }
        plan.push_back({ft, t.name, ft.encoding});
    }
    write_pack(src, out, "qwen_image21_dit", "qwen_image21", plan, {{"group_size", std::to_string(group)}});
}

void convert_vae(const std::string &src, const std::string &out) {
    SafetensorsFile st(src);
    std::vector<PlanEntry> plan;
    for (const auto &t : st.tensors()) {
        if (t.name.rfind("decoder.", 0) != 0 && t.name.rfind("conv2.", 0) != 0) continue;
        FafTensor ft;
        ft.name = t.name;
        ft.shape = t.shape;
        ft.parts.push_back({t.name, 0, t.shape.empty() ? 0 : t.shape[0]});
        const bool is_small = (t.name.find("gamma") != std::string::npos || t.name.find(".bias") != std::string::npos);
        ft.encoding = is_small ? FafEncoding::F32 : FafEncoding::BF16;
        plan.push_back({ft, t.name, ft.encoding});
    }
    write_pack(src, out, "qwen_image21_vae_dec", "qwen_image21_vae", plan);
}

void convert_qwen3vl(const std::string &src, const std::string &out, int64_t group) {
    SafetensorsFile st(src);
    std::vector<PlanEntry> plan;
    for (const auto &t : st.tensors()) {
        // Keep only text trunk (embed_tokens + layers.0..35); drop visual.*, lm_head, and unused final norm
        const bool is_embed = (t.name == "model.embed_tokens.weight" || t.name == "model.language_model.embed_tokens.weight");
        const bool is_layer = (t.name.rfind("model.layers.", 0) == 0 || t.name.rfind("model.language_model.layers.", 0) == 0);
        if (!is_embed && !is_layer) continue;
        if (t.name.find("visual") != std::string::npos) continue;

        // Normalize prefix to "model.*" for clean loader lookup
        std::string dst_name = t.name;
        const std::string lm_pfx = "model.language_model.";
        if (dst_name.rfind(lm_pfx, 0) == 0) dst_name = "model." + dst_name.substr(lm_pfx.size());

        FafTensor ft;
        ft.name = dst_name;
        ft.shape = t.shape;
        ft.parts.push_back({t.name, 0, t.shape.empty() ? 0 : t.shape[0]});
        if (t.shape.size() == 1) {
            ft.encoding = FafEncoding::F32;
        } else if (is_embed) {
            ft.encoding = FafEncoding::BF16;
        } else if (t.shape.size() == 2 && (t.shape[1] % group == 0)) {
            ft.encoding = FafEncoding::Q8RowMajor;
            ft.group_size = group;
        } else {
            ft.encoding = FafEncoding::BF16;
        }
        plan.push_back({ft, t.name, ft.encoding});
    }
    write_pack(src, out, "qwen3vl_text", "qwen3vl_8b", plan,
               {{"group_size", std::to_string(group)}, {"pre_final_norm", "true"}});
}

}  // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <dit|vae|qwen3vl> --src FILE --out FILE [--group 64]\n", argv[0]);
        return 2;
    }
    std::string mode = argv[1], src, out;
    int64_t group = 64;
    for (int i = 2; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing arg for %s\n", k.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (k == "--src") src = need();
        else if (k == "--out") out = need();
        else if (k == "--group") group = std::stoll(need());
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); return 2; }
    }
    if (src.empty() || out.empty()) {
        std::fprintf(stderr, "--src and --out required\n");
        return 2;
    }
    try {
        if (mode == "dit") convert_dit(src, out, group);
        else if (mode == "vae") convert_vae(src, out);
        else if (mode == "qwen3vl") convert_qwen3vl(src, out, group);
        else { std::fprintf(stderr, "unknown mode: %s\n", mode.c_str()); return 2; }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
    return 0;
}
