// Read-only Qwen4-35B-A3B hidden-state exporter for Qwen-Image 2.1 Phase 0 conditioning A/B experiments.
// Uses Qwen4MoeSession::forward's existing read-only Qwen4MoeProbe hook with zero arithmetic changes.

#include "common/hip_check.hpp"
#include "runtime/qwen4moe.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

using faf::ProbeType;
using faf::Qwen4MoeModel;
using faf::Qwen4MoeProbe;
using faf::Qwen4MoeSession;
using faf::Tokenizer;
using faf::kernels::Act;

constexpr const char *kSystemPrompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";

std::string render_t2i_template(const std::string &prompt) {
    return std::string(kSystemPrompt) + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

struct TapInfo {
    std::string name;
    std::vector<uint16_t> bf16;
    int64_t rows = 0;
    int64_t cols = 0;
};

struct Args {
    std::string weights;
    std::string ngram;
    std::string tokenizer;
    std::string prompts_jsonl;
    std::string out_dir;
    int64_t capacity = 2048;
    int64_t max_tokens = 1024;
    int64_t ngram_cache_rows = 262144;
    bool verify_det = false;
    std::string taps_csv;
};

Args parse_args(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "--weights") a.weights = need("--weights");
        else if (k == "--ngram") a.ngram = need("--ngram");
        else if (k == "--tokenizer") a.tokenizer = need("--tokenizer");
        else if (k == "--prompts") a.prompts_jsonl = need("--prompts");
        else if (k == "--out") a.out_dir = need("--out");
        else if (k == "--capacity") a.capacity = std::stoll(need("--capacity"));
        else if (k == "--max-tokens") a.max_tokens = std::stoll(need("--max-tokens"));
        else if (k == "--ngram-cache-rows") a.ngram_cache_rows = std::stoll(need("--ngram-cache-rows"));
        else if (k == "--taps") a.taps_csv = need("--taps");
        else if (k == "--verify-det") a.verify_det = true;
        else {
            std::fprintf(stderr, "unknown arg: %s\n", k.c_str());
            std::exit(2);
        }
    }
    if (a.weights.empty() || a.ngram.empty() || a.tokenizer.empty() || a.prompts_jsonl.empty() || a.out_dir.empty()) {
        std::fprintf(stderr,
                     "usage: %s --weights W --ngram N --tokenizer T --prompts P.jsonl --out DIR "
                     "[--capacity 2048] [--max-tokens 1024] [--ngram-cache-rows 262144] [--verify-det]\n",
                     argv[0]);
        std::exit(2);
    }
    return a;
}

std::string json_escape(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

int32_t argmax_f32(const std::vector<float> &lg) {
    int32_t best = 0;
    float best_v = lg[0];
    for (size_t i = 1; i < lg.size(); ++i) {
        if (lg[i] > best_v) {
            best_v = lg[i];
            best = (int32_t)i;
        }
    }
    return best;
}

}  // namespace

int main(int argc, char **argv) {
    const Args args = parse_args(argc, argv);

    std::vector<std::string> wanted;
    if (!args.taps_csv.empty()) {
        std::stringstream ss(args.taps_csv);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) wanted.push_back(item);
        }
    } else {
        wanted = {
            "L8.attn_in",
            "L16.attn_in",
            "L39.attn_in",
            "L7.out",
            "L15.out",
            "L38.out",
            "final_mixed",
        };
    }

    Tokenizer tok(args.tokenizer);
    const int32_t im_start_id = tok.id_of("<|im_start|>");

    std::fprintf(stderr, "loading model %s (ngram_in_ram=off, cache_rows=%lld)...\n",
                 args.weights.c_str(), (long long)args.ngram_cache_rows);
    Qwen4MoeModel model(args.weights, args.ngram, Act::BF16, /*allow_truncated=*/false,
                        args.ngram_cache_rows, /*yarn_factor=*/1.0f, /*vision=*/"", /*ngram_in_ram=*/false);
    const auto &D = model.dims();
    std::fprintf(stderr, "loaded: layers=%lld d=%lld H=%lld r=%lld vocab=%lld im_start=%d\n",
                 (long long)D.layers, (long long)D.d, (long long)D.H, (long long)D.r,
                 (long long)D.vocab, (int)im_start_id);

    Qwen4MoeSession sess(model, args.capacity, args.max_tokens, faf::PrefillMath::WmmaBf16,
                         /*mtp=*/false, faf::KvFormat::Act, /*n_slots=*/1, /*pool_capacity=*/args.capacity);

    // Open output files
    std::string bin_path = args.out_dir + "/qwen4_taps.bf16.bin";
    std::string meta_path = args.out_dir + "/qwen4_manifest.json";
    std::FILE *binf = std::fopen(bin_path.c_str(), "wb");
    if (!binf) {
        std::fprintf(stderr, "cannot open %s for writing\n", bin_path.c_str());
        return 1;
    }

    std::ifstream in(args.prompts_jsonl);
    if (!in) {
        std::fprintf(stderr, "cannot open %s\n", args.prompts_jsonl.c_str());
        return 1;
    }

    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.find_first_not_of(" \t\r\n") != std::string::npos) {
            lines.push_back(line);
        }
    }
    std::fprintf(stderr, "processing %zu prompts...\n", lines.size());

    // Helper: run one sterile forward and capture wanted taps
    auto run_one = [&](const std::vector<int32_t> &ids,
                       std::unordered_map<std::string, TapInfo> &out,
                       int32_t &top1) {
        out.clear();
        for (const auto &w : wanted) {
            out[w] = TapInfo{w, {}, 0, 0};
        }
        Qwen4MoeProbe probe = [&](const std::string &name, const void *dev, int64_t rows, int64_t cols,
                                  ProbeType type) {
            auto it = out.find(name);
            if (it == out.end()) return;
            if (type != ProbeType::BF16) {
                std::fprintf(stderr, "unexpected probe type for %s\n", name.c_str());
                std::exit(1);
            }
            it->second.rows = rows;
            it->second.cols = cols;
            it->second.bf16.resize((size_t)(rows * cols));
            FAF_HIP_CHECK(hipMemcpy(it->second.bf16.data(), dev,
                                      (size_t)(rows * cols) * sizeof(uint16_t),
                                      hipMemcpyDeviceToHost),
                          "probe copy ", name);
        };
        sess.reset();
        std::vector<float> logits = sess.forward(ids, 1, probe);
        top1 = argmax_f32(logits);
    };

    if (args.verify_det && !lines.empty()) {
        auto j0 = faf::json::Value::parse(lines[0]);
        std::string p0 = j0.find("prompt")->as_string("prompt");
        std::string rendered = render_t2i_template(p0);
        auto ids = tok.encode(rendered);
        // 1. Verify read-only probe non-interference vs unprobed production forward().
        sess.reset();
        std::vector<float> logits_unprobed = sess.forward(ids, 1, nullptr);
        int32_t a_unprobed = argmax_f32(logits_unprobed);

        std::unordered_map<std::string, TapInfo> t1, t2;
        int32_t a1 = -1, a2 = -1;
        std::vector<float> logits_p1;
        auto run_one_lg = [&](std::unordered_map<std::string, TapInfo> &out, int32_t &top1, std::vector<float> &lg_out) {
            out.clear();
            for (const auto &w : wanted) out[w] = TapInfo{w, {}, 0, 0};
            Qwen4MoeProbe probe = [&](const std::string &name, const void *dev, int64_t rows, int64_t cols,
                                      ProbeType type) {
                auto it = out.find(name);
                if (it == out.end()) return;
                if (type != ProbeType::BF16) {
                    std::fprintf(stderr, "unexpected probe type for %s\n", name.c_str());
                    std::exit(1);
                }
                it->second.rows = rows;
                it->second.cols = cols;
                it->second.bf16.resize((size_t)(rows * cols));
                FAF_HIP_CHECK(hipMemcpy(it->second.bf16.data(), dev,
                                          (size_t)(rows * cols) * sizeof(uint16_t),
                                          hipMemcpyDeviceToHost),
                              "probe copy ", name);
            };
            sess.reset();
            lg_out = sess.forward(ids, 1, probe);
            top1 = argmax_f32(lg_out);
        };
        std::vector<float> logits_p2;
        run_one_lg(t1, a1, logits_p1);
        run_one_lg(t2, a2, logits_p2);

        bool probe_exact = (logits_unprobed.size() == logits_p1.size() &&
                            std::memcmp(logits_unprobed.data(), logits_p1.data(),
                                        logits_unprobed.size() * sizeof(float)) == 0);
        bool ok = probe_exact && (a_unprobed == a1) && (a1 == a2);
        for (const auto &w : wanted) {
            if (t1[w].bf16 != t2[w].bf16) ok = false;
        }
        std::fprintf(stderr,
                     "verify_det: unprobed_argmax=%d probed_argmax=%d/%d logits_bit_identical=%s all_taps_exact=%s\n",
                     (int)a_unprobed, (int)a1, (int)a2,
                     probe_exact ? "TRUE" : "FALSE", ok ? "TRUE" : "FALSE");
        if (!ok) return 3;
    }

    std::ofstream meta(meta_path);
    meta << "{\n";
    meta << "  \"weights\": \"" << json_escape(args.weights) << "\",\n";
    meta << "  \"arch\": \"qwen4moe\",\n";
    meta << "  \"layers\": " << D.layers << ",\n";
    meta << "  \"d\": " << D.d << ",\n";
    meta << "  \"H\": " << D.H << ",\n";
    meta << "  \"im_start_id\": " << im_start_id << ",\n";
    meta << "  \"taps\": [";
    for (size_t i = 0; i < wanted.size(); ++i) {
        if (i) meta << ", ";
        meta << "\"" << wanted[i] << "\"";
    }
    meta << "],\n";
    // Include header metadata keys if present
    meta << "  \"faf_meta\": {\n";
    bool first_m = true;
    const auto &m_map = model.weights().file().meta();
    for (const char *mk : {"source_fingerprint", "prebuilt_fingerprint", "layout", "calibration", "converter_git"}) {
        auto it = m_map.find(mk);
        if (it != m_map.end()) {
            if (!first_m) meta << ",\n";
            first_m = false;
            meta << "    \"" << mk << "\": \"" << json_escape(it->second) << "\"";
        }
    }
    meta << "\n  },\n";
    meta << "  \"prompts\": [\n";

    uint64_t byte_offset = 0;
    for (size_t idx = 0; idx < lines.size(); ++idx) {
        auto j = faf::json::Value::parse(lines[idx]);
        std::string id = j.find("id")->as_string("id");
        std::string category = j.find("category")->as_string("category");
        std::string split = j.find("split")->as_string("split");
        std::string prompt = j.find("prompt")->as_string("prompt");

        std::string rendered = render_t2i_template(prompt);
        std::vector<int32_t> ids = tok.encode(rendered);
        if ((int64_t)ids.size() > args.max_tokens) {
            std::fprintf(stderr, "prompt %s too long (%zu > %lld)\n",
                         id.c_str(), ids.size(), (long long)args.max_tokens);
            return 1;
        }

        // Compute exact UTF-8 byte spans for each token in rendered string
        std::vector<std::pair<size_t, size_t>> spans;
        spans.reserve(ids.size());
        size_t pos = 0;
        std::string recon;
        for (int32_t tid : ids) {
            const std::string &tb = tok.token_bytes(tid);
            spans.push_back({pos, pos + tb.size()});
            pos += tb.size();
            recon += tb;
        }
        if (recon != rendered) {
            std::fprintf(stderr, "WARN: prompt %s reconstructed byte len %zu != rendered %zu\n",
                         id.c_str(), recon.size(), rendered.size());
        }

        // Find second <|im_start|> (drop system turn, matching Qwen-Image 2.1 contract)
        int im_count = 0;
        size_t keep_start = 0;
        for (size_t ti = 0; ti < ids.size(); ++ti) {
            if (ids[ti] == im_start_id) {
                ++im_count;
                if (im_count == 2) {
                    keep_start = ti;
                    break;
                }
            }
        }

        std::unordered_map<std::string, TapInfo> taps;
        int32_t top1 = -1;
        run_one(ids, taps, top1);

        if (idx) meta << ",\n";
        meta << "    {\n";
        meta << "      \"id\": \"" << json_escape(id) << "\",\n";
        meta << "      \"category\": \"" << json_escape(category) << "\",\n";
        meta << "      \"split\": \"" << json_escape(split) << "\",\n";
        meta << "      \"prompt\": \"" << json_escape(prompt) << "\",\n";
        meta << "      \"rendered_bytes\": " << rendered.size() << ",\n";
        meta << "      \"keep_start\": " << keep_start << ",\n";
        meta << "      \"top1_token\": " << top1 << ",\n";
        meta << "      \"token_ids\": [";
        for (size_t ti = 0; ti < ids.size(); ++ti) {
            if (ti) meta << ",";
            meta << ids[ti];
        }
        meta << "],\n";
        meta << "      \"byte_spans\": [";
        for (size_t ti = 0; ti < spans.size(); ++ti) {
            if (ti) meta << ",";
            meta << "[" << spans[ti].first << "," << spans[ti].second << "]";
        }
        meta << "],\n";
        meta << "      \"taps\": {\n";
        for (size_t wi = 0; wi < wanted.size(); ++wi) {
            const auto &ti = taps[wanted[wi]];
            uint64_t nbytes = (uint64_t)ti.bf16.size() * sizeof(uint16_t);
            if (std::fwrite(ti.bf16.data(), 1, nbytes, binf) != nbytes) {
                std::fprintf(stderr, "write error on %s\n", bin_path.c_str());
                return 1;
            }
            if (wi) meta << ",\n";
            meta << "        \"" << wanted[wi] << "\": {\"offset\": " << byte_offset
                 << ", \"rows\": " << ti.rows << ", \"cols\": " << ti.cols
                 << ", \"nbytes\": " << nbytes << "}";
            byte_offset += nbytes;
        }
        meta << "\n      }\n";
        meta << "    }";

        if ((idx + 1) % 20 == 0 || idx + 1 == lines.size()) {
            std::fprintf(stderr, "  exported %zu / %zu prompts (%.1f MiB written)\n",
                         idx + 1, lines.size(), (double)byte_offset / (1024.0 * 1024.0));
        }
    }

    meta << "\n  ]\n}\n";
    meta.close();
    std::fclose(binf);
    std::fprintf(stderr, "done! total %.1f MiB -> %s\n",
                 (double)byte_offset / (1024.0 * 1024.0), bin_path.c_str());
    return 0;
}
