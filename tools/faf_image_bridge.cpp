// Clean-room standalone companion binary for Qwen-Image 2.1 Turbo on AMD Strix Halo (gfx1151).
// Built around encoder-agnostic ConditioningInput / ConditioningSource (runtime/qwen_image21_cond.hpp)
// and ImageJob (runtime/qwen_image21.hpp) so QwenImage21Dit and QwenImage21VaeDecoder stay strictly
// independent of the conditioning source (precomputed fixture, native Qwen3-VL-8B, or future resident
// faf Qwen adapter).
//
// Usage:
//   faf_image_bridge --dit DIT.faf --vae VAE.faf [--encoder Q3VL.faf --tokenizer TOK.json --prompt "..."]
//                    [--cond-bin FILE [--cond-rows N] [--cond-mask FILE]] [--decode-latent FILE]
//                    [--noise-bin FILE] [--sigmas-csv s0,s1,...] --out out.png
//                    [--res 1024] [--steps 8] [--mu 0.69] [--seed 0]
//                    [--on-demand-encoder] [--cond-cache-dir DIR [--cond-cache-max-mb 256]]
//                    [--verify-det] [--profile] [--profile-json FILE]
//                    [--dump-cond FILE] [--dump-sigmas FILE] [--dump-block0 FILE]
//                    [--dump-step0-vel FILE] [--dump-step0-lat FILE] [--dump-latent FILE]
//                    [--dump-vae-in FILE] [--dump-rgba FILE]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen3vl_text.hpp"
#include "runtime/qwen_image21.hpp"
#include "runtime/qwen_image21_cond.hpp"
#include "runtime/qwen_image21_vae.hpp"
#include "serve/tokenizer.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char *kSystemPrompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
constexpr const char *kCondContract =
    "qwen3vl_prenorm_bf16_v1|drop_sys_turn=1|cols=4096|max_seq=512";

std::string render_t2i_template(const std::string &prompt) {
    return std::string(kSystemPrompt) + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

struct MemSnapshot {
    double rss_mb = 0.0;
    double hwm_mb = 0.0;
    double hip_used_mb = 0.0;
    double hip_total_mb = 0.0;
};

MemSnapshot sample_mem() {
    MemSnapshot m;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        long kb = 0;
        if (std::sscanf(line.c_str(), "VmRSS: %ld kB", &kb) == 1) m.rss_mb = (double)kb / 1024.0;
        if (std::sscanf(line.c_str(), "VmHWM: %ld kB", &kb) == 1) m.hwm_mb = (double)kb / 1024.0;
    }
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess) {
        m.hip_total_mb = (double)total_b / (1024.0 * 1024.0);
        m.hip_used_mb = (double)(total_b - free_b) / (1024.0 * 1024.0);
    }
    return m;
}

struct Args {
    std::string dit, vae, encoder, tokenizer, prompt, out = "out.png";
    std::string cond_bin, cond_mask, decode_latent, noise_bin, sigmas_csv;
    std::string cond_cache_dir;
    size_t cond_cache_max_mb = 256;
    std::string dump_cond, dump_sigmas, dump_block0, dump_step0_vel, dump_step0_lat;
    std::string dump_latent, dump_vae_in, dump_rgba, profile_json;
    int64_t cond_rows = 0;
    int64_t res = 1024, steps = 8;
    float mu = 0.69f;
    uint64_t seed = 0;
    bool on_demand_encoder = false;
    bool no_prefix_cache = false;
    bool verify_det = false;
    bool profile = false;
    int64_t warm_repeats = 0;
    int png_level = 1;
};

Args parse_args(int argc, char **argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        auto need = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing arg for %s\n", k.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (k == "--dit") a.dit = need();
        else if (k == "--vae") a.vae = need();
        else if (k == "--encoder") a.encoder = need();
        else if (k == "--tokenizer") a.tokenizer = need();
        else if (k == "--prompt") a.prompt = need();
        else if (k == "--out") a.out = need();
        else if (k == "--cond-bin") a.cond_bin = need();
        else if (k == "--cond-rows") a.cond_rows = std::stoll(need());
        else if (k == "--cond-mask") a.cond_mask = need();
        else if (k == "--decode-latent") a.decode_latent = need();
        else if (k == "--noise-bin") a.noise_bin = need();
        else if (k == "--sigmas-csv") a.sigmas_csv = need();
        else if (k == "--dump-cond") a.dump_cond = need();
        else if (k == "--dump-sigmas") a.dump_sigmas = need();
        else if (k == "--dump-block0") a.dump_block0 = need();
        else if (k == "--dump-step0-vel") a.dump_step0_vel = need();
        else if (k == "--dump-step0-lat") a.dump_step0_lat = need();
        else if (k == "--dump-latent") a.dump_latent = need();
        else if (k == "--dump-vae-in") a.dump_vae_in = need();
        else if (k == "--dump-rgba") a.dump_rgba = need();
        else if (k == "--profile-json") { a.profile_json = need(); a.profile = true; }
        else if (k == "--res") a.res = std::stoll(need());
        else if (k == "--steps") a.steps = std::stoll(need());
        else if (k == "--mu") a.mu = std::stof(need());
        else if (k == "--seed") a.seed = std::stoull(need());
        else if (k == "--on-demand-encoder") a.on_demand_encoder = true;
        else if (k == "--cond-cache-dir") a.cond_cache_dir = need();
        else if (k == "--cond-cache-max-mb") a.cond_cache_max_mb = (size_t)std::stoull(need());
        else if (k == "--no-prefix-cache") a.no_prefix_cache = true;
        else if (k == "--warm-repeats") a.warm_repeats = std::stoll(need());
        else if (k == "--png-level") a.png_level = std::stoi(need());
        else if (k == "--verify-det") a.verify_det = true;
        else if (k == "--profile") a.profile = true;
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); std::exit(2); }
    }
    FAF_CHECK(!a.vae.empty(), "--vae required");
    if (a.decode_latent.empty()) FAF_CHECK(!a.dit.empty(), "--dit required unless --decode-latent is set");
    FAF_CHECK(a.res % 16 == 0 && a.res >= 64 && a.res <= 1024, "--res must be multiple of 16 in [64, 1024]");
    return a;
}

std::vector<float> make_initial_latent(uint64_t seed, int64_t n) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> z((size_t)n);
    for (int64_t i = 0; i < n; ++i) z[(size_t)i] = dist(rng);
    return z;
}

std::vector<float> read_f32_bin(const std::string &path, int64_t expected_n) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    FAF_CHECK(bool(f), "cannot open ", path);
    size_t nbytes = (size_t)f.tellg();
    FAF_CHECK(nbytes == (size_t)expected_n * 4, "f32 bin size mismatch on ", path, ": got ", nbytes,
              " expected ", (size_t)expected_n * 4);
    f.seekg(0);
    std::vector<float> buf((size_t)expected_n);
    f.read(reinterpret_cast<char *>(buf.data()), (std::streamsize)nbytes);
    return buf;
}

std::vector<float> parse_sigmas_csv(const std::string &csv) {
    std::vector<float> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::stof(tok));
    }
    return out;
}

void write_bin(const std::string &path, const void *data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    FAF_CHECK(bool(f), "cannot open ", path);
    f.write(static_cast<const char *>(data), (std::streamsize)bytes);
}

void write_profile_json(const std::string &path, const Args &a,
                        const std::string &cond_cache_status, const std::string &cond_cache_key,
                        double cond_cache_ms,
                        double enc_load_ms, double enc_fwd_ms,
                        double dit_load_ms, const faf::DitProfile &dp,
                        double vae_load_ms, const faf::VaeProfile &vp,
                        double png_save_ms,
                        const MemSnapshot &mem_start, const MemSnapshot &mem_enc,
                        const MemSnapshot &mem_dit, const MemSnapshot &mem_vae) {
    std::ofstream f(path);
    FAF_CHECK(bool(f), "cannot open profile json: ", path);
    f << "{\n";
    f << "  \"res\": " << a.res << ", \"steps\": " << a.steps << ", \"mu\": " << a.mu
      << ", \"prefix_cache\": " << (a.no_prefix_cache ? "false" : "true")
      << ", \"cond_cache\": \"" << cond_cache_status << "\""
      << ", \"cond_cache_key\": \"" << cond_cache_key << "\""
      << ", \"cond_cache_ms\": " << cond_cache_ms << ",\n";
    f << "  \"encoder_load_ms\": " << enc_load_ms << ",\n";
    f << "  \"encoder_forward_ms\": " << enc_fwd_ms << ",\n";
    f << "  \"dit_load_ms\": " << dit_load_ms << ",\n";
    f << "  \"dit\": {\n";
    f << "    \"total_ms\": " << dp.total_ms << ", \"step0_ms\": " << dp.step0_ms
      << ", \"cached_steps_ms\": " << dp.cached_steps_ms << ",\n";
    f << "    \"embed_pack_ms\": " << dp.embed_pack_ms << ", \"norm_ms\": " << dp.norm_ms
      << ", \"attn_proj_ms\": " << dp.attn_proj_ms << ", \"rope_ms\": " << dp.rope_ms
      << ", \"attn_ms\": " << dp.attn_ms << ", \"ffn_ms\": " << dp.ffn_ms
      << ", \"residual_ms\": " << dp.residual_ms << ", \"final_proj_ms\": " << dp.final_proj_ms
      << ", \"euler_ms\": " << dp.euler_ms << "\n";
    f << "  },\n";
    f << "  \"vae_load_ms\": " << vae_load_ms << ",\n";
    f << "  \"vae\": {\n";
    f << "    \"total_ms\": " << vp.total_ms << ", \"denorm_ms\": " << vp.denorm_ms
      << ", \"conv1x1_ms\": " << vp.conv1x1_ms << ", \"conv1x1_calls\": " << vp.conv1x1_calls
      << ", \"conv3x3_ms\": " << vp.conv3x3_ms << ", \"conv3x3_calls\": " << vp.conv3x3_calls
      << ", \"norm_ms\": " << vp.norm_ms << ", \"mid_attn_ms\": " << vp.mid_attn_ms
      << ", \"upsample_ms\": " << vp.upsample_ms << ", \"dup_up_ms\": " << vp.dup_up_ms
      << ", \"add_ms\": " << vp.add_ms << ", \"rgba_pack_ms\": " << vp.rgba_pack_ms << "\n";
    f << "  },\n";
    f << "  \"png_level\": " << a.png_level << ",\n";
    f << "  \"png_save_ms\": " << png_save_ms << ",\n";
    f << "  \"memory_mb\": {\n";
    f << "    \"start_rss\": " << mem_start.rss_mb << ", \"start_hip_used\": " << mem_start.hip_used_mb << ",\n";
    f << "    \"post_enc_rss\": " << mem_enc.rss_mb << ", \"post_enc_hip_used\": " << mem_enc.hip_used_mb << ",\n";
    f << "    \"post_dit_rss\": " << mem_dit.rss_mb << ", \"post_dit_hip_used\": " << mem_dit.hip_used_mb << ",\n";
    f << "    \"post_vae_rss\": " << mem_vae.rss_mb << ", \"post_vae_hip_used\": " << mem_vae.hip_used_mb << ",\n";
    f << "    \"peak_hwm\": " << mem_vae.hwm_mb << ", \"hip_total\": " << mem_vae.hip_total_mb << "\n";
    f << "  }\n";
    f << "}\n";
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const Args a = parse_args(argc, argv);
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "create stream");

        const int64_t lh = a.res / 16, lw = a.res / 16;
        const int64_t lat_n = faf::QwenImage21Dit::kLatentCh * lh * lw;

        auto ms_since = [](std::chrono::steady_clock::time_point s, std::chrono::steady_clock::time_point e) {
            return std::chrono::duration<double, std::milli>(e - s).count();
        };

        MemSnapshot mem_start = sample_mem(), mem_enc = mem_start, mem_dit = mem_start, mem_vae = mem_start;
        double enc_load_ms = 0.0, enc_fwd_ms = 0.0, cond_cache_ms = 0.0, dit_load_ms = 0.0, vae_load_ms = 0.0, png_save_ms = 0.0;
        std::string cond_cache_status = "off", cond_cache_key_hex;
        faf::DitProfile dit_prof;
        faf::VaeProfile vae_prof;

        faf::DeviceBuffer<float> z_final;

        if (!a.decode_latent.empty()) {
            auto zh = read_f32_bin(a.decode_latent, lat_n);
            z_final = faf::DeviceBuffer<float>((size_t)lat_n, "decode_latent");
            FAF_HIP_CHECK(hipMemcpyAsync(z_final.get(), zh.data(), (size_t)lat_n * 4,
                                         hipMemcpyHostToDevice, stream), "decode_latent H2D");
            FAF_HIP_CHECK(hipStreamSynchronize(stream), "decode_latent sync");
            std::fprintf(stderr, "loaded latent [%lld, %lld, %lld] from %s (VAE-only mode)\n",
                         (long long)faf::QwenImage21Dit::kLatentCh, (long long)lh, (long long)lw,
                         a.decode_latent.c_str());
        } else {
            // Stage 1: Supply ConditioningInput (precomputed, native Qwen3-VL-8B, or future resident adapter)
            faf::ConditioningInput cond;
            if (!a.cond_bin.empty()) {
                auto t0 = std::chrono::steady_clock::now();
                cond = faf::load_precomputed_conditioning(a.cond_bin, a.cond_rows, a.cond_mask, stream);
                enc_load_ms = ms_since(t0, std::chrono::steady_clock::now());
                std::fprintf(stderr, "loaded conditioning [%lld, %lld] source=%s from %s\n",
                             (long long)cond.rows, (long long)cond.cols,
                             cond.source_kind.c_str(), a.cond_bin.c_str());
            } else {
                FAF_CHECK(!a.encoder.empty() && !a.tokenizer.empty() && !a.prompt.empty(),
                          "--encoder, --tokenizer, and --prompt required (or pass --cond-bin / --decode-latent)");
                bool cache_hit = false;
                faf::CondCacheKey ckey;
                if (!a.cond_cache_dir.empty()) {
                    auto t_ck0 = std::chrono::steady_clock::now();
                    const std::string tmpl_sig = std::string(kSystemPrompt) + "<|im_start|>user\n{PROMPT}<|im_end|>\n<|im_start|>assistant\n";
                    ckey = faf::compute_cond_cache_key(a.encoder, a.tokenizer, tmpl_sig, kCondContract, a.prompt);
                    cond_cache_key_hex = ckey.hex;
                    std::string miss_reason;
                    cache_hit = faf::cond_cache_load(a.cond_cache_dir, ckey, 4096, cond, miss_reason, stream);
                    cond_cache_ms = ms_since(t_ck0, std::chrono::steady_clock::now());
                    if (cache_hit) {
                        cond_cache_status = "hit";
                        mem_enc = sample_mem();
                        std::fprintf(stderr,
                                     "cond_cache=hit key=%s rows=%lld cols=%lld bytes=%zu (%.1f ms, encoder skipped)\n",
                                     ckey.hex.substr(0, 16).c_str(),
                                     (long long)cond.rows, (long long)cond.cols,
                                     (size_t)(cond.rows * cond.cols * 2), cond_cache_ms);
                    } else {
                        cond_cache_status = "miss";
                        std::fprintf(stderr, "cond_cache=miss key=%s reason=%s (%.1f ms)\n",
                                     ckey.hex.substr(0, 16).c_str(), miss_reason.c_str(), cond_cache_ms);
                    }
                }
                if (!cache_hit) {
                    faf::Tokenizer tok(a.tokenizer);
                    int32_t im_start_id = tok.id_of("<|im_start|>");
                    std::string rendered = render_t2i_template(a.prompt);
                    auto ids = tok.encode(rendered);
                    int im_cnt = 0;
                    int64_t keep_start = 0;
                    for (size_t i = 0; i < ids.size(); ++i) {
                        if (ids[i] == im_start_id && ++im_cnt == 2) { keep_start = (int64_t)i; break; }
                    }
                    {
                        auto t_l0 = std::chrono::steady_clock::now();
                        auto enc = std::make_unique<faf::Qwen3VlTextModel>(a.encoder, 512);
                        auto t_l1 = std::chrono::steady_clock::now();
                        enc_load_ms = ms_since(t_l0, t_l1);
                        cond = enc->encode_tokens(ids, keep_start, stream);
                        FAF_HIP_CHECK(hipStreamSynchronize(stream), "q3vl sync");
                        enc_fwd_ms = ms_since(t_l1, std::chrono::steady_clock::now());
                        mem_enc = sample_mem();
                        std::fprintf(stderr, "encoded %zu tokens -> kept [%lld, %lld] source=%s (load %.2fs, fwd %.2fs)%s\n",
                                     ids.size(), (long long)cond.rows, (long long)cond.cols, cond.source_kind.c_str(),
                                     enc_load_ms / 1000.0, enc_fwd_ms / 1000.0,
                                     a.on_demand_encoder ? " [unloading]" : "");
                    }
                    if (!a.cond_cache_dir.empty()) {
                        auto t_cs0 = std::chrono::steady_clock::now();
                        size_t wb = faf::cond_cache_store(a.cond_cache_dir, ckey, cond,
                                                          keep_start, (int64_t)ids.size(),
                                                          a.cond_cache_max_mb, stream);
                        double cs_ms = ms_since(t_cs0, std::chrono::steady_clock::now());
                        cond_cache_ms += cs_ms;
                        std::fprintf(stderr, "cond_cache=stored key=%s bytes=%zu max_mb=%zu (%.1f ms)\n",
                                     ckey.hex.substr(0, 16).c_str(), wb, a.cond_cache_max_mb, cs_ms);
                    }
                }
            }
            if (!a.dump_cond.empty()) {
                std::vector<uint16_t> host((size_t)(cond.rows * cond.cols));
                FAF_HIP_CHECK(hipMemcpy(host.data(), cond.bf16.get(), host.size() * 2, hipMemcpyDeviceToHost),
                              "dump cond");
                write_bin(a.dump_cond, host.data(), host.size() * 2);
                std::fprintf(stderr, "dumped conditioning -> %s (%zu bytes)\n", a.dump_cond.c_str(), host.size() * 2);
            }

            // Stage 2: Initial noise + sigma schedule
            auto z0_h = !a.noise_bin.empty() ? read_f32_bin(a.noise_bin, lat_n)
                                             : make_initial_latent(a.seed, lat_n);
            faf::DeviceBuffer<float> z0((size_t)lat_n, "z0");
            FAF_HIP_CHECK(hipMemcpyAsync(z0.get(), z0_h.data(), (size_t)lat_n * 4,
                                         hipMemcpyHostToDevice, stream), "z0 H2D");

            std::vector<float> sigmas_override;
            if (!a.sigmas_csv.empty()) sigmas_override = parse_sigmas_csv(a.sigmas_csv);

            faf::ImageJob job;
            job.width = a.res;
            job.height = a.res;
            job.steps = a.steps;
            job.mu = a.mu;
            job.seed = a.seed;
            job.use_prefix_cache = !a.no_prefix_cache;

            const bool want_trace = !a.dump_sigmas.empty() || !a.dump_block0.empty()
                                 || !a.dump_step0_vel.empty() || !a.dump_step0_lat.empty();
            faf::DitTrace trace;

            {
                auto t_dl0 = std::chrono::steady_clock::now();
                faf::QwenImage21Dit dit(a.dit, 512, lh, lw);
                dit_load_ms = ms_since(t_dl0, std::chrono::steady_clock::now());

                auto t_d0 = std::chrono::steady_clock::now();
                z_final = dit.sample(cond, z0, job, stream, nullptr,
                                     a.profile ? &dit_prof : nullptr,
                                     want_trace ? &trace : nullptr,
                                     sigmas_override.empty() ? nullptr : &sigmas_override);
                FAF_HIP_CHECK(hipStreamSynchronize(stream), "dit sync");
                auto t_d1 = std::chrono::steady_clock::now();
                mem_dit = sample_mem();
                std::fprintf(stderr, "DiT %lld steps (%lldx%lld, prefix_cache=%s) load %.2fs, run %.2fs (cold)\n",
                             (long long)a.steps, (long long)a.res, (long long)a.res,
                             job.use_prefix_cache ? "on" : "off",
                             dit_load_ms / 1000.0, ms_since(t_d0, t_d1) / 1000.0);

                for (int64_t wr = 0; wr < a.warm_repeats; ++wr) {
                    faf::DitProfile wp;
                    auto tw0 = std::chrono::steady_clock::now();
                    auto zw = dit.sample(cond, z0, job, stream, nullptr,
                                         a.profile ? &wp : nullptr, nullptr,
                                         sigmas_override.empty() ? nullptr : &sigmas_override);
                    FAF_HIP_CHECK(hipStreamSynchronize(stream), "dit warm sync");
                    auto tw1 = std::chrono::steady_clock::now();
                    std::fprintf(stderr, "DiT warm repeat %lld: %.2fs (step0 %.1f ms | cached %.1f ms | attn %.1f ms)\n",
                                 (long long)(wr + 1), ms_since(tw0, tw1) / 1000.0,
                                 wp.step0_ms, wp.cached_steps_ms, wp.attn_ms);
                    (void)zw;
                }

                if (want_trace) {
                    if (!a.dump_sigmas.empty()) {
                        write_bin(a.dump_sigmas, trace.sigmas.data(), trace.sigmas.size() * 4);
                    }
                    if (!a.dump_block0.empty() && !trace.block0_out_bf16.empty()) {
                        write_bin(a.dump_block0, trace.block0_out_bf16.data(), trace.block0_out_bf16.size() * 2);
                    }
                    if (!a.dump_step0_vel.empty() && !trace.step0_vel_f32.empty()) {
                        write_bin(a.dump_step0_vel, trace.step0_vel_f32.data(), trace.step0_vel_f32.size() * 4);
                    }
                    if (!a.dump_step0_lat.empty() && !trace.step0_lat_f32.empty()) {
                        write_bin(a.dump_step0_lat, trace.step0_lat_f32.data(), trace.step0_lat_f32.size() * 4);
                    }
                }

                if (a.verify_det) {
                    auto z_rep = dit.sample(cond, z0, job, stream, nullptr, nullptr, nullptr,
                                            sigmas_override.empty() ? nullptr : &sigmas_override);
                    FAF_HIP_CHECK(hipStreamSynchronize(stream), "det sync");
                    std::vector<float> h1((size_t)lat_n), h2((size_t)lat_n);
                    FAF_HIP_CHECK(hipMemcpy(h1.data(), z_final.get(), (size_t)lat_n * 4, hipMemcpyDeviceToHost), "d1");
                    FAF_HIP_CHECK(hipMemcpy(h2.data(), z_rep.get(), (size_t)lat_n * 4, hipMemcpyDeviceToHost), "d2");
                    bool exact = (h1 == h2);
                    std::fprintf(stderr, "verify_det: latent_bit_identical=%s\n", exact ? "TRUE" : "FALSE");
                    if (!exact) return 3;
                }
            }

            if (!a.dump_latent.empty()) {
                std::vector<float> h((size_t)lat_n);
                FAF_HIP_CHECK(hipMemcpy(h.data(), z_final.get(), (size_t)lat_n * 4, hipMemcpyDeviceToHost), "dump lat");
                write_bin(a.dump_latent, h.data(), h.size() * 4);
            }
        }

        // Stage 3: Decode RGBA via 64-ch VAE & export PNG
        std::vector<float> vae_in_h;
        auto t_vl0 = std::chrono::steady_clock::now();
        faf::QwenImage21VaeDecoder vae(a.vae);
        vae_load_ms = ms_since(t_vl0, std::chrono::steady_clock::now());

        auto t_v0 = std::chrono::steady_clock::now();
        auto rgba = vae.decode_rgba(z_final.get(), lh, lw, stream,
                                    a.profile ? &vae_prof : nullptr,
                                    !a.dump_vae_in.empty() ? &vae_in_h : nullptr);
        auto t_v1 = std::chrono::steady_clock::now();
        mem_vae = sample_mem();

        if (!a.dump_vae_in.empty()) write_bin(a.dump_vae_in, vae_in_h.data(), vae_in_h.size() * 4);
        if (!a.dump_rgba.empty()) write_bin(a.dump_rgba, rgba.data(), rgba.size());

        auto t_p0 = std::chrono::steady_clock::now();
        bool ok = faf::QwenImage21VaeDecoder::save_png(a.out, rgba.data(), (int)a.res, (int)a.res, a.png_level);
        png_save_ms = ms_since(t_p0, std::chrono::steady_clock::now());
        FAF_CHECK(ok, "failed to write PNG: ", a.out);

        std::fprintf(stderr, "VAE load %.2fs, decode %.2fs, PNG save %.3fs -> %s (%lldx%lld RGBA)\n",
                     vae_load_ms / 1000.0, ms_since(t_v0, t_v1) / 1000.0, png_save_ms / 1000.0,
                     a.out.c_str(), (long long)a.res, (long long)a.res);

        if (a.profile) {
            std::fprintf(stderr,
                         "\n=== PROFILE (%lldx%lld, %lld steps) ===\n"
                         "  Encoder:     load %.1f ms | fwd %.1f ms\n"
                         "  DiT:         load %.1f ms | total %.1f ms (step0 %.1f ms | cached %.1f ms)\n"
                         "    embed/mod: %.1f ms | norm: %.1f ms | attn_proj: %.1f ms | rope: %.1f ms\n"
                         "      proj detail: qkv_pack %.1f | q %.1f | k %.1f | v %.1f | out_pack %.1f | o %.1f ms\n"
                         "    attn:      %.1f ms | ffn:  %.1f ms | residual:  %.1f ms | final: %.1f ms | euler: %.1f ms\n"
                         "      ffn detail:  in_pack %.1f | gate %.1f | up %.1f | swiglu %.1f | act_pack %.1f | down %.1f ms\n"
                         "  VAE:         load %.1f ms | total %.1f ms\n"
                         "    denorm:    %.1f ms | conv1x1(%lld): %.1f ms | conv3x3(%lld): %.1f ms\n"
                         "    norm:      %.1f ms | mid_attn: %.1f ms | upsample: %.1f ms | dup_up: %.1f ms | add: %.1f ms | rgba: %.1f ms\n"
                         "  PNG save:    %.1f ms\n"
                         "  Memory (MB): HWM=%.1f | HIP total=%.1f | start=%.1f | enc=%.1f | dit=%.1f | vae=%.1f\n",
                         (long long)a.res, (long long)a.res, (long long)a.steps,
                         enc_load_ms, enc_fwd_ms,
                         dit_load_ms, dit_prof.total_ms, dit_prof.step0_ms, dit_prof.cached_steps_ms,
                         dit_prof.embed_pack_ms, dit_prof.norm_ms, dit_prof.attn_proj_ms, dit_prof.rope_ms,
                         dit_prof.qkv_pack_ms, dit_prof.q_proj_ms, dit_prof.k_proj_ms, dit_prof.v_proj_ms,
                         dit_prof.out_pack_ms, dit_prof.o_proj_ms,
                         dit_prof.attn_ms, dit_prof.ffn_ms, dit_prof.residual_ms, dit_prof.final_proj_ms, dit_prof.euler_ms,
                         dit_prof.ffn_pack_in_ms, dit_prof.ffn_gate_ms, dit_prof.ffn_up_ms,
                         dit_prof.ffn_swiglu_ms, dit_prof.ffn_pack_act_ms, dit_prof.ffn_down_ms,
                         vae_load_ms, vae_prof.total_ms,
                         vae_prof.denorm_ms, (long long)vae_prof.conv1x1_calls, vae_prof.conv1x1_ms,
                         (long long)vae_prof.conv3x3_calls, vae_prof.conv3x3_ms,
                         vae_prof.norm_ms, vae_prof.mid_attn_ms, vae_prof.upsample_ms, vae_prof.dup_up_ms,
                         vae_prof.add_ms, vae_prof.rgba_pack_ms,
                         png_save_ms,
                         mem_vae.hwm_mb, mem_vae.hip_total_mb,
                         mem_start.hip_used_mb, mem_enc.hip_used_mb, mem_dit.hip_used_mb, mem_vae.hip_used_mb);
            if (!a.profile_json.empty()) {
                write_profile_json(a.profile_json, a, cond_cache_status, cond_cache_key_hex, cond_cache_ms,
                                   enc_load_ms, enc_fwd_ms,
                                   dit_load_ms, dit_prof, vae_load_ms, vae_prof,
                                   png_save_ms, mem_start, mem_enc, mem_dit, mem_vae);
            }
        }

        FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
