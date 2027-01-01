// Clean-room standalone companion binary for Qwen-Image 2.1 Turbo on AMD Strix Halo (gfx1151).
// Built around encoder-agnostic ConditioningInput / ConditioningSource (runtime/qwen_image21_cond.hpp)
// and ImageJob (runtime/qwen_image21.hpp) so QwenImage21Dit and QwenImage21VaeDecoder stay strictly
// independent of the conditioning source (precomputed fixture, native Qwen3-VL-8B, or future resident
// faf Qwen adapter).
//
// Usage (one-shot):
//   faf_image_bridge --dit DIT.faf --vae VAE.faf [--encoder Q3VL.faf --tokenizer TOK.json --prompt "..."]
//                    [--cond-bin FILE [--cond-rows N] [--cond-mask FILE]] [--decode-latent FILE]
//                    [--noise-bin FILE] [--sigmas-csv s0,s1,...] --out out.png
//                    [--res 1024] [--steps 8] [--mu 0.69] [--seed 0] [--png-level 1]
//                    [--on-demand-encoder] [--cond-cache-dir DIR [--cond-cache-max-mb 256]]
//                    [--verify-det] [--profile] [--profile-json FILE]
//                    [--dump-cond FILE] [--dump-sigmas FILE] [--dump-block0 FILE]
//                    [--dump-step0-vel FILE] [--dump-step0-lat FILE] [--dump-latent FILE]
//                    [--dump-vae-in FILE] [--dump-rgba FILE]
//
// Usage (persistent worker, IP-003):
//   faf_image_bridge --dit DIT.faf --vae VAE.faf [--encoder Q3VL.faf --tokenizer TOK.json]
//                    [--cond-cache-dir DIR [--cond-cache-max-mb 256]]
//                    [--serve-jsonl] [--listen 127.0.0.1:PORT]
//                    [--keep-vae-pool | --no-keep-vae-pool] [--idle-unload-s 0]

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "runtime/device_buffer.hpp"
#include "runtime/qwen3vl_text.hpp"
#include "runtime/qwen_image21.hpp"
#include "runtime/qwen_image21_cond.hpp"
#include "runtime/qwen_image21_vae.hpp"
#include "serve/json.hpp"
#include "serve/tokenizer.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <thread>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

volatile sig_atomic_t g_stop = 0;

void on_stop_signal(int) {
    g_stop = 1;
}

void install_signal_handlers() {
    std::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = on_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;  // do not restart poll() so SIGTERM/SIGINT wakes promptly
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
}

constexpr const char *kSystemPrompt =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n";
constexpr const char *kCondContract =
    "qwen3vl_prenorm_bf16_v1|drop_sys_turn=1|cols=4096|max_seq=512";

std::string render_t2i_template(const std::string &prompt) {
    return std::string(kSystemPrompt) + "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
}

double ms_since(std::chrono::steady_clock::time_point s, std::chrono::steady_clock::time_point e) {
    return std::chrono::duration<double, std::milli>(e - s).count();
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

std::string b64_encode(const uint8_t *data, size_t len) {
    static constexpr char kTab[65] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = ((uint32_t)data[i]) << 16;
        if (i + 1 < len) v |= ((uint32_t)data[i + 1]) << 8;
        if (i + 2 < len) v |= ((uint32_t)data[i + 2]);
        out.push_back(kTab[(v >> 18) & 0x3fu]);
        out.push_back(kTab[(v >> 12) & 0x3fu]);
        out.push_back(i + 1 < len ? kTab[(v >> 6) & 0x3fu] : '=');
        out.push_back(i + 2 < len ? kTab[v & 0x3fu] : '=');
    }
    return out;
}

struct Args {
    std::string dit, vae, encoder, tokenizer, prompt, out = "out.png";
    std::string cond_bin, cond_mask, decode_latent, noise_bin, sigmas_csv;
    std::string cond_cache_dir;
    size_t cond_cache_max_mb = 256;
    std::string dump_cond, dump_sigmas, dump_block0, dump_step0_vel, dump_step0_lat;
    std::string dump_latent, dump_vae_in, dump_rgba, profile_json;
    std::string listen;
    int64_t cond_rows = 0;
    int64_t res = 1024, steps = 8;
    float mu = 0.69f;
    uint64_t seed = 0;
    bool on_demand_encoder = false;
    bool no_prefix_cache = false;
    bool verify_det = false;
    bool profile = false;
    bool serve_jsonl = false;
    bool keep_vae_pool_set = false;
    bool keep_vae_pool = false;
    int64_t idle_unload_s = 0;
    int64_t warm_repeats = 0;
    int png_level = 1;
    std::string coop_ctrl_path;
    int64_t coop_block_group = 0;       // 0 = step-only ImageJob::yield_cb; 1/2/4 = intra-32-block yields
    int64_t coop_stale_ms = 1500;       // ignore control file if heartbeat older than this
    int64_t coop_max_pause_ms = 600;    // max pause per single yield boundary
    int64_t coop_max_job_pause_ms = 12000; // max cumulative pause per image job
    int64_t coop_active_sleep_ms = 40;  // minimum yield gap while live voice is active
    int64_t coop_poll_ms = 15;          // poll interval while waiting
    std::string coop_policy = "active"; // active (g1_cap60s ref) | deadline
    int64_t coop_margin_ms = 25;        // safety margin added to block_est_ms under deadline policy
    int64_t coop_block_est_ms = 95;     // initial/floor block compute estimate under deadline policy
    int64_t coop_backlog_thresh_ms = 850; // yield immediately when pending_audio_ms >= threshold
    std::string coop_trace_path;        // optional JSONL trace of every yield boundary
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
        else if (k == "--serve-jsonl") a.serve_jsonl = true;
        else if (k == "--listen") a.listen = need();
        else if (k == "--keep-vae-pool") { a.keep_vae_pool_set = true; a.keep_vae_pool = true; }
        else if (k == "--no-keep-vae-pool") { a.keep_vae_pool_set = true; a.keep_vae_pool = false; }
        else if (k == "--idle-unload-s") a.idle_unload_s = std::stoll(need());
        else if (k == "--coop-ctrl-path") a.coop_ctrl_path = need();
        else if (k == "--coop-block-group") a.coop_block_group = std::stoll(need());
        else if (k == "--coop-stale-ms") a.coop_stale_ms = std::stoll(need());
        else if (k == "--coop-max-pause-ms") a.coop_max_pause_ms = std::stoll(need());
        else if (k == "--coop-max-job-pause-ms") a.coop_max_job_pause_ms = std::stoll(need());
        else if (k == "--coop-active-sleep-ms") a.coop_active_sleep_ms = std::stoll(need());
        else if (k == "--coop-poll-ms") a.coop_poll_ms = std::stoll(need());
        else if (k == "--coop-policy") a.coop_policy = need();
        else if (k == "--coop-margin-ms") a.coop_margin_ms = std::stoll(need());
        else if (k == "--coop-block-est-ms") a.coop_block_est_ms = std::stoll(need());
        else if (k == "--coop-backlog-thresh-ms") a.coop_backlog_thresh_ms = std::stoll(need());
        else if (k == "--coop-trace-path") a.coop_trace_path = need();
        else { std::fprintf(stderr, "unknown arg: %s\n", k.c_str()); std::exit(2); }
    }
    FAF_CHECK(!a.vae.empty(), "--vae required");
    if (a.decode_latent.empty()) FAF_CHECK(!a.dit.empty(), "--dit required unless --decode-latent is set");
    FAF_CHECK(a.res % 16 == 0 && a.res >= 64 && a.res <= 1024, "--res must be multiple of 16 in [64, 1024]");
    FAF_CHECK(a.idle_unload_s >= 0, "--idle-unload-s must be >= 0");
    FAF_CHECK(a.coop_block_group >= 0 && a.coop_block_group <= 32, "--coop-block-group must be in [0, 32]");
    FAF_CHECK(a.coop_policy == "active" || a.coop_policy == "deadline", "--coop-policy must be active or deadline");
    if ((a.serve_jsonl || !a.listen.empty()) && !a.keep_vae_pool_set) {
        a.keep_vae_pool = true;  // IP-003 approved default in persistent mode
    }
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

void write_file_bytes(const std::string &path, const std::vector<uint8_t> &bytes) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    FAF_CHECK(fp != nullptr, "cannot open output file: ", path);
    const size_t wr = std::fwrite(bytes.data(), 1, bytes.size(), fp);
    const int cl = std::fclose(fp);
    FAF_CHECK(wr == bytes.size() && cl == 0, "failed writing output file: ", path);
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

// ---------------------------------------------------------------------------
// Persistent Worker (IP-003): JSONL stdio + optional loopback HTTP endpoint
// ---------------------------------------------------------------------------

struct GenRequest {
    std::string id;
    std::string prompt;
    std::string out;
    std::string cond_bin, cond_mask, noise_bin, sigmas_csv, cond_cache_dir;
    std::string dump_cond, dump_latent, dump_vae_in, dump_rgba;
    int64_t cond_rows = 0;
    int64_t res = 1024;
    int64_t steps = 8;
    float mu = 0.69f;
    uint64_t seed = 0;
    bool prefix_cache = true;
    int png_level = 1;
    size_t cond_cache_max_mb = 256;
    bool want_b64 = false;
    bool want_write_file = true;
};

struct GenResult {
    bool ok = false;
    bool cancelled = false;
    std::string id, out, error;
    std::string cond_cache_status = "off", cond_cache_key;
    std::string coop_policy = "off";
    double cond_cache_ms = 0.0;
    double enc_load_ms = 0.0, enc_fwd_ms = 0.0;
    double dit_load_ms = 0.0, vae_load_ms = 0.0;
    double dit_ms = 0.0, vae_ms = 0.0, png_ms = 0.0, total_ms = 0.0;
    int64_t yield_count = 0;
    int64_t yield_paused_count = 0;
    int64_t yield_reclaimed_count = 0;
    double yield_wait_ms = 0.0;
    double max_block_ms = 0.0;
    bool reloaded = false;
    bool pool_released = false;
    size_t png_bytes = 0;
    size_t pool_bytes = 0;
    std::string b64_png;
    MemSnapshot mem;
};

int64_t parse_size_res(const std::string &sz) {
    auto x = sz.find('x');
    if (x == std::string::npos) x = sz.find('X');
    FAF_CHECK(x != std::string::npos, "invalid size (expected WxH): ", sz);
    int64_t w = std::stoll(sz.substr(0, x));
    int64_t h = std::stoll(sz.substr(x + 1));
    FAF_CHECK(w == h, "only square sizes currently supported, got ", sz);
    return w;
}

class PersistentWorker {
public:
    PersistentWorker(const Args &cfg, hipStream_t stream) : cfg_(cfg), stream_(stream) {
        if (!cfg_.tokenizer.empty()) {
            auto t0 = std::chrono::steady_clock::now();
            tok_ = std::make_unique<faf::Tokenizer>(cfg_.tokenizer);
            init_tok_ms_ = ms_since(t0, std::chrono::steady_clock::now());
        }
        load_models(init_dit_ms_, init_vae_ms_);
        last_activity_ = std::chrono::steady_clock::now();
    }

    double init_dit_ms() const { return init_dit_ms_; }
    double init_vae_ms() const { return init_vae_ms_; }
    double init_tok_ms() const { return init_tok_ms_; }
    bool is_loaded() const { return dit_ != nullptr && vae_ != nullptr; }
    size_t pool_bytes() const { return vae_ ? vae_->pool_bytes() : 0u; }

    void load_models(double &dit_ms, double &vae_ms) {
        auto td0 = std::chrono::steady_clock::now();
        if (!dit_) dit_ = std::make_unique<faf::QwenImage21Dit>(cfg_.dit, 512, 64, 64);
        dit_ms = ms_since(td0, std::chrono::steady_clock::now());
        auto tv0 = std::chrono::steady_clock::now();
        if (!vae_) vae_ = std::make_unique<faf::QwenImage21VaeDecoder>(cfg_.vae);
        vae_ms = ms_since(tv0, std::chrono::steady_clock::now());
    }

    void unload_models(double idle_s, bool emit_jsonl) {
        if (!is_loaded()) return;
        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "idle unload sync");
        vae_.reset();
        dit_.reset();
        ++idle_unloads_;
        MemSnapshot m = sample_mem();
        std::fprintf(stderr, "idle_unload after %.1fs (hip_used=%.1f MiB, rss=%.1f MiB)\n",
                     idle_s, m.hip_used_mb, m.rss_mb);
        if (emit_jsonl) {
            faf::json::Value ev = faf::json::Value::object();
            ev.set("event", faf::json::Value::string("idle_unload"));
            ev.set("idle_s", faf::json::Value::number(idle_s));
            ev.set("hip_used_mb", faf::json::Value::number(m.hip_used_mb));
            ev.set("rss_mb", faf::json::Value::number(m.rss_mb));
            std::fputs((ev.dump() + "\n").c_str(), stdout);
            std::fflush(stdout);
        }
    }

    void maybe_idle_unload(bool emit_jsonl) {
        if (cfg_.idle_unload_s <= 0 || !is_loaded()) return;
        double idle_s = ms_since(last_activity_, std::chrono::steady_clock::now()) / 1000.0;
        if (idle_s >= (double)cfg_.idle_unload_s) {
            unload_models(idle_s, emit_jsonl);
        }
    }

    void release_pool() {
        if (vae_) vae_->release_pool();
    }

    faf::json::Value stats_json(const std::string &id, const std::string &cmd) const {
        MemSnapshot m = sample_mem();
        faf::json::Value o = faf::json::Value::object();
        o.set("ok", faf::json::Value::boolean(true));
        if (!id.empty()) o.set("id", faf::json::Value::string(id));
        if (!cmd.empty()) o.set("cmd", faf::json::Value::string(cmd));
        o.set("loaded", faf::json::Value::boolean(is_loaded()));
        o.set("requests", faf::json::Value::integer(requests_));
        o.set("hits", faf::json::Value::integer(hits_));
        o.set("misses", faf::json::Value::integer(misses_));
        o.set("idle_unloads", faf::json::Value::integer(idle_unloads_));
        o.set("pool_released_for_miss", faf::json::Value::integer(pool_released_for_miss_));
        o.set("pool_bytes", faf::json::Value::integer((int64_t)pool_bytes()));
        o.set("hip_used_mb", faf::json::Value::number(m.hip_used_mb));
        o.set("hip_total_mb", faf::json::Value::number(m.hip_total_mb));
        o.set("rss_mb", faf::json::Value::number(m.rss_mb));
        o.set("hwm_mb", faf::json::Value::number(m.hwm_mb));
        return o;
    }

    GenResult generate(const GenRequest &req) {
        auto t_req0 = std::chrono::steady_clock::now();
        GenResult res;
        res.id = req.id;
        res.out = req.out;

        try {
            FAF_CHECK(req.res % 16 == 0 && req.res >= 64 && req.res <= 1024,
                      "res must be multiple of 16 in [64, 1024], got ", req.res);
            FAF_CHECK(req.steps >= 1 && req.steps <= 64, "steps must be in [1, 64], got ", req.steps);
            FAF_CHECK(req.png_level >= 0 && req.png_level <= 9, "png_level must be in [0, 9]");
            if (req.want_write_file) {
                FAF_CHECK(!req.out.empty(), "out path required when writing PNG to disk");
            }

            if (!is_loaded()) {
                load_models(res.dit_load_ms, res.vae_load_ms);
                res.reloaded = true;
            }

            const int64_t lh = req.res / 16, lw = req.res / 16;
            const int64_t lat_n = faf::QwenImage21Dit::kLatentCh * lh * lw;
            const std::string cdir = !req.cond_cache_dir.empty() ? req.cond_cache_dir : cfg_.cond_cache_dir;

            // Stage 1: Conditioning (precomputed fixture, cond_cache hit, or on-demand Qwen3-VL-8B)
            faf::ConditioningInput cond;
            if (!req.cond_bin.empty()) {
                auto t0 = std::chrono::steady_clock::now();
                cond = faf::load_precomputed_conditioning(req.cond_bin, req.cond_rows, req.cond_mask, stream_);
                res.enc_load_ms = ms_since(t0, std::chrono::steady_clock::now());
            } else {
                FAF_CHECK(!cfg_.encoder.empty() && !cfg_.tokenizer.empty() && !req.prompt.empty(),
                          "prompt required (and worker must be started with --encoder and --tokenizer)");
                bool cache_hit = false;
                faf::CondCacheKey ckey;
                if (!cdir.empty()) {
                    auto t_ck0 = std::chrono::steady_clock::now();
                    const std::string tmpl_sig =
                        std::string(kSystemPrompt) + "<|im_start|>user\n{PROMPT}<|im_end|>\n<|im_start|>assistant\n";
                    ckey = faf::compute_cond_cache_key(cfg_.encoder, cfg_.tokenizer, tmpl_sig, kCondContract, req.prompt);
                    res.cond_cache_key = ckey.hex;
                    std::string miss_reason;
                    cache_hit = faf::cond_cache_load(cdir, ckey, 4096, cond, miss_reason, stream_);
                    res.cond_cache_ms = ms_since(t_ck0, std::chrono::steady_clock::now());
                    if (cache_hit) {
                        res.cond_cache_status = "hit";
                        ++hits_;
                    } else {
                        res.cond_cache_status = "miss";
                        ++misses_;
                        std::fprintf(stderr, "cond_cache=miss key=%s reason=%s (%.1f ms)\n",
                                     ckey.hex.substr(0, 16).c_str(), miss_reason.c_str(), res.cond_cache_ms);
                    }
                }
                if (!cache_hit) {
                    if (cdir.empty()) ++misses_;
                    // Safety invariant (IP-003): release retained VaeFloatPool (2.58 GiB) before loading Qwen3-VL-8B.
                    if (vae_ && vae_->pool_bytes() > 0) {
                        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "pre-release pool sync");
                        vae_->release_pool();
                        res.pool_released = true;
                        ++pool_released_for_miss_;
                    }
                    if (!tok_) {
                        tok_ = std::make_unique<faf::Tokenizer>(cfg_.tokenizer);
                    }
                    const int32_t im_start_id = tok_->id_of("<|im_start|>");
                    const std::string rendered = render_t2i_template(req.prompt);
                    const auto ids = tok_->encode(rendered);
                    int im_cnt = 0;
                    int64_t keep_start = 0;
                    for (size_t i = 0; i < ids.size(); ++i) {
                        if (ids[i] == im_start_id && ++im_cnt == 2) { keep_start = (int64_t)i; break; }
                    }
                    {
                        auto t_l0 = std::chrono::steady_clock::now();
                        auto enc = std::make_unique<faf::Qwen3VlTextModel>(cfg_.encoder, 512);
                        auto t_l1 = std::chrono::steady_clock::now();
                        res.enc_load_ms = ms_since(t_l0, t_l1);
                        cond = enc->encode_tokens(ids, keep_start, stream_);
                        FAF_HIP_CHECK(hipStreamSynchronize(stream_), "q3vl sync");
                        res.enc_fwd_ms = ms_since(t_l1, std::chrono::steady_clock::now());
                    }
                    if (!cdir.empty()) {
                        auto t_cs0 = std::chrono::steady_clock::now();
                        (void)faf::cond_cache_store(cdir, ckey, cond, keep_start, (int64_t)ids.size(),
                                                    req.cond_cache_max_mb, stream_);
                        res.cond_cache_ms += ms_since(t_cs0, std::chrono::steady_clock::now());
                    }
                }
            }
            if (!req.dump_cond.empty()) {
                std::vector<uint16_t> host((size_t)(cond.rows * cond.cols));
                FAF_HIP_CHECK(hipMemcpyAsync(host.data(), cond.bf16.get(), host.size() * 2,
                                             hipMemcpyDeviceToHost, stream_), "dump cond");
                FAF_HIP_CHECK(hipStreamSynchronize(stream_), "dump cond sync");
                write_bin(req.dump_cond, host.data(), host.size() * 2);
            }

            // Stage 2: Initial noise + FlowMatch Euler sampling
            auto z0_h = !req.noise_bin.empty() ? read_f32_bin(req.noise_bin, lat_n)
                                               : make_initial_latent(req.seed, lat_n);
            faf::DeviceBuffer<float> z0((size_t)lat_n, "z0");
            FAF_HIP_CHECK(hipMemcpyAsync(z0.get(), z0_h.data(), (size_t)lat_n * 4,
                                         hipMemcpyHostToDevice, stream_), "z0 H2D");
            std::vector<float> sigmas_override;
            if (!req.sigmas_csv.empty()) sigmas_override = parse_sigmas_csv(req.sigmas_csv);

            faf::ImageJob job;
            job.width = req.res;
            job.height = req.res;
            job.steps = req.steps;
            job.mu = req.mu;
            job.seed = req.seed;
            job.use_prefix_cache = req.prefix_cache;
            std::atomic<bool> job_cancel{g_stop != 0};
            job.cancel = &job_cancel;

            res.coop_policy = cfg_.coop_ctrl_path.empty() ? "off" : cfg_.coop_policy;
            std::ofstream coop_trace;
            if (!cfg_.coop_trace_path.empty()) {
                coop_trace.open(cfg_.coop_trace_path, std::ios::out | std::ios::app);
            }
            auto now_unix_ms_fn = []() -> int64_t {
                return std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count();
            };
            struct CoopState {
                bool fresh = false;
                bool live_active = false;
                bool step_in_flight = false;
                bool has_step_in_flight = false;
                bool cancel = false;
                double pending_audio_ms = 0.0;
                int64_t next_deadline_unix_ms = 0;
                double step_est_ms = 0.0;
                bool user_speaking = false;
                bool assistant_speaking = false;
            };
            auto json_num = [](const faf::json::Value *v, const char *k, double def_v) -> double {
                if (!v) return def_v;
                if (v->is_int()) return (double)v->as_int(k);
                if (v->is_number()) return v->as_double(k);
                return def_v;
            };
            auto read_coop_state = [&]() -> CoopState {
                CoopState st;
                if (cfg_.coop_ctrl_path.empty()) return st;
                std::ifstream f(cfg_.coop_ctrl_path);
                if (!f) return st;
                std::ostringstream ss;
                ss << f.rdbuf();
                std::string raw = ss.str();
                if (raw.empty()) return st;
                try {
                    auto j = faf::json::Value::parse(raw);
                    const auto *hb = j.find("heartbeat_unix_ms");
                    if (!hb) return st;
                    int64_t hb_ms = hb->is_int() ? hb->as_int("heartbeat_unix_ms") : (int64_t)hb->as_double("heartbeat_unix_ms");
                    int64_t now_ms = now_unix_ms_fn();
                    if (now_ms - hb_ms > cfg_.coop_stale_ms || hb_ms - now_ms > cfg_.coop_stale_ms) return st;
                    st.fresh = true;
                    if (const auto *act = j.find("live_active"); act && act->is_bool()) st.live_active = act->as_bool("live_active");
                    if (const auto *sif = j.find("step_in_flight"); sif && sif->is_bool()) {
                        st.step_in_flight = sif->as_bool("step_in_flight");
                        st.has_step_in_flight = true;
                    } else {
                        st.step_in_flight = st.live_active;
                    }
                    if (const auto *c = j.find("cancel"); c && c->is_bool()) st.cancel = c->as_bool("cancel");
                    st.pending_audio_ms = json_num(j.find("pending_audio_ms"), "pending_audio_ms", 0.0);
                    st.next_deadline_unix_ms = (int64_t)json_num(j.find("next_deadline_unix_ms"), "next_deadline_unix_ms", 0.0);
                    st.step_est_ms = json_num(j.find("step_est_ms"), "step_est_ms", 0.0);
                    if (const auto *us = j.find("user_speaking"); us && us->is_bool()) st.user_speaking = us->as_bool("user_speaking");
                    if (const auto *as = j.find("assistant_speaking"); as && as->is_bool()) st.assistant_speaking = as->as_bool("assistant_speaking");
                    return st;
                } catch (...) {
                    return CoopState{};  // malformed control file -> fail open (never hang image gen)
                }
            };
            double ema_block_ms = (double)cfg_.coop_block_est_ms;
            auto decide_yield = [&](const CoopState &st, int64_t now_ms, double blk_est_ms) -> std::pair<bool, const char *> {
                if (!st.fresh) return {false, "stale_or_missing"};
                if (cfg_.coop_policy == "deadline") {
                    if (!st.live_active && st.pending_audio_ms <= 0.0) return {false, "idle"};
                    if (st.step_in_flight) return {true, "step_in_flight"};
                    if (st.pending_audio_ms >= (double)cfg_.coop_backlog_thresh_ms) return {true, "backlog"};
                    if (st.next_deadline_unix_ms > 0) {
                        int64_t rem_ms = st.next_deadline_unix_ms - now_ms;
                        double needed_ms = std::max(blk_est_ms, (double)cfg_.coop_block_est_ms) + (double)cfg_.coop_margin_ms;
                        if (rem_ms <= (int64_t)std::ceil(needed_ms)) return {true, "deadline_risk"};
                        return {false, "reclaim_gap"};
                    }
                    return st.live_active ? std::make_pair(true, "active_fallback") : std::make_pair(false, "idle");
                }
                return st.live_active ? std::make_pair(true, "active") : std::make_pair(false, "idle");
            };
            auto emit_trace = [&](const char *event_name, const char *kind, int64_t step_idx, int64_t block_end,
                                  double seg_ms, const CoopState &st, int64_t now_ms, bool yielded,
                                  const char *reason, double paused_ms, double tot_p_ms, bool canc) {
                if (!coop_trace.is_open()) return;
                faf::json::Value t = faf::json::Value::object();
                t.set("event", faf::json::Value::string(event_name));
                t.set("ts_unix_ms", faf::json::Value::integer(now_ms));
                if (!res.id.empty()) t.set("req_id", faf::json::Value::string(res.id));
                t.set("policy", faf::json::Value::string(cfg_.coop_policy));
                t.set("kind", faf::json::Value::string(kind));
                t.set("step", faf::json::Value::integer(step_idx));
                t.set("block_end", faf::json::Value::integer(block_end));
                t.set("seg_ms", faf::json::Value::number(seg_ms));
                t.set("ema_block_ms", faf::json::Value::number(ema_block_ms));
                t.set("fresh", faf::json::Value::boolean(st.fresh));
                t.set("live_active", faf::json::Value::boolean(st.live_active));
                t.set("step_in_flight", faf::json::Value::boolean(st.step_in_flight));
                t.set("pending_audio_ms", faf::json::Value::number(st.pending_audio_ms));
                t.set("rem_deadline_ms", faf::json::Value::integer(st.next_deadline_unix_ms > 0 ? (st.next_deadline_unix_ms - now_ms) : -1));
                t.set("user_speaking", faf::json::Value::boolean(st.user_speaking));
                t.set("assistant_speaking", faf::json::Value::boolean(st.assistant_speaking));
                t.set("yielded", faf::json::Value::boolean(yielded));
                t.set("reason", faf::json::Value::string(reason));
                t.set("paused_ms", faf::json::Value::number(paused_ms));
                t.set("total_paused_ms", faf::json::Value::number(tot_p_ms));
                t.set("cancelled", faf::json::Value::boolean(canc));
                coop_trace << t.dump() << '\n';
                coop_trace.flush();
            };

            auto last_yield_t = std::chrono::steady_clock::now();
            double total_paused_ms = 0.0;
            auto do_coop_yield = [&](const char *kind, int64_t step_idx, int64_t block_end) {
                auto now = std::chrono::steady_clock::now();
                double seg_ms = ms_since(last_yield_t, now);
                if (seg_ms > res.max_block_ms) res.max_block_ms = seg_ms;
                if (std::strcmp(kind, "block") == 0 && seg_ms > 10.0) {
                    double sample_ms = std::min(seg_ms, 400.0);
                    ema_block_ms = std::max((double)cfg_.coop_block_est_ms * 0.5, 0.7 * ema_block_ms + 0.3 * sample_ms);
                }
                int64_t now_ms = now_unix_ms_fn();
                if (g_stop) job_cancel.store(true);
                if (cfg_.coop_ctrl_path.empty() || g_stop) {
                    last_yield_t = now;
                    return;
                }
                ++res.yield_count;
                CoopState st = read_coop_state();
                if (st.cancel) {
                    job_cancel.store(true);
                    emit_trace("yield", kind, step_idx, block_end, seg_ms, st, now_ms, false, "cancel", 0.0, total_paused_ms, true);
                    last_yield_t = std::chrono::steady_clock::now();
                    return;
                }
                if (total_paused_ms >= (double)cfg_.coop_max_job_pause_ms) {
                    emit_trace("yield", kind, step_idx, block_end, seg_ms, st, now_ms, false, "job_pause_cap", 0.0, total_paused_ms, false);
                    last_yield_t = std::chrono::steady_clock::now();
                    return;
                }
                auto [want_yield, reason] = decide_yield(st, now_ms, ema_block_ms);
                double paused = 0.0;
                if (want_yield) {
                    ++res.yield_paused_count;
                    auto p0 = std::chrono::steady_clock::now();
                    emit_trace("pause_enter", kind, step_idx, block_end, seg_ms, st, now_ms, true, reason, 0.0, total_paused_ms, false);
                    int64_t min_ms = std::min(cfg_.coop_active_sleep_ms, cfg_.coop_max_pause_ms);
                    if (min_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(min_ms));
                    while (!g_stop &&
                           ms_since(p0, std::chrono::steady_clock::now()) < (double)cfg_.coop_max_pause_ms &&
                           (total_paused_ms + ms_since(p0, std::chrono::steady_clock::now())) < (double)cfg_.coop_max_job_pause_ms) {
                        CoopState cur = read_coop_state();
                        if (cur.cancel) {
                            job_cancel.store(true);
                            st = cur;
                            reason = "cancel_in_pause";
                            break;
                        }
                        if (!decide_yield(cur, now_unix_ms_fn(), ema_block_ms).first) break;
                        std::this_thread::sleep_for(std::chrono::milliseconds(std::max<int64_t>(1, cfg_.coop_poll_ms)));
                    }
                    if (g_stop) job_cancel.store(true);
                    paused = ms_since(p0, std::chrono::steady_clock::now());
                    total_paused_ms += paused;
                    res.yield_wait_ms += paused;
                } else if (std::strcmp(reason, "reclaim_gap") == 0) {
                    ++res.yield_reclaimed_count;
                }
                emit_trace("yield", kind, step_idx, block_end, seg_ms, st, now_ms, want_yield, reason, paused, total_paused_ms, job_cancel.load());
                last_yield_t = std::chrono::steady_clock::now();
            };

            if (!cfg_.coop_ctrl_path.empty()) {
                job.yield_cb = [&](int64_t step, int64_t /*total_steps*/) { do_coop_yield("step", step, 32); };
                if (cfg_.coop_block_group > 0) {
                    job.block_yield_group = cfg_.coop_block_group;
                    job.block_yield_cb = [&](int64_t step, int64_t b_end, int64_t /*b_tot*/) { do_coop_yield("block", step, b_end); };
                }
            }

            if (g_stop || (!cfg_.coop_ctrl_path.empty() && read_coop_state().cancel)) {
                res.ok = false;
                res.cancelled = true;
                res.error = "cancelled";
                res.pool_bytes = pool_bytes();
                res.mem = sample_mem();
                res.total_ms = ms_since(t_req0, std::chrono::steady_clock::now());
                last_activity_ = std::chrono::steady_clock::now();
                return res;
            }

            auto t_d0 = std::chrono::steady_clock::now();
            last_yield_t = t_d0;
            bool dit_cancelled = false;
            auto z_final = dit_->sample(cond, z0, job, stream_, nullptr, nullptr, nullptr,
                                        sigmas_override.empty() ? nullptr : &sigmas_override,
                                        &dit_cancelled);
            if (g_stop || job_cancel.load() || dit_cancelled || !z_final.get()) {
                (void)hipStreamSynchronize(stream_);
                res.ok = false;
                res.cancelled = true;
                res.error = "cancelled";
                res.dit_ms = ms_since(t_d0, std::chrono::steady_clock::now());
                res.pool_bytes = pool_bytes();
                res.mem = sample_mem();
                res.total_ms = ms_since(t_req0, std::chrono::steady_clock::now());
                last_activity_ = std::chrono::steady_clock::now();
                return res;
            }
            FAF_HIP_CHECK(hipStreamSynchronize(stream_), "dit sync");
            {
                double tail_ms = ms_since(last_yield_t, std::chrono::steady_clock::now());
                if (tail_ms > res.max_block_ms) res.max_block_ms = tail_ms;
            }
            res.dit_ms = ms_since(t_d0, std::chrono::steady_clock::now());

            if (!req.dump_latent.empty()) {
                std::vector<float> h((size_t)lat_n);
                FAF_HIP_CHECK(hipMemcpy(h.data(), z_final.get(), (size_t)lat_n * 4, hipMemcpyDeviceToHost), "dump lat");
                write_bin(req.dump_latent, h.data(), h.size() * 4);
            }

            // Stage 3: VAE decode + lossless PNG encode/write
            std::vector<float> vae_in_h;
            auto t_v0 = std::chrono::steady_clock::now();
            auto rgba = vae_->decode_rgba(z_final.get(), lh, lw, stream_, nullptr,
                                          !req.dump_vae_in.empty() ? &vae_in_h : nullptr,
                                          cfg_.keep_vae_pool);
            res.vae_ms = ms_since(t_v0, std::chrono::steady_clock::now());

            if (!req.dump_vae_in.empty()) write_bin(req.dump_vae_in, vae_in_h.data(), vae_in_h.size() * 4);
            if (!req.dump_rgba.empty()) write_bin(req.dump_rgba, rgba.data(), rgba.size());

            auto t_p0 = std::chrono::steady_clock::now();
            if (req.want_b64) {
                std::vector<uint8_t> png_bytes;
                FAF_CHECK(faf::QwenImage21VaeDecoder::encode_png(png_bytes, rgba.data(), (int)req.res, (int)req.res,
                                                                 req.png_level),
                          "failed to encode PNG");
                res.png_bytes = png_bytes.size();
                if (req.want_write_file && !req.out.empty()) write_file_bytes(req.out, png_bytes);
                res.b64_png = b64_encode(png_bytes.data(), png_bytes.size());
            } else {
                std::vector<uint8_t> png_bytes;
                FAF_CHECK(faf::QwenImage21VaeDecoder::encode_png(png_bytes, rgba.data(), (int)req.res, (int)req.res,
                                                                 req.png_level),
                          "failed to encode PNG");
                res.png_bytes = png_bytes.size();
                write_file_bytes(req.out, png_bytes);
            }
            res.png_ms = ms_since(t_p0, std::chrono::steady_clock::now());

            res.ok = true;
            ++requests_;
        } catch (const std::exception &e) {
            res.ok = false;
            res.error = e.what();
        }
        res.pool_bytes = pool_bytes();
        res.mem = sample_mem();
        res.total_ms = ms_since(t_req0, std::chrono::steady_clock::now());
        last_activity_ = std::chrono::steady_clock::now();
        return res;
    }

    GenRequest parse_request(const faf::json::Value &obj, bool http_mode) const {
        GenRequest req;
        req.cond_cache_max_mb = cfg_.cond_cache_max_mb;
        req.png_level = cfg_.png_level;
        if (const auto *v = obj.find("id")) {
            if (v->is_string()) req.id = v->as_string("id");
            else if (v->is_int()) req.id = v->int_literal();
        }
        if (const auto *v = obj.find("prompt")) req.prompt = v->as_string("prompt");
        if (const auto *v = obj.find("out")) req.out = v->as_string("out");
        if (const auto *v = obj.find("size")) req.res = parse_size_res(v->as_string("size"));
        if (const auto *v = obj.find("res")) req.res = v->as_int("res");
        if (const auto *v = obj.find("steps")) req.steps = v->as_int("steps");
        if (const auto *v = obj.find("mu")) req.mu = (float)v->as_double("mu");
        if (const auto *v = obj.find("seed")) req.seed = (uint64_t)v->as_int("seed");
        if (const auto *v = obj.find("prefix_cache")) req.prefix_cache = v->as_bool("prefix_cache");
        if (const auto *v = obj.find("png_level")) req.png_level = (int)v->as_int("png_level");
        if (const auto *v = obj.find("cond_cache_dir")) req.cond_cache_dir = v->as_string("cond_cache_dir");
        if (const auto *v = obj.find("cond_cache_max_mb")) req.cond_cache_max_mb = (size_t)v->as_int("cond_cache_max_mb");
        if (const auto *v = obj.find("cond_bin")) req.cond_bin = v->as_string("cond_bin");
        if (const auto *v = obj.find("cond_rows")) req.cond_rows = v->as_int("cond_rows");
        if (const auto *v = obj.find("cond_mask")) req.cond_mask = v->as_string("cond_mask");
        if (const auto *v = obj.find("noise_bin")) req.noise_bin = v->as_string("noise_bin");
        if (const auto *v = obj.find("sigmas_csv")) req.sigmas_csv = v->as_string("sigmas_csv");
        if (const auto *v = obj.find("dump_cond")) req.dump_cond = v->as_string("dump_cond");
        if (const auto *v = obj.find("dump_latent")) req.dump_latent = v->as_string("dump_latent");
        if (const auto *v = obj.find("dump_vae_in")) req.dump_vae_in = v->as_string("dump_vae_in");
        if (const auto *v = obj.find("dump_rgba")) req.dump_rgba = v->as_string("dump_rgba");
        if (http_mode) {
            std::string fmt = "b64_json";
            if (const auto *v = obj.find("response_format")) fmt = v->as_string("response_format");
            FAF_CHECK(fmt == "b64_json" || fmt == "path", "response_format must be b64_json or path");
            req.want_b64 = (fmt == "b64_json");
            req.want_write_file = (fmt == "path") || !req.out.empty();
        } else {
            req.want_b64 = false;
            if (const auto *v = obj.find("response_format")) {
                std::string fmt = v->as_string("response_format");
                FAF_CHECK(fmt == "b64_json" || fmt == "path", "response_format must be b64_json or path");
                req.want_b64 = (fmt == "b64_json");
                req.want_write_file = (fmt == "path") || !req.out.empty();
            }
        }
        return req;
    }

    static faf::json::Value result_meta_json(const GenResult &r) {
        faf::json::Value o = faf::json::Value::object();
        o.set("ok", faf::json::Value::boolean(r.ok));
        o.set("cancelled", faf::json::Value::boolean(r.cancelled));
        if (!r.id.empty()) o.set("id", faf::json::Value::string(r.id));
        if (!r.out.empty()) o.set("out", faf::json::Value::string(r.out));
        o.set("cond_cache_status", faf::json::Value::string(r.cond_cache_status));
        o.set("cond_cache_key", faf::json::Value::string(r.cond_cache_key));
        o.set("cond_cache_ms", faf::json::Value::number(r.cond_cache_ms));
        o.set("enc_load_ms", faf::json::Value::number(r.enc_load_ms));
        o.set("enc_fwd_ms", faf::json::Value::number(r.enc_fwd_ms));
        o.set("dit_load_ms", faf::json::Value::number(r.dit_load_ms));
        o.set("vae_load_ms", faf::json::Value::number(r.vae_load_ms));
        o.set("dit_ms", faf::json::Value::number(r.dit_ms));
        o.set("vae_ms", faf::json::Value::number(r.vae_ms));
        o.set("coop_policy", faf::json::Value::string(r.coop_policy));
        o.set("yield_count", faf::json::Value::integer(r.yield_count));
        o.set("yield_paused_count", faf::json::Value::integer(r.yield_paused_count));
        o.set("yield_reclaimed_count", faf::json::Value::integer(r.yield_reclaimed_count));
        o.set("yield_wait_ms", faf::json::Value::number(r.yield_wait_ms));
        o.set("max_block_ms", faf::json::Value::number(r.max_block_ms));
        o.set("png_ms", faf::json::Value::number(r.png_ms));
        o.set("total_ms", faf::json::Value::number(r.total_ms));
        o.set("png_bytes", faf::json::Value::integer((int64_t)r.png_bytes));
        o.set("reloaded", faf::json::Value::boolean(r.reloaded));
        o.set("pool_released", faf::json::Value::boolean(r.pool_released));
        o.set("pool_bytes", faf::json::Value::integer((int64_t)r.pool_bytes));
        o.set("hip_used_mb", faf::json::Value::number(r.mem.hip_used_mb));
        o.set("rss_mb", faf::json::Value::number(r.mem.rss_mb));
        if (!r.error.empty()) o.set("error", faf::json::Value::string(r.error));
        return o;
    }

private:
    const Args &cfg_;
    hipStream_t stream_ = nullptr;
    std::unique_ptr<faf::Tokenizer> tok_;
    std::unique_ptr<faf::QwenImage21Dit> dit_;
    std::unique_ptr<faf::QwenImage21VaeDecoder> vae_;
    double init_dit_ms_ = 0.0, init_vae_ms_ = 0.0, init_tok_ms_ = 0.0;
    int64_t requests_ = 0, hits_ = 0, misses_ = 0, idle_unloads_ = 0, pool_released_for_miss_ = 0;
    std::chrono::steady_clock::time_point last_activity_;
};

void emit_jsonl_line(const faf::json::Value &v) {
    std::string line = v.dump();
    line.push_back('\n');
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fflush(stdout);
}

int open_loopback_listener(const std::string &addr_port) {
    auto col = addr_port.rfind(':');
    FAF_CHECK(col != std::string::npos && col + 1 < addr_port.size(),
              "--listen must be HOST:PORT (e.g. 127.0.0.1:8091), got ", addr_port);
    std::string host = addr_port.substr(0, col);
    int port = std::stoi(addr_port.substr(col + 1));
    FAF_CHECK(port >= 0 && port <= 65535, "invalid --listen port: ", port);
    FAF_CHECK(host == "127.0.0.1" || host == "localhost",
              "--listen must bind loopback (127.0.0.1 or localhost), got ", host);

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    FAF_CHECK(fd >= 0, "socket() failed: ", std::strerror(errno));
    int one = 1;
    (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons((uint16_t)port);
    sa.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(fd, reinterpret_cast<sockaddr *>(&sa), sizeof(sa)) != 0) {
        int e = errno;
        ::close(fd);
        FAF_CHECK(false, "bind() failed on ", addr_port, ": ", std::strerror(e));
    }
    if (::listen(fd, 8) != 0) {
        int e = errno;
        ::close(fd);
        FAF_CHECK(false, "listen() failed: ", std::strerror(e));
    }
    return fd;
}

bool send_all(int fd, const void *data, size_t len) {
    const char *p = static_cast<const char *>(data);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        p += n;
        len -= (size_t)n;
    }
    return true;
}

void send_http_json(int fd, int status, const char *reason, const std::string &body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    (void)send_all(fd, h.data(), h.size());
    (void)send_all(fd, body.data(), body.size());
}

void handle_http_client(int cfd, PersistentWorker &worker) {
    // Bound client read time and body size (4 MiB max).
    struct timeval tv{};
    tv.tv_sec = 5;
    (void)::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_length = 0;
    constexpr size_t kMaxBody = 4u << 20;

    while (true) {
        ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                std::string hdrs = raw.substr(0, hdr_end);
                std::istringstream ls(hdrs);
                std::string line;
                while (std::getline(ls, line)) {
                    if (line.size() > 15 && ::strncasecmp(line.c_str(), "Content-Length:", 15) == 0) {
                        content_length = (size_t)std::strtoull(line.c_str() + 15, nullptr, 10);
                    }
                }
                if (content_length > kMaxBody) {
                    send_http_json(cfd, 413, "Payload Too Large", "{\"error\":\"request body too large\"}");
                    return;
                }
            } else if (raw.size() > 65536) {
                send_http_json(cfd, 431, "Header Too Large", "{\"error\":\"headers too large\"}");
                return;
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4 + content_length) break;
    }
    if (hdr_end == std::string::npos) {
        send_http_json(cfd, 400, "Bad Request", "{\"error\":\"malformed HTTP request\"}");
        return;
    }
    std::string first_line = raw.substr(0, raw.find("\r\n"));
    std::istringstream fl(first_line);
    std::string method, path;
    fl >> method >> path;
    auto qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);
    std::string body = raw.substr(hdr_end + 4, content_length);

    if (method == "GET" && path == "/healthz") {
        auto s = worker.stats_json("", "");
        s.set("status", faf::json::Value::string("ok"));
        send_http_json(cfd, 200, "OK", s.dump());
        return;
    }
    if (method == "POST" && path == "/v1/images/generations") {
        try {
            auto j = faf::json::Value::parse(body);
            auto req = worker.parse_request(j, /*http_mode=*/true);
            auto r = worker.generate(req);
            if (!r.ok) {
                faf::json::Value err = faf::json::Value::object();
                err.set("error", faf::json::Value::string(r.error));
                err.set("faf", PersistentWorker::result_meta_json(r));
                if (r.cancelled) send_http_json(cfd, 409, "Conflict", err.dump());
                else send_http_json(cfd, 400, "Bad Request", err.dump());
                return;
            }
            faf::json::Value item = faf::json::Value::object();
            if (req.want_b64) item.set("b64_json", faf::json::Value::string(std::move(r.b64_png)));
            if (req.want_write_file && !r.out.empty()) item.set("path", faf::json::Value::string(r.out));
            faf::json::Value data = faf::json::Value::array();
            data.push(std::move(item));
            faf::json::Value resp = faf::json::Value::object();
            resp.set("created", faf::json::Value::integer((int64_t)std::time(nullptr)));
            resp.set("data", std::move(data));
            resp.set("faf", PersistentWorker::result_meta_json(r));
            send_http_json(cfd, 200, "OK", resp.dump());
        } catch (const std::exception &e) {
            faf::json::Value err = faf::json::Value::object();
            err.set("error", faf::json::Value::string(e.what()));
            send_http_json(cfd, 400, "Bad Request", err.dump());
        }
        return;
    }
    send_http_json(cfd, 404, "Not Found", "{\"error\":\"not found\"}");
}

bool handle_jsonl_line(const std::string &line, PersistentWorker &worker) {
    if (line.empty()) return true;
    std::string id;
    try {
        auto j = faf::json::Value::parse(line);
        if (const auto *v = j.find("id")) {
            if (v->is_string()) id = v->as_string("id");
            else if (v->is_int()) id = v->int_literal();
        }
        std::string cmd = "generate";
        if (const auto *v = j.find("cmd")) cmd = v->as_string("cmd");
        if (cmd == "ping") {
            MemSnapshot m = sample_mem();
            faf::json::Value o = faf::json::Value::object();
            o.set("ok", faf::json::Value::boolean(true));
            if (!id.empty()) o.set("id", faf::json::Value::string(id));
            o.set("cmd", faf::json::Value::string("ping"));
            o.set("loaded", faf::json::Value::boolean(worker.is_loaded()));
            o.set("pool_bytes", faf::json::Value::integer((int64_t)worker.pool_bytes()));
            o.set("hip_used_mb", faf::json::Value::number(m.hip_used_mb));
            o.set("rss_mb", faf::json::Value::number(m.rss_mb));
            emit_jsonl_line(o);
            return true;
        }
        if (cmd == "stats") {
            emit_jsonl_line(worker.stats_json(id, "stats"));
            return true;
        }
        if (cmd == "release_pool") {
            worker.release_pool();
            MemSnapshot m = sample_mem();
            faf::json::Value o = faf::json::Value::object();
            o.set("ok", faf::json::Value::boolean(true));
            if (!id.empty()) o.set("id", faf::json::Value::string(id));
            o.set("cmd", faf::json::Value::string("release_pool"));
            o.set("pool_bytes", faf::json::Value::integer((int64_t)worker.pool_bytes()));
            o.set("hip_used_mb", faf::json::Value::number(m.hip_used_mb));
            emit_jsonl_line(o);
            return true;
        }
        if (cmd == "shutdown") {
            faf::json::Value o = faf::json::Value::object();
            o.set("ok", faf::json::Value::boolean(true));
            if (!id.empty()) o.set("id", faf::json::Value::string(id));
            o.set("cmd", faf::json::Value::string("shutdown"));
            emit_jsonl_line(o);
            return false;
        }
        FAF_CHECK(cmd == "generate", "unknown cmd: ", cmd);
        auto req = worker.parse_request(j, /*http_mode=*/false);
        auto r = worker.generate(req);
        auto o = PersistentWorker::result_meta_json(r);
        if (req.want_b64 && r.ok) o.set("b64_json", faf::json::Value::string(std::move(r.b64_png)));
        emit_jsonl_line(o);
    } catch (const std::exception &e) {
        faf::json::Value o = faf::json::Value::object();
        o.set("ok", faf::json::Value::boolean(false));
        if (!id.empty()) o.set("id", faf::json::Value::string(id));
        o.set("error", faf::json::Value::string(e.what()));
        emit_jsonl_line(o);
    }
    return true;
}

int run_persistent_worker(const Args &a, hipStream_t stream) {
    install_signal_handlers();
    int listen_fd = -1;
    std::string bound_listen = a.listen;
    if (!a.listen.empty()) {
        listen_fd = open_loopback_listener(a.listen);
        sockaddr_in sa{};
        socklen_t sl = sizeof(sa);
        if (::getsockname(listen_fd, reinterpret_cast<sockaddr *>(&sa), &sl) == 0) {
            bound_listen = "127.0.0.1:" + std::to_string(ntohs(sa.sin_port));
        }
        std::fprintf(stderr, "HTTP listening on http://%s (GET /healthz, POST /v1/images/generations)\n",
                     bound_listen.c_str());
    }

    PersistentWorker worker(a, stream);
    MemSnapshot m = sample_mem();
    std::fprintf(stderr, "worker ready: dit=%.2fs vae=%.2fs tok=%.2fs keep_vae_pool=%s idle_unload_s=%lld hip_used=%.1f MiB rss=%.1f MiB\n",
                 worker.init_dit_ms() / 1000.0, worker.init_vae_ms() / 1000.0, worker.init_tok_ms() / 1000.0,
                 a.keep_vae_pool ? "true" : "false", (long long)a.idle_unload_s, m.hip_used_mb, m.rss_mb);

    if (a.serve_jsonl) {
        faf::json::Value ready = faf::json::Value::object();
        ready.set("event", faf::json::Value::string("ready"));
        ready.set("dit_load_ms", faf::json::Value::number(worker.init_dit_ms()));
        ready.set("vae_load_ms", faf::json::Value::number(worker.init_vae_ms()));
        ready.set("tok_load_ms", faf::json::Value::number(worker.init_tok_ms()));
        ready.set("keep_vae_pool", faf::json::Value::boolean(a.keep_vae_pool));
        ready.set("idle_unload_s", faf::json::Value::integer(a.idle_unload_s));
        if (!bound_listen.empty()) ready.set("listen", faf::json::Value::string(bound_listen));
        ready.set("hip_used_mb", faf::json::Value::number(m.hip_used_mb));
        ready.set("hip_total_mb", faf::json::Value::number(m.hip_total_mb));
        ready.set("rss_mb", faf::json::Value::number(m.rss_mb));
        emit_jsonl_line(ready);
    }

    bool stdin_open = a.serve_jsonl;
    std::string stdin_buf;
    bool running = true;
    while (running && !g_stop) {
        worker.maybe_idle_unload(a.serve_jsonl);
        if (!stdin_open && listen_fd < 0) break;

        struct pollfd fds[2];
        nfds_t nfds = 0;
        int idx_stdin = -1, idx_http = -1;
        if (stdin_open) {
            idx_stdin = (int)nfds;
            fds[nfds++] = {STDIN_FILENO, POLLIN, 0};
        }
        if (listen_fd >= 0) {
            idx_http = (int)nfds;
            fds[nfds++] = {listen_fd, POLLIN, 0};
        }
        int timeout_ms = (a.idle_unload_s > 0) ? 500 : 1000;
        int pr = ::poll(fds, nfds, timeout_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "poll() error: %s\n", std::strerror(errno));
            break;
        }
        if (pr == 0) continue;

        if (idx_stdin >= 0 && (fds[idx_stdin].revents & (POLLIN | POLLHUP | POLLERR))) {
            char tmp[4096];
            ssize_t n = ::read(STDIN_FILENO, tmp, sizeof(tmp));
            if (n > 0) {
                stdin_buf.append(tmp, (size_t)n);
                size_t nl;
                while (running && (nl = stdin_buf.find('\n')) != std::string::npos) {
                    std::string line = stdin_buf.substr(0, nl);
                    stdin_buf.erase(0, nl + 1);
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    running = handle_jsonl_line(line, worker);
                    if (g_stop) break;
                }
            } else if (n == 0) {
                if (!stdin_buf.empty()) {
                    running = handle_jsonl_line(stdin_buf, worker);
                    stdin_buf.clear();
                }
                stdin_open = false;
            } else if (errno != EINTR) {
                stdin_open = false;
            }
        }
        if (running && !g_stop && idx_http >= 0 && (fds[idx_http].revents & POLLIN)) {
            int cfd = ::accept(listen_fd, nullptr, nullptr);
            if (cfd >= 0) {
                handle_http_client(cfd, worker);
                ::close(cfd);
            }
        }
    }

    FAF_HIP_CHECK(hipStreamSynchronize(stream), "worker shutdown sync");
    if (listen_fd >= 0) ::close(listen_fd);
    return 0;
}

}  // namespace

int main(int argc, char **argv) {
    try {
        const Args a = parse_args(argc, argv);
        hipStream_t stream = nullptr;
        FAF_HIP_CHECK(hipStreamCreate(&stream), "create stream");

        if (a.serve_jsonl || !a.listen.empty()) {
            int rc = run_persistent_worker(a, stream);
            FAF_HIP_CHECK(hipStreamDestroy(stream), "destroy stream");
            return rc;
        }

        const int64_t lh = a.res / 16, lw = a.res / 16;
        const int64_t lat_n = faf::QwenImage21Dit::kLatentCh * lh * lw;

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
                                    !a.dump_vae_in.empty() ? &vae_in_h : nullptr,
                                    a.keep_vae_pool);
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
