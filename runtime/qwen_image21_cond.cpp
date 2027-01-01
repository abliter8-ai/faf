#include "runtime/qwen_image21_cond.hpp"

#include "common/check.hpp"
#include "common/hip_check.hpp"
#include "formats/faf.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define FAF_X86_SHANI_DISPATCH 1
#endif

namespace faf {

namespace {

// Minimal self-contained FIPS 180-4 SHA-256 (zero external library dependency).
struct Sha256 {
    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf[64] = {};
    size_t buf_len = 0;
    uint64_t total_bits = 0;

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

    void compress(const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[4 * i] << 24) | ((uint32_t)block[4 * i + 1] << 16)
                 | ((uint32_t)block[4 * i + 2] << 8) | (uint32_t)block[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + kRound[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }

#if defined(FAF_X86_SHANI_DISPATCH)
    // Hardware x86 SHA-NI FIPS 180-4 SHA-256 (exact digest; hashes 11 MiB tokenizer.json in ~2 ms vs ~25 ms scalar).
    __attribute__((target("sha,sse4.1,ssse3")))
    static void compress_blocks_shani(uint32_t state[8], const uint8_t *data, size_t nblocks) {
        const __m128i SHUF = _mm_set_epi64x(0x0c0d0e0f08090a0bull, 0x0405060700010203ull);
        __m128i s0 = _mm_set_epi32((int)state[0], (int)state[1], (int)state[4], (int)state[5]);
        __m128i s1 = _mm_set_epi32((int)state[2], (int)state[3], (int)state[6], (int)state[7]);
        auto k4 = [](int i) {
            return _mm_set_epi32((int)kRound[i + 3], (int)kRound[i + 2], (int)kRound[i + 1], (int)kRound[i]);
        };
        for (size_t blk = 0; blk < nblocks; ++blk, data += 64) {
            const __m128i abef = s0, cdgh = s1;
            __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data +  0)), SHUF);
            __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 16)), SHUF);
            __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 32)), SHUF);
            __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(data + 48)), SHUF);
            __m128i t;

            // Rounds 0..15 (schedule m0..m3)
            t = _mm_add_epi32(m0, k4(0));  s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            t = _mm_add_epi32(m1, k4(4));  s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m0 = _mm_sha256msg1_epu32(m0, m1);
            t = _mm_add_epi32(m2, k4(8));  s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m1 = _mm_sha256msg1_epu32(m1, m2);
            m0 = _mm_sha256msg2_epu32(_mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4)), m3);
            t = _mm_add_epi32(m3, k4(12)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m2 = _mm_sha256msg1_epu32(m2, m3);
            m1 = _mm_sha256msg2_epu32(_mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4)), m0);

            // Rounds 16..31
            t = _mm_add_epi32(m0, k4(16)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m3 = _mm_sha256msg1_epu32(m3, m0);
            m2 = _mm_sha256msg2_epu32(_mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4)), m1);
            t = _mm_add_epi32(m1, k4(20)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m0 = _mm_sha256msg1_epu32(m0, m1);
            m3 = _mm_sha256msg2_epu32(_mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4)), m2);
            t = _mm_add_epi32(m2, k4(24)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m1 = _mm_sha256msg1_epu32(m1, m2);
            m0 = _mm_sha256msg2_epu32(_mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4)), m3);
            t = _mm_add_epi32(m3, k4(28)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m2 = _mm_sha256msg1_epu32(m2, m3);
            m1 = _mm_sha256msg2_epu32(_mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4)), m0);

            // Rounds 32..47
            t = _mm_add_epi32(m0, k4(32)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m3 = _mm_sha256msg1_epu32(m3, m0);
            m2 = _mm_sha256msg2_epu32(_mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4)), m1);
            t = _mm_add_epi32(m1, k4(36)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m0 = _mm_sha256msg1_epu32(m0, m1);
            m3 = _mm_sha256msg2_epu32(_mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4)), m2);
            t = _mm_add_epi32(m2, k4(40)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m1 = _mm_sha256msg1_epu32(m1, m2);
            m0 = _mm_sha256msg2_epu32(_mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4)), m3);
            t = _mm_add_epi32(m3, k4(44)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m2 = _mm_sha256msg1_epu32(m2, m3);
            m1 = _mm_sha256msg2_epu32(_mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4)), m0);

            // Rounds 48..63
            t = _mm_add_epi32(m0, k4(48)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m3 = _mm_sha256msg1_epu32(m3, m0);
            m2 = _mm_sha256msg2_epu32(_mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4)), m1);
            t = _mm_add_epi32(m1, k4(52)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            m3 = _mm_sha256msg2_epu32(_mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4)), m2);
            t = _mm_add_epi32(m2, k4(56)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);
            t = _mm_add_epi32(m3, k4(60)); s1 = _mm_sha256rnds2_epu32(s1, s0, t); t = _mm_shuffle_epi32(t, 0x0E); s0 = _mm_sha256rnds2_epu32(s0, s1, t);

            s0 = _mm_add_epi32(s0, abef);
            s1 = _mm_add_epi32(s1, cdgh);
        }
        state[0] = (uint32_t)_mm_extract_epi32(s0, 3);
        state[1] = (uint32_t)_mm_extract_epi32(s0, 2);
        state[4] = (uint32_t)_mm_extract_epi32(s0, 1);
        state[5] = (uint32_t)_mm_extract_epi32(s0, 0);
        state[2] = (uint32_t)_mm_extract_epi32(s1, 3);
        state[3] = (uint32_t)_mm_extract_epi32(s1, 2);
        state[6] = (uint32_t)_mm_extract_epi32(s1, 1);
        state[7] = (uint32_t)_mm_extract_epi32(s1, 0);
    }

    static bool has_shani() {
        static const bool ok = __builtin_cpu_supports("sha") &&
                               __builtin_cpu_supports("sse4.1") &&
                               __builtin_cpu_supports("ssse3");
        return ok;
    }
#endif

    void compress_blocks(const uint8_t *data, size_t nblocks) {
#if defined(FAF_X86_SHANI_DISPATCH)
        if (has_shani()) { compress_blocks_shani(h, data, nblocks); return; }
#endif
        for (size_t i = 0; i < nblocks; ++i) compress(data + i * 64);
    }

    void update(const void *data, size_t n) {
        const auto *p = static_cast<const uint8_t *>(data);
        total_bits += (uint64_t)n * 8u;
        if (buf_len > 0) {
            size_t take = std::min(n, 64 - buf_len);
            std::memcpy(buf + buf_len, p, take);
            buf_len += take;
            p += take;
            n -= take;
            if (buf_len == 64) {
                compress_blocks(buf, 1);
                buf_len = 0;
            }
        }
        if (n >= 64) {
            size_t nblk = n >> 6;
            compress_blocks(p, nblk);
            p += nblk << 6;
            n &= 63;
        }
        if (n > 0) {
            std::memcpy(buf, p, n);
            buf_len = n;
        }
    }

    void update_str(const std::string &s) {
        uint64_t len = (uint64_t)s.size();
        update(&len, sizeof(len));
        if (len) update(s.data(), (size_t)len);
    }

    void final(uint8_t out[32]) {
        uint8_t pad = 0x80;
        buf[buf_len++] = pad;
        if (buf_len > 56) {
            std::memset(buf + buf_len, 0, 64 - buf_len);
            compress(buf);
            buf_len = 0;
        }
        std::memset(buf + buf_len, 0, 56 - buf_len);
        for (int i = 0; i < 8; ++i) buf[56 + i] = (uint8_t)(total_bits >> (56 - 8 * i));
        compress(buf);
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = (uint8_t)(h[i] >> 24);
            out[4 * i + 1] = (uint8_t)(h[i] >> 16);
            out[4 * i + 2] = (uint8_t)(h[i] >> 8);
            out[4 * i + 3] = (uint8_t)(h[i]);
        }
    }
};

std::string to_hex(const uint8_t d[32]) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (int i = 0; i < 32; ++i) {
        s[2 * i] = kHex[d[i] >> 4];
        s[2 * i + 1] = kHex[d[i] & 0xf];
    }
    return s;
}

void sha256_file_into(const std::string &path, Sha256 &dst) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    FAF_CHECK(fd >= 0, "cond_cache: cannot open ", path, ": ", std::strerror(errno));
    Sha256 fh;
    std::vector<uint8_t> buf(1 << 20);
    for (;;) {
        ssize_t r = ::read(fd, buf.data(), buf.size());
        if (r < 0) {
            if (errno == EINTR) continue;
            int e = errno;
            ::close(fd);
            FAF_CHECK(false, "cond_cache: read error on ", path, ": ", std::strerror(e));
        }
        if (r == 0) break;
        fh.update(buf.data(), (size_t)r);
    }
    ::close(fd);
    uint8_t d[32];
    fh.final(d);
    dst.update(d, 32);
}

// Hashes the .faf 128-byte header + full index (which embeds every component hash, shape, encoding, and metadata)
// WITHOUT mmap'ing the multi-GB weight payload or touching GPU memory.
void hash_faf_header_and_index(const std::string &path, Sha256 &dst) {
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    FAF_CHECK(fd >= 0, "cond_cache: cannot open encoder ", path, ": ", std::strerror(errno));
    struct stat st{};
    int sr = ::fstat(fd, &st);
    int serr = errno;
    if (sr != 0) ::close(fd);
    FAF_CHECK(sr == 0, "cond_cache: fstat failed on ", path, ": ", std::strerror(serr));
    uint64_t fsize = (uint64_t)st.st_size;
    if (fsize < kFafHeaderBytes) ::close(fd);
    FAF_CHECK(fsize >= kFafHeaderBytes, "cond_cache: encoder file too small: ", path);

    uint8_t hdr[kFafHeaderBytes];
    ssize_t hr = ::pread(fd, hdr, kFafHeaderBytes, 0);
    if (hr != (ssize_t)kFafHeaderBytes) {
        ::close(fd);
        FAF_CHECK(false, "cond_cache: short header read on ", path);
    }
    auto rd64 = [&](size_t off) {
        uint64_t v = 0;
        std::memcpy(&v, hdr + off, 8);
        return v;
    };
    const uint64_t index_off = rd64(16);
    const uint64_t index_bytes = rd64(24);
    const uint64_t hdr_file_bytes = rd64(40);
    const uint64_t idx_hash = rd64(48);
    const uint64_t hdr_hash = rd64(120);
    if (hdr_hash != faf_hash64(hdr, 120) || hdr_file_bytes != fsize
        || index_off != kFafHeaderBytes || index_bytes > fsize - index_off) {
        ::close(fd);
        FAF_CHECK(false, "cond_cache: invalid or corrupt .faf header on ", path);
    }

    std::vector<uint8_t> idx((size_t)index_bytes);
    size_t got = 0;
    while (got < idx.size()) {
        ssize_t r = ::pread(fd, idx.data() + got, idx.size() - got, (off_t)(index_off + got));
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            ::close(fd);
            FAF_CHECK(false, "cond_cache: short index read on ", path);
        }
        got += (size_t)r;
    }
    ::close(fd);
    FAF_CHECK(idx_hash == faf_hash64(idx.data(), idx.size()), "cond_cache: corrupt .faf index on ", path);

    dst.update(&fsize, sizeof(fsize));
    dst.update(hdr, kFafHeaderBytes);
    dst.update(idx.data(), idx.size());
}

struct __attribute__((packed)) QicHeader {
    char magic[8];            // "FAFQIC01"
    uint32_t version;         // 1
    uint32_t reserved;        // 0
    int64_t rows;
    int64_t cols;
    int64_t keep_start;
    int64_t token_count;
    uint8_t key_sha256[32];
    uint8_t payload_sha256[32];
};
static_assert(sizeof(QicHeader) == 112, "QicHeader layout");

constexpr char kQicMagic[8] = {'F', 'A', 'F', 'Q', 'I', 'C', '0', '1'};
constexpr uint32_t kQicVersion = 1;

bool ends_with(const std::string &s, const char *suf) {
    size_t sl = std::strlen(suf);
    return s.size() >= sl && std::memcmp(s.data() + s.size() - sl, suf, sl) == 0;
}

void ensure_dir(const std::string &dir) {
    struct stat st{};
    if (::stat(dir.c_str(), &st) == 0) {
        FAF_CHECK(S_ISDIR(st.st_mode), "cond_cache: path exists and is not a directory: ", dir);
        return;
    }
    std::string cur;
    for (size_t i = 0; i < dir.size(); ++i) {
        cur.push_back(dir[i]);
        if (dir[i] == '/' || i + 1 == dir.size()) {
            if (cur == "/") continue;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) {
                FAF_CHECK(false, "cond_cache: mkdir failed on ", cur, ": ", std::strerror(errno));
            }
        }
    }
}

void evict_lru(const std::string &dir, const std::string &keep_name, size_t max_bytes) {
    if (max_bytes == 0) return;
    DIR *dp = ::opendir(dir.c_str());
    if (!dp) return;
    struct Entry {
        std::string path;
        std::string name;
        uint64_t bytes;
        int64_t mtime_ns;
    };
    std::vector<Entry> entries;
    uint64_t total = 0;
    while (auto *de = ::readdir(dp)) {
        std::string name = de->d_name;
        if (!ends_with(name, ".qic")) continue;
        std::string full = dir + "/" + name;
        struct stat st{};
        if (::stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
        int64_t mt = (int64_t)st.st_mtime * 1000000000LL;
#if defined(__linux__)
        mt = (int64_t)st.st_mtim.tv_sec * 1000000000LL + st.st_mtim.tv_nsec;
#endif
        entries.push_back({full, name, (uint64_t)st.st_size, mt});
        total += (uint64_t)st.st_size;
    }
    ::closedir(dp);
    if (total <= max_bytes) return;
    std::sort(entries.begin(), entries.end(), [](const Entry &a, const Entry &b) {
        return a.mtime_ns < b.mtime_ns;
    });
    for (const auto &e : entries) {
        if (total <= max_bytes) break;
        if (e.name == keep_name) continue;
        if (::unlink(e.path.c_str()) == 0) {
            total = (total > e.bytes) ? (total - e.bytes) : 0;
        }
    }
}

bool read_all_fd(int fd, void *dst, size_t n) {
    auto *p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        got += (size_t)r;
    }
    return true;
}

bool write_all_fd(int fd, const void *src, size_t n) {
    const auto *p = static_cast<const uint8_t *>(src);
    size_t put = 0;
    while (put < n) {
        ssize_t w = ::write(fd, p + put, n - put);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        put += (size_t)w;
    }
    return true;
}

}  // namespace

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

CondCacheKey compute_cond_cache_key(const std::string &encoder_faf_path,
                                    const std::string &tokenizer_path,
                                    const std::string &template_str,
                                    const std::string &contract_str,
                                    const std::string &prompt_utf8) {
    Sha256 s;
    s.update_str("FAFQIC_KEY_V1");
    s.update_str(contract_str);
    s.update_str(template_str);
    s.update_str(prompt_utf8);
    hash_faf_header_and_index(encoder_faf_path, s);
    sha256_file_into(tokenizer_path, s);
    CondCacheKey key;
    s.final(key.digest);
    key.hex = to_hex(key.digest);
    return key;
}

bool cond_cache_load(const std::string &cache_dir,
                     const CondCacheKey &key,
                     int64_t expected_cols,
                     ConditioningInput &out,
                     std::string &miss_reason,
                     hipStream_t stream) {
    std::string path = cache_dir + "/" + key.hex + ".qic";
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        miss_reason = "not_found";
        return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t)st.st_size < sizeof(QicHeader)) {
        ::close(fd);
        miss_reason = "truncated_header";
        return false;
    }
    QicHeader hdr{};
    if (!read_all_fd(fd, &hdr, sizeof(hdr))) {
        ::close(fd);
        miss_reason = "short_header_read";
        return false;
    }
    if (std::memcmp(hdr.magic, kQicMagic, 8) != 0 || hdr.version != kQicVersion || hdr.reserved != 0) {
        ::close(fd);
        miss_reason = "bad_magic_or_version";
        return false;
    }
    if (std::memcmp(hdr.key_sha256, key.digest, 32) != 0) {
        ::close(fd);
        miss_reason = "key_mismatch";
        return false;
    }
    if (hdr.rows < 1 || hdr.cols != expected_cols) {
        ::close(fd);
        miss_reason = "bad_shape";
        return false;
    }
    const uint64_t payload_bytes = (uint64_t)hdr.rows * (uint64_t)hdr.cols * sizeof(uint16_t);
    if ((uint64_t)st.st_size != sizeof(QicHeader) + payload_bytes) {
        ::close(fd);
        miss_reason = "size_mismatch";
        return false;
    }
    std::vector<uint16_t> raw((size_t)(hdr.rows * hdr.cols));
    if (!read_all_fd(fd, raw.data(), (size_t)payload_bytes)) {
        ::close(fd);
        miss_reason = "short_payload_read";
        return false;
    }
    ::close(fd);

    Sha256 ps;
    ps.update(raw.data(), (size_t)payload_bytes);
    uint8_t pd[32];
    ps.final(pd);
    if (std::memcmp(pd, hdr.payload_sha256, 32) != 0) {
        miss_reason = "payload_sha256_mismatch";
        return false;
    }

    // Best-effort LRU touch.
    (void)::utimensat(AT_FDCWD, path.c_str(), nullptr, 0);

    out.rows = hdr.rows;
    out.cols = hdr.cols;
    out.source_kind = "qwen3vl_8b_cached";
    out.source_id = path;
    out.bf16 = DeviceBuffer<uint16_t>(raw.size(), "cond cached");
    FAF_HIP_CHECK(hipMemcpyAsync(out.bf16.get(), raw.data(), (size_t)payload_bytes,
                                 hipMemcpyHostToDevice, stream), "cond cached H2D");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "cond cached sync");
    miss_reason.clear();
    return true;
}

size_t cond_cache_store(const std::string &cache_dir,
                        const CondCacheKey &key,
                        const ConditioningInput &cond,
                        int64_t keep_start,
                        int64_t token_count,
                        size_t max_mb,
                        hipStream_t stream) {
    ensure_dir(cache_dir);
    const size_t n_elems = (size_t)(cond.rows * cond.cols);
    const size_t payload_bytes = n_elems * sizeof(uint16_t);
    std::vector<uint16_t> raw(n_elems);
    FAF_HIP_CHECK(hipMemcpyAsync(raw.data(), cond.bf16.get(), payload_bytes, hipMemcpyDeviceToHost, stream),
                  "cond cache D2H");
    FAF_HIP_CHECK(hipStreamSynchronize(stream), "cond cache D2H sync");

    QicHeader hdr{};
    std::memcpy(hdr.magic, kQicMagic, 8);
    hdr.version = kQicVersion;
    hdr.reserved = 0;
    hdr.rows = cond.rows;
    hdr.cols = cond.cols;
    hdr.keep_start = keep_start;
    hdr.token_count = token_count;
    std::memcpy(hdr.key_sha256, key.digest, 32);
    Sha256 ps;
    ps.update(raw.data(), payload_bytes);
    ps.final(hdr.payload_sha256);

    std::string final_name = key.hex + ".qic";
    std::string final_path = cache_dir + "/" + final_name;
    std::string tmp_path = final_path + ".tmp." + std::to_string((long long)::getpid());

    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    FAF_CHECK(fd >= 0, "cond_cache_store: open failed on ", tmp_path, ": ", std::strerror(errno));
    bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) && write_all_fd(fd, raw.data(), payload_bytes);
    if (ok) ok = (::fdatasync(fd) == 0);
    int cerr = errno;
    ::close(fd);
    if (!ok) {
        (void)::unlink(tmp_path.c_str());
        FAF_CHECK(false, "cond_cache_store: write/sync failed on ", tmp_path, ": ", std::strerror(cerr));
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        int rerr = errno;
        (void)::unlink(tmp_path.c_str());
        FAF_CHECK(false, "cond_cache_store: rename failed ", tmp_path, " -> ", final_path, ": ", std::strerror(rerr));
    }
    evict_lru(cache_dir, final_name, max_mb * 1024ULL * 1024ULL);
    return payload_bytes;
}

}  // namespace faf
