// The host's peak on 1 to N threads: float32 FMA, the BF16 dot product (vdpbf16ps) and the VNNI one (vpdpbusd) on
// 512-bit registers, and the bandwidth of reading memory far larger than the caches. On a CPU without AVX-512F, the
// same on 256-bit registers with AVX2: FMA, vpdpbusd where it has AVX-VNNI, and the AVX2 set's int8 product, vpsignb,
// vpmaddubsw, vpmaddwd and vpaddd for 32 byte products, as maddubs_gops. One JSON line per thread count:
//
//   peak [threads]
//
// An FMA is 2 operations per lane (16 lanes, or 8); vdpbf16ps 4 (32 products summed in pairs into 16 lanes), vpdpbusd
// 8 (64 byte products summed in fours, or 32). Each thread runs 12 independent chains, more than the latency times the
// ports; the AVX2 int8 product 8, a tile of 4 rows by 2 vectors as the AVX2 set's.

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

namespace {

constexpr int kChains = 12;
constexpr int64_t kIters = 20'000'000;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <typename F> double on_threads(int n, F && f) {
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> pool;
    for (int i = 0; i < n; i++) {
        pool.emplace_back([&, i] {
            ready++;
            while (!go) {
            }
            f(i);
        });
    }
    while (ready < n) {
    }
    const double t0 = now();
    go = true;
    for (std::thread & t : pool) t.join();
    return now() - t0;
}

volatile float g_sink;

__attribute__((target("avx512f"))) void fma_chains() {
    __m512 a[kChains], b = _mm512_set1_ps(0.999f), c = _mm512_set1_ps(1e-7f);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_fmadd_ps(a[j], b, c);
    }
    __m512 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_ps(s, a[j]);
    g_sink = _mm512_reduce_add_ps(s);
}

__attribute__((target("avx512f,avx512bf16"))) void bf16_chains() {
    __m512 a[kChains];
    const __m512bh b = (__m512bh) _mm512_set1_epi16(0x3f80), c = (__m512bh) _mm512_set1_epi16(0x3380);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_dpbf16_ps(a[j], b, c);
    }
    __m512 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_ps(s, a[j]);
    g_sink = _mm512_reduce_add_ps(s);
}

__attribute__((target("avx512f,avx512vnni"))) void vnni_chains() {
    __m512i a[kChains];
    const __m512i b = _mm512_set1_epi8(1), c = _mm512_set1_epi8(-1);
    for (int j = 0; j < kChains; j++) a[j] = _mm512_set1_epi32(j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm512_dpbusd_epi32(a[j], b, c);
    }
    __m512i s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm512_add_epi32(s, a[j]);
    g_sink = (float) _mm512_reduce_add_epi32(s);
}

__attribute__((target("avx512f"))) float read_sum(const float * p, int64_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t i = 0; i + 64 <= n; i += 64) {
        s0 = _mm512_add_ps(s0, _mm512_loadu_ps(p + i));
        s1 = _mm512_add_ps(s1, _mm512_loadu_ps(p + i + 16));
        s2 = _mm512_add_ps(s2, _mm512_loadu_ps(p + i + 32));
        s3 = _mm512_add_ps(s3, _mm512_loadu_ps(p + i + 48));
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

__attribute__((target("avx2,fma"))) void fma_chains_avx2() {
    __m256 a[kChains], b = _mm256_set1_ps(0.999f), c = _mm256_set1_ps(1e-7f);
    for (int j = 0; j < kChains; j++) a[j] = _mm256_set1_ps((float) j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm256_fmadd_ps(a[j], b, c);
    }
    __m256 s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm256_add_ps(s, a[j]);
    float v[8];
    _mm256_storeu_ps(v, s);
    g_sink = v[0];
}

__attribute__((target("avx2,avxvnni"))) void vnni_chains_avx2() {
    __m256i a[kChains];
    const __m256i b = _mm256_set1_epi8(1), c = _mm256_set1_epi8(-1);
    for (int j = 0; j < kChains; j++) a[j] = _mm256_set1_epi32(j);
    for (int64_t i = 0; i < kIters; i++) {
        for (int j = 0; j < kChains; j++) a[j] = _mm256_dpbusd_avx_epi32(a[j], b, c);
    }
    __m256i s = a[0];
    for (int j = 1; j < kChains; j++) s = _mm256_add_epi32(s, a[j]);
    g_sink = (float) _mm256_extract_epi32(s, 0);
}

// The input is made opaque for each row, so that its magnitude and the weights with its sign are taken in the loop, as
// the tile takes them.
__attribute__((target("avx2"))) void maddubs_chains() {
    constexpr int kRows = 4, kVectors = 2;
    __m256i a[kRows][kVectors];
    const __m256i w[kVectors] = {_mm256_set1_epi8(3), _mm256_set1_epi8(-5)}, ones = _mm256_set1_epi16(1);
    __m256i x = _mm256_set1_epi8(-7);
    for (int r = 0; r < kRows; r++) {
        for (int c = 0; c < kVectors; c++) a[r][c] = _mm256_set1_epi32(r + c);
    }
    for (int64_t i = 0; i < kIters; i++) {
        for (int r = 0; r < kRows; r++) {
            asm volatile("" : "+x"(x));
            const __m256i ax = _mm256_abs_epi8(x);
            for (int c = 0; c < kVectors; c++) {
                a[r][c] = _mm256_add_epi32(a[r][c], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(w[c], x)), ones));
            }
        }
    }
    __m256i s = _mm256_setzero_si256();
    for (int r = 0; r < kRows; r++) {
        for (int c = 0; c < kVectors; c++) s = _mm256_add_epi32(s, a[r][c]);
    }
    g_sink = (float) _mm256_extract_epi32(s, 0);
}

__attribute__((target("avx2"))) float read_sum_avx2(const float * p, int64_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (int64_t i = 0; i + 32 <= n; i += 32) {
        s0 = _mm256_add_ps(s0, _mm256_loadu_ps(p + i));
        s1 = _mm256_add_ps(s1, _mm256_loadu_ps(p + i + 8));
        s2 = _mm256_add_ps(s2, _mm256_loadu_ps(p + i + 16));
        s3 = _mm256_add_ps(s3, _mm256_loadu_ps(p + i + 24));
    }
    float v[8];
    _mm256_storeu_ps(v, _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    return v[0] + v[1] + v[2] + v[3] + v[4] + v[5] + v[6] + v[7];
}

}  // namespace

int main(int argc, char ** argv) {
    const int most = argc > 1 ? std::atoi(argv[1]) : (int) std::thread::hardware_concurrency();
    __builtin_cpu_init();
    const bool wide = __builtin_cpu_supports("avx512f");
    if (!wide && !(__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))) {
        std::fprintf(stderr, "the CPU lacks AVX-512F and AVX2\n");
        return 1;
    }
    const bool bf16 = wide && __builtin_cpu_supports("avx512bf16");
    const bool vnni = wide ? __builtin_cpu_supports("avx512vnni") : __builtin_cpu_supports("avxvnni");
    // 1 GiB, read 4 times by each thread's share.
    const int64_t n = (int64_t) 1 << 28;
    std::vector<float> memory((size_t) n, 1.0f);
    std::vector<int> counts;
    for (int t = 1; t < most; t *= 2) counts.push_back(t);
    counts.push_back(most);
    for (int threads : counts) {
        const double ops = (double) threads * kIters * kChains * (wide ? 16 : 8);
        const double fma = 2 * ops / on_threads(threads, [&](int) { wide ? fma_chains() : fma_chains_avx2(); }) / 1e9;
        const double dp = bf16 ? 4 * ops / on_threads(threads, [](int) { bf16_chains(); }) / 1e9 : 0;
        const double vn = vnni ? 8 * ops / on_threads(threads, [&](int) { wide ? vnni_chains() : vnni_chains_avx2(); }) / 1e9 : 0;
        // 4 rows by 2 vectors of 32 byte products, 2 operations each.
        const double mb = wide ? 0 : (double) threads * kIters * 4 * 2 * 64 / on_threads(threads, [](int) { maddubs_chains(); }) / 1e9;
        const int64_t share = n / threads;
        const double read = on_threads(threads, [&](int i) {
            float s = 0;
            for (int pass = 0; pass < 4; pass++) {
                // Else the compiler reads once for the four passes, which give the same sum.
                asm volatile("" ::: "memory");
                s += wide ? read_sum(memory.data() + i * share, share) : read_sum_avx2(memory.data() + i * share, share);
            }
            g_sink = s;
        });
        std::printf("{\"threads\":%d,\"isa\":\"%s\",\"fma_f32_gflops\":%.1f,\"dpbf16_gflops\":%.1f,\"vnni_gops\":%.1f,"
                    "\"maddubs_gops\":%.1f,\"read_gbps\":%.1f}\n",
                    threads, wide ? "avx512" : "avx2", fma, dp, vn, mb, 4.0 * n * sizeof(float) / read / 1e9);
    }
}
