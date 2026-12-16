// An ARM host's peak on 1 to N threads, as peak.cpp gives an x86 one's: the instructions each set's products run on
// and the bandwidth of reading memory far larger than the caches. One JSON line per thread count:
//
//   peak-arm [threads]
//
// A multiply-add is 2 operations: fmla has 4 a vector, smull with smlal2 and sadalp 16 in three instructions, sdot 16,
// smmla 32, bfdot 8 and bfmmla 16. SME's outer products run on one unit that a cluster's cores share. An instruction the
// build or the CPU lacks is left out. The line's times are of whole threads, so a run over more threads than the fast
// cores counts the slow ones.

#include <arm_neon.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__ARM_FEATURE_SME2)
#include <arm_sme.h>
#endif

namespace {

constexpr int kChains = 16;
constexpr int64_t kIters = 20'000'000;

double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

bool has(const char * apple, int hwcap2, unsigned long bit) {
#if defined(__APPLE__)
    (void) hwcap2;
    (void) bit;
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname((std::string("hw.optional.arm.") + apple).c_str(), &value, &size, nullptr, 0) == 0 && value;
#elif defined(__linux__)
    (void) apple;
    return getauxval(hwcap2 ? AT_HWCAP2 : AT_HWCAP) & bit;
#else
    return false;
#endif
}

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

// One instruction on 16 accumulators, v0 to v15, from v16 to v18; in asm, so that no compiler flag decides what runs.
#define EACH(OP) OP(0) OP(1) OP(2) OP(3) OP(4) OP(5) OP(6) OP(7) OP(8) OP(9) OP(10) OP(11) OP(12) OP(13) OP(14) OP(15)
#define CHAINS(NAME, ARCH, OP)                                                                                              \
    void NAME() {                                                                                                           \
        int64_t n = kIters;                                                                                                 \
        asm volatile(ARCH "movi v16.16b, #0\nmovi v17.16b, #1\nmovi v18.16b, #1\n1:\n" EACH(OP) "subs %0, %0, #1\nb.ne 1b\n" \
                     : "+r"(n)::"cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11", "v12",       \
                       "v13", "v14", "v15", "v16", "v17", "v18", "v19");                                                    \
    }
#define FMLA(i) "fmla v" #i ".4s, v16.4s, v17.4s\n"
#define WIDEN(i) "smull v19.8h, v17.8b, v18.8b\nsmlal2 v19.8h, v17.16b, v18.16b\nsadalp v" #i ".4s, v19.8h\n"
#define SDOT(i) "sdot v" #i ".4s, v17.16b, v18.16b\n"
#define SMMLA(i) "smmla v" #i ".4s, v17.16b, v18.16b\n"
#define BFDOT(i) "bfdot v" #i ".4s, v16.8h, v17.8h\n"
#define BFMMLA(i) "bfmmla v" #i ".4s, v16.8h, v17.8h\n"
#if defined(__APPLE__)
#define ARCH_OF(x) ""
#else
#define ARCH_OF(x) ".arch " x "\n"
#endif
CHAINS(fmla_chains, "", FMLA)
CHAINS(widen_chains, "", WIDEN)
CHAINS(sdot_chains, ARCH_OF("armv8.2-a+dotprod"), SDOT)
CHAINS(smmla_chains, ARCH_OF("armv8.6-a+i8mm"), SMMLA)
CHAINS(bfdot_chains, ARCH_OF("armv8.6-a+bf16"), BFDOT)
CHAINS(bfmmla_chains, ARCH_OF("armv8.6-a+bf16"), BFMMLA)

#if defined(__ARM_FEATURE_SME2)
// Four tiles in turn, as a tile's next outer product waits for its last.
#define SME_CHAINS(NAME, OP)                                                                                                \
    __arm_locally_streaming __arm_new("za") void NAME() {                                                                   \
        int64_t n = kIters;                                                                                                 \
        asm volatile("ptrue p0.b\nmov z16.b, #0\nmov z17.b, #1\n1:\n" OP(0) OP(1) OP(2) OP(3) OP(0) OP(1) OP(2) OP(3)         \
                     "subs %0, %0, #1\nb.ne 1b\n"                                                                           \
                     : "+r"(n)::"cc", "p0", "z16", "z17", "za");                                                            \
    }
#define FMOPA(t) "fmopa za" #t ".s, p0/m, p0/m, z16.s, z17.s\n"
#define BFMOPA(t) "bfmopa za" #t ".s, p0/m, p0/m, z16.h, z17.h\n"
#define SMOPA(t) "smopa za" #t ".s, p0/m, p0/m, z16.b, z17.b\n"
SME_CHAINS(fmopa_chains, FMOPA)
SME_CHAINS(bfmopa_chains, BFMOPA)
SME_CHAINS(smopa_chains, SMOPA)
#endif

float read_sum(const float * p, int64_t n) {
    float32x4_t s[8];
    for (auto & v : s) v = vdupq_n_f32(0);
    for (int64_t i = 0; i + 32 <= n; i += 32) {
        for (int j = 0; j < 8; j++) s[j] = vaddq_f32(s[j], vld1q_f32(p + i + 4 * j));
    }
    for (int j = 1; j < 8; j++) s[0] = vaddq_f32(s[0], s[j]);
    return vaddvq_f32(s[0]);
}

volatile float g_sink;

}  // namespace

int main(int argc, char ** argv) {
    const int most = argc > 1 ? std::atoi(argv[1]) : (int) std::thread::hardware_concurrency();
    const bool dot = has("FEAT_DotProd", 0, 1ul << 20), i8mm = has("FEAT_I8MM", 1, 1ul << 13), bf16 = has("FEAT_BF16", 1, 1ul << 14);
    // 1 GiB, read 4 times by each thread's share.
    const int64_t n = (int64_t) 1 << 28;
    std::vector<float> memory((size_t) n, 1.0f);
    std::vector<int> counts;
    for (int t = 1; t < most; t *= 2) counts.push_back(t);
    counts.push_back(most);
    for (int threads : counts) {
        std::printf("{\"threads\":%d", threads);
        auto measure = [&](const char * name, void (*f)(), double macs, int per_iteration) {
            const double ops = 2 * macs * (double) threads * (double) kIters * per_iteration;
            std::printf(",\"%s\":%.1f", name, ops / on_threads(threads, [&](int) { f(); }) / 1e9);
        };
        measure("fma_f32_gflops", fmla_chains, 4, kChains);
        measure("smull_gops", widen_chains, 16, kChains);
        if (dot) measure("sdot_gops", sdot_chains, 16, kChains);
        if (i8mm) measure("smmla_gops", smmla_chains, 32, kChains);
        if (bf16) {
            measure("bfdot_gflops", bfdot_chains, 8, kChains);
            measure("bfmmla_gflops", bfmmla_chains, 16, kChains);
        }
#if defined(__ARM_FEATURE_SME2)
        if (has("FEAT_SME2", 1, 1ul << 37)) {
            const double lanes = (double) svcntsw();
            measure("fmopa_gflops", fmopa_chains, lanes * lanes, 8);
            measure("bfmopa_gflops", bfmopa_chains, 2 * lanes * lanes, 8);
            measure("smopa_gops", smopa_chains, 4 * lanes * lanes, 8);
        }
#endif
        const int64_t share = n / threads;
        const double read = on_threads(threads, [&](int i) {
            float s = 0;
            for (int pass = 0; pass < 4; pass++) {
                // Else the compiler reads once for the four passes, which give the same sum.
                asm volatile("" ::: "memory");
                s += read_sum(memory.data() + i * share, share);
            }
            g_sink = s;
        });
        std::printf(",\"read_gbps\":%.1f}\n", 4.0 * (double) n * sizeof(float) / read / 1e9);
        std::fflush(stdout);
    }
}
