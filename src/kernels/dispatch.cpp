#include <cstdlib>
#include <stdexcept>
#include <utility>

#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#include <sys/prctl.h>
#endif

#include "cores.h"
#include "kernels.h"
#include "parallel.h"

#if defined(__x86_64__) && defined(__linux__)
#include <atomic>
#include <cerrno>
#include <cstring>
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace irodori {

#if defined(__x86_64__)
#if defined(__linux__)
const Kernels & amx_kernels();

int request_amx_tiles() {
    constexpr int request = 0x1023, data = 18;  // ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA
    thread_local bool granted = false;
    if (!granted && syscall(SYS_arch_prctl, request, data) != 0) return errno;
    granted = true;
    return 0;
}
#endif
const Kernels & avx512_kernels();
const Kernels & avx512_skx_kernels();
const Kernels & avx512_vnni_kernels();
const Kernels & avx_vnni_kernels();
const Kernels & avx2_kernels();
#endif
#if defined(__aarch64__)
const Kernels & neon_kernels();
const Kernels & dotprod_kernels();
const Kernels & i8mm_kernels();
#if defined(IRODORI_SME)
const Kernels & sme_kernels();
#endif
#endif

const char * precision_name(Precision p) {
    switch (p) {
        case Precision::F32: return "f32";
        case Precision::BF16: return "bf16";
        case Precision::Int8: return "int8";
    }
    return "?";
}

Precision parse_precision(const std::string & name) {
    if (name == "f32") return Precision::F32;
    if (name == "bf16") return Precision::BF16;
    if (name == "int8") return Precision::Int8;
    throw std::runtime_error("the precisions are f32, bf16 and int8, not " + name);
}

Format format_for(Precision p, DType type, const std::string & name) {
    if (type != DType::F32 && type != DType::F16 && type != DType::Q8_0) throw std::runtime_error(name + " is neither F32, F16 nor Q8_0");
    switch (p) {
        // A Q8_0 weight's values d q, rounded to half precision: 11 bits of the 18 their product may take.
        case Precision::F32: return type == DType::F32 ? Format::F32 : Format::F16;
        case Precision::BF16: return Format::BF16;
        case Precision::Int8: return Format::Int8;
    }
    return Format::F32;
}

Precisions parse_precisions(const std::string & text) {
    Precisions p;
    const size_t comma = text.find(',');
    p.dit = p.codec = parse_precision(text.substr(0, comma));
    bool named[3] = {false, false, false};
    for (size_t at = comma; at != std::string::npos;) {
        const size_t next = text.find(',', at + 1);
        const std::string item = text.substr(at + 1, next == std::string::npos ? std::string::npos : next - at - 1);
        at = next;
        const size_t eq = item.find('=');
        if (eq == std::string::npos) throw std::runtime_error("--precision takes P[,PART=P]..., not " + text);
        const std::string part = item.substr(0, eq);
        const Precision value = parse_precision(item.substr(eq + 1));
        const int i = part == "dit" ? 0 : part == "codec" ? 1 : part == "attention" ? 2 : -1;
        if (i < 0) throw std::runtime_error("the parts of --precision are dit, codec and attention, not " + part);
        if (named[i]) throw std::runtime_error("--precision names " + part + " twice");
        named[i] = true;
        if (i == 2 && value == Precision::Int8) throw std::runtime_error("the attention runs f32 or bf16, not int8");
        (i == 0 ? p.dit : i == 1 ? p.codec : p.attention) = value;
    }
    return p;
}

std::string precisions_name(const Precisions & p) {
    std::string s = precision_name(p.dit);
    if (p.codec != p.dit) s += std::string(",codec=") + precision_name(p.codec);
    if (p.attention != Precision::F32) s += std::string(",attention=") + precision_name(p.attention);
    return s;
}

namespace {

[[maybe_unused]] bool uses(const Precisions & p, Precision q) { return p.dit == q || p.codec == q || p.attention == q; }

Fit plain_fit(const Precisions &, std::string & note) {
    note = "it runs anywhere";
    return Fit::Runs;
}

#if defined(__x86_64__)
Fit avx512_skx_fit(const Precisions & p, std::string & note) {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512vl")) {
        note = "the CPU lacks AVX-512F, BW or VL";
        return Fit::LacksSet;
    }
    note = "AVX-512F/BW/VL";
    if (uses(p, Precision::BF16)) note += ", bf16 widened for FMA";
    if (uses(p, Precision::Int8)) note += ", int8 with vpmaddubsw and vpmaddwd";
    return Fit::Runs;
}

Fit avx512_vnni_fit(const Precisions & p, std::string & note) {
    if (avx512_skx_fit({}, note) != Fit::Runs) return Fit::LacksSet;
    if (!__builtin_cpu_supports("avx512vnni")) {
        note = "the CPU lacks AVX512_VNNI";
        return Fit::LacksSet;
    }
    note += ", VNNI";
    if (uses(p, Precision::BF16)) note += ", bf16 widened for FMA";
    return Fit::Runs;
}

Fit avx512_fit(const Precisions & p, std::string & note) {
    if (avx512_skx_fit({}, note) != Fit::Runs) return Fit::LacksSet;
    if (uses(p, Precision::BF16)) {
        if (!__builtin_cpu_supports("avx512bf16")) {
            note = "the CPU lacks AVX512_BF16";
            return Fit::LacksPart;
        }
        note += ", BF16";
    }
    if (uses(p, Precision::Int8)) {
        if (!__builtin_cpu_supports("avx512vnni")) {
            note = "the CPU lacks AVX512_VNNI";
            return Fit::LacksPart;
        }
        note += ", VNNI";
    }
    return Fit::Runs;
}

#if defined(__linux__)
Fit amx_fit(const Precisions & p, std::string & note) {
    if (avx512_fit({Precision::Int8, Precision::BF16}, note) != Fit::Runs) return Fit::LacksSet;
    unsigned a, b, c, d;
    constexpr unsigned features = (1u << 24) | (1u << 25) | (1u << 22);
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || (d & features) != features) {
        note = "the CPU lacks AMX-TILE, AMX-INT8 or AMX-BF16";
        return Fit::LacksSet;
    }
    std::atomic<int> error{request_amx_tiles()};
    if (!error && threads() > 1 && !in_parallel()) {
        // Start the pool before checking it. parallel_for alone need not give every thread an iteration.
        parallel_for(threads(), [](int64_t) {});
        parallel_each([&](int64_t) {
            if (int e = request_amx_tiles()) error = e;
        });
    }
    if (error) {
        note = std::string("Linux refused ARCH_REQ_XCOMP_PERM for AMX tile data: ") + std::strerror(error);
        return Fit::LacksPart;
    }
    note = "AVX-512 for f32, attention and conv_out";
    if (p.attention == Precision::BF16) note += ", AVX512_BF16 for attention";
    if (p.dit == Precision::Int8 || p.codec == Precision::Int8) note += ", AMX-INT8 for int8";
    if (p.dit == Precision::BF16 || p.codec == Precision::BF16) note += ", AMX-BF16 for bf16";
    return Fit::Runs;
}
#endif

bool has_avx2() {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
}

Fit avx_vnni_fit(const Precisions & p, std::string & note) {
    if (!has_avx2() || !__builtin_cpu_supports("avxvnni")) {
        note = has_avx2() ? "the CPU lacks AVX-VNNI" : "the CPU lacks AVX2, FMA or F16C";
        return Fit::LacksSet;
    }
    note = uses(p, Precision::Int8) ? "the CPU has AVX2, FMA, F16C and AVX-VNNI; int8 runs on vpdpbusd"
                                    : "the CPU has AVX2, FMA, F16C and AVX-VNNI";
    return Fit::Runs;
}

// bf16 widens its values to float32 for FMA, so it runs no faster than f32 here; int8 runs on vpmaddubsw, which takes
// four instructions where vpdpbusd takes one.
Fit avx2_fit(const Precisions & p, std::string & note) {
    if (!has_avx2()) {
        note = "the CPU lacks AVX2, FMA or F16C";
        return Fit::LacksSet;
    }
    note = uses(p, Precision::Int8) ? "the CPU has AVX2, FMA and F16C, but not AVX-VNNI; int8 runs on vpmaddubsw"
                                    : "the CPU has AVX2, FMA and F16C";
    if (uses(p, Precision::BF16)) note += "; bf16 is multiplied in float32, no faster than f32";
    return Fit::Runs;
}
#endif

#if defined(__aarch64__)
/** Whether the system reports an instruction set: macOS by name, Linux by its bit of AT_HWCAP or AT_HWCAP2. */
bool arm_has([[maybe_unused]] const char * name, [[maybe_unused]] bool second, [[maybe_unused]] int bit) {
#if defined(__APPLE__)
    int value = 0;
    size_t size = sizeof(value);
    return sysctlbyname((std::string("hw.optional.arm.") + name).c_str(), &value, &size, nullptr, 0) == 0 && value != 0;
#elif defined(__linux__)
    return (getauxval(second ? AT_HWCAP2 : AT_HWCAP) >> bit) & 1;
#else
    return false;
#endif
}

bool has_dotprod() { return arm_has("FEAT_DotProd", false, 20); }

/** SME2 with vectors of 512 bits in streaming mode, which the sme set's tiles are written for. */
bool has_sme() {
    if (!arm_has("FEAT_SME2", true, 37)) return false;
#if defined(__APPLE__)
    int64_t bytes = 0;
    size_t size = sizeof(bytes);
    return sysctlbyname("hw.optional.arm.sme_max_svl_b", &bytes, &size, nullptr, 0) == 0 && bytes == 64;
#elif defined(__linux__) && defined(PR_SME_GET_VL)
    return (prctl(PR_SME_GET_VL) & PR_SME_VL_LEN_MASK) == 64;
#else
    return false;
#endif
}

#if defined(IRODORI_SME)
Fit sme_fit(const Precisions &, std::string & note) {
    if (!has_sme() || !has_dotprod()) {
        note = "the CPU lacks SME2 with vectors of 512 bits";
        return Fit::LacksSet;
    }
    note = "the CPU has SME2";
    return Fit::Runs;
}
#endif

Fit i8mm_fit(const Precisions &, std::string & note) {
    if (!has_dotprod() || !arm_has("FEAT_I8MM", true, 13) || !arm_has("FEAT_BF16", true, 14)) {
        note = "the CPU lacks the int8 matrix product or BF16";
        return Fit::LacksSet;
    }
    note = "the CPU has Advanced SIMD with the int8 matrix product and BF16";
#if !defined(IRODORI_SME)
    if (has_sme()) note += "; its SME2, which is faster, is not used, as the compiler of this build lacks it";
#endif
    return Fit::Runs;
}

Fit dotprod_fit(const Precisions & p, std::string & note) {
    if (!has_dotprod()) {
        note = "the CPU lacks the dot product instructions";
        return Fit::LacksSet;
    }
    note = uses(p, Precision::Int8) ? "the CPU has Advanced SIMD and its dot products" : "the CPU has Advanced SIMD and its dot products, which int8 alone uses";
    return Fit::Runs;
}

Fit neon_fit(const Precisions &, std::string & note) {
    note = "the CPU has Advanced SIMD";
    return Fit::Runs;
}
#endif

}  // namespace

const std::vector<KernelSet> & kernel_sets() {
    static const std::vector<KernelSet> sets = {
#if defined(__x86_64__)
#if defined(__linux__)
        {"amx", amx_fit, amx_kernels},
#endif
        {"avx512", avx512_fit, avx512_kernels},
        {"avx512-vnni", avx512_vnni_fit, avx512_vnni_kernels},
        {"avx512-skx", avx512_skx_fit, avx512_skx_kernels},
        {"avx-vnni", avx_vnni_fit, avx_vnni_kernels},
        {"avx2", avx2_fit, avx2_kernels},
#endif
#if defined(__aarch64__)
#if defined(IRODORI_SME)
        {"sme", sme_fit, sme_kernels},
#endif
        {"i8mm", i8mm_fit, i8mm_kernels},
        {"dotprod", dotprod_fit, dotprod_kernels},
        {"neon", neon_fit, neon_kernels},
#endif
        {"plain", plain_fit, plain_kernels},
    };
    return sets;
}

Kernels select_kernels(const Precisions & p, const char ** why) {
    // why points into this, which lives as long as the process; a set is chosen once for a run.
    static std::string message;
    const KernelSet * chosen = nullptr;
    std::string note;
    if (const char * forced = std::getenv("IRODORI_KERNELS"); forced && *forced) {
        std::string names;
        for (const KernelSet & s : kernel_sets()) {
            names += names.empty() ? s.name : std::string(", ") + s.name;
            if (std::string(s.name) == forced) chosen = &s;
        }
        if (!chosen) throw std::runtime_error(std::string("IRODORI_KERNELS names ") + forced + ", which this build lacks; it has " + names);
        if (chosen->fit(p, note) != Fit::Runs) throw std::runtime_error(std::string("IRODORI_KERNELS=") + forced + ": " + note);
        message = std::string("IRODORI_KERNELS=") + forced + ", " + note;
    } else {
        std::string lacks_set, lacks_part;
        for (const KernelSet & s : kernel_sets()) {
            const Fit fit = s.fit(p, note);
            if (fit == Fit::Runs) {
                chosen = &s;
                break;
            }
            std::string & first = fit == Fit::LacksSet ? lacks_set : lacks_part;
            if (first.empty()) first = note;
        }
        if (chosen == &kernel_sets().back()) {
            if (!lacks_part.empty()) throw std::runtime_error("--precision " + precisions_name(p) + ": " + lacks_part);
            message = lacks_set.empty() ? "no kernels for this ISA yet, so the plain kernels run, far slower"
                                        : lacks_set + ", so the plain kernels run, far slower";
        } else {
            message = lacks_part.empty() ? note : lacks_part + ", using " + note;
        }
    }
    if (why) *why = message.c_str();
    Kernels k = chosen->kernels();
    k.precision = p.dit;
    return k;
}

Kernels kernels_at(const Kernels & set, Precision products, Precision attention) {
    Kernels k = set;
    k.precision = products;
    k.attention_precision = attention;
    return k;
}

Precisions precisions_from_env() {
    const char * precision = std::getenv("IRODORI_PRECISION");
    return precision && *precision ? parse_precisions(precision) : Precisions{};
}

Kernels kernels_from_env(const char ** why) {
    const Precisions p = precisions_from_env();
    return kernels_at(select_kernels(p, why), p.dit, p.attention);
}

namespace {

int g_threads = 0;

/** The default and how it was found, worked out once. */
const std::pair<int, std::string> & defaults() {
    static const std::pair<int, std::string> d = [] {
        std::string why;
        const int n = default_threads(why);
        return std::pair<int, std::string>(n, why);
    }();
    return d;
}

}  // namespace

void set_threads(int n) { g_threads = n; }

int threads() {
    if (const int group = group_threads()) return group;
    return g_threads > 0 ? g_threads : defaults().first;
}

std::string threads_reason() { return g_threads > 0 ? "--threads" : defaults().second; }

}  // namespace irodori
