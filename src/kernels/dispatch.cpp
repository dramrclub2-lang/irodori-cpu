#include <cstdlib>
#include <stdexcept>
#include <thread>

#include "kernels.h"

namespace irodori {

#if defined(__x86_64__)
const Kernels & avx512_kernels();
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

Kernels select_kernels(const Precisions & p, const char ** why) {
    Kernels k = plain_kernels();
    const bool bf16 = p.dit == Precision::BF16 || p.codec == Precision::BF16 || p.attention == Precision::BF16;
    const bool int8 = p.dit == Precision::Int8 || p.codec == Precision::Int8;
#if defined(__x86_64__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl")) {
        if (bf16 && !__builtin_cpu_supports("avx512bf16")) {
            throw std::runtime_error("--precision bf16 runs on AVX512_BF16, which this CPU lacks; run f32 or int8");
        }
        if (int8 && !__builtin_cpu_supports("avx512vnni")) {
            throw std::runtime_error("--precision int8 runs on AVX512_VNNI, which this CPU lacks; run f32 or bf16");
        }
        if (why) *why = bf16 && int8 ? "the CPU has AVX-512F, BW, VL, BF16 and VNNI"
                        : bf16       ? "the CPU has AVX-512F, BW, VL and BF16"
                        : int8       ? "the CPU has AVX-512F, BW, VL and VNNI"
                                     : "the CPU has AVX-512F, BW and VL";
        k = avx512_kernels();
    } else if (why) {
        *why = "the CPU lacks AVX-512F, BW or VL, so the plain kernels run, far slower";
    }
#else
    (void) bf16;
    (void) int8;
    if (why) *why = "no kernels for this ISA yet, so the plain kernels run, far slower";
#endif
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
    return precision ? parse_precisions(precision) : Precisions{};
}

Kernels kernels_from_env(const char ** why) {
    const char * forced = std::getenv("IRODORI_KERNELS");
    const Precisions p = precisions_from_env();
    if (forced && std::string(forced) == "plain") {
        if (why) *why = "IRODORI_KERNELS=plain";
        return kernels_at(plain_kernels(), p.dit, p.attention);
    }
    return kernels_at(select_kernels(p, why), p.dit, p.attention);
}

namespace {

int g_threads = 0;

}  // namespace

void set_threads(int n) { g_threads = n; }

int threads() {
    if (g_threads > 0) return g_threads;
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? (int) n : 1;
}

}  // namespace irodori
