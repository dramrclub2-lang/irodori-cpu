#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "kernels.h"
#include "numeric.h"

namespace irodori {

inline double snr(const std::vector<float> & a, const std::vector<float> & b) {
    double signal = 0, noise = 0;
    for (size_t i = 0; i < a.size(); i++) {
        signal += (double) b[i] * b[i];
        noise += (double) (a[i] - b[i]) * (a[i] - b[i]);
    }
    return noise == 0 ? INFINITY : 10 * std::log10(signal / noise);
}

inline std::string snr_text(double db) { return std::isinf(db) ? "equal" : std::to_string(db) + " dB"; }

inline const char * type_name(DType type) { return type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0"; }

/** A weight of `type` with values of about unit size, ne = [in, out, k], and the storage that holds it. */
struct Weight {
    std::vector<float> f32;
    std::vector<uint16_t> f16;
    std::vector<Q8Block> q8;
    Source source;
};

inline Weight weight(DType type, int64_t in, int64_t out, int64_t k, std::mt19937 & g) {
    std::normal_distribution<float> d(0.0f, 1.0f / std::sqrt((float) (in * k)));
    Weight w;
    w.f32.resize((size_t) (in * out * k));
    for (float & v : w.f32) v = d(g);
    w.source = {type, w.f32.data(), in, out, k};
    if (type == DType::F16) {
        for (float v : w.f32) w.f16.push_back(f16_bits(v));
        w.source.data = w.f16.data();
    } else if (type == DType::Q8_0) {
        for (size_t at = 0; at < w.f32.size(); at += kQ8Block) {
            Q8Block b;
            const float scale = quantize(&w.f32[at], kQ8Block, b.q);
            b.d = f16_bits(scale);
            w.q8.push_back(b);
        }
        w.source.data = w.q8.data();
    }
    return w;
}

/** The checks of the codec's own kernels (kernels-check-codec.cpp), each true when the set `fast` passes at `p`. */
bool check_spectral(const Kernels & fast, const Kernels & plain, Precision p);
bool check_upsample(const Kernels & fast, const Kernels & plain, Precision p);
bool check_conv_out(const Kernels & fast, const Kernels & plain, Precision p);
bool check_residual_units(const Kernels & fast, Precision p, DType type);

}  // namespace irodori
