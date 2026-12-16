#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"

namespace irodori {

/** A convolution of the codec, packed at the precision of `k`. */
struct CodecConv {
    Packed w;  // its format and shape alone when the spectrum holds it
    std::vector<Packed> spectrum;
    std::vector<std::vector<float>> spectrum_values;  // the bins' values, where a set reads them in place
    std::vector<float> taps;  // the same of taps that were put together from several tensors
    std::vector<float> bias;
    int64_t in = 0, out = 0, k = 0;

    CodecConv() = default;
    /** The convolution `name`; with `residual`, conv1 of a residual unit, which runs through the DFT up to 384 channels. */
    CodecConv(const Gguf & model, const Kernels & kernels, const std::string & name, bool residual = false);

    /** The multiply-adds of t frames. */
    double macs(int64_t t, int64_t dilation = 1) const;

    const Packed * bins() const { return spectrum.empty() ? nullptr : spectrum.data(); }
};

}  // namespace irodori
