#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"

namespace irodori {

/** A convolution of the codec, packed at the precision of `k`. */
struct CodecConv {
    Packed w;  // its format and shape alone when the bins or products below hold it
    std::vector<Packed> spectrum;
    std::vector<Packed> products;              // an upsampling's (kernels/upsample.h)
    std::vector<float> products_bias;          // the bias once for each frame of its stride
    std::vector<std::vector<float>> in_place;  // the values of the bins or the products, where a set reads them as they are
    std::vector<float> taps;  // the same of taps that were put together from several tensors
    std::vector<float> bias;
    int64_t in = 0, out = 0, k = 0;

    CodecConv() = default;
    /** A residual unit's conv1 runs through the DFT up to 384 channels, an upsampling of up to 768 through F(3, 2) where the set has it. */
    enum class Use { Plain, Residual, Upsampling };
    CodecConv(const Gguf & model, const Kernels & kernels, const std::string & name, Use use = Use::Plain);

    /** The multiply-adds of t input frames. */
    double macs(int64_t t, int64_t dilation = 1) const;

    const Packed * bins() const { return spectrum.empty() ? nullptr : spectrum.data(); }
};

}  // namespace irodori
