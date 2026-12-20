#pragma once

#include <functional>

#include "linear.h"

namespace irodori {

inline constexpr char kFastDecoder[] = "fast-24k";

struct FastWeight {
    std::string name;
    int in, out = 0;
    int bytes() const { return 4 * in * (out ? out : 1); }
};

// The tensors in the order of the pinned checkpoint's uncompressed storage records.
std::vector<FastWeight> fast_weights();

class FastDecoder {
public:
    FastDecoder(const std::string & path, const Kernels & kernels);
    FastDecoder(const FastDecoder &) = delete;
    FastDecoder & operator=(const FastDecoder &) = delete;
    std::vector<float> decode(const std::vector<float> & latent, const std::function<bool()> & cancelled = {}) const;

    static constexpr int hop = 960;
    // Three attention windows of radius 30, five convolutions of radius 3, then four overlapping STFT frames.
    static constexpr int reach = (3 * 30 + 5 * 3 + 4 + 2) / 3;

private:
    using Buffer = std::vector<float>;
    Buffer attention(const std::string & prefix, const Buffer & x, const Buffer & rope, int t) const;
    Buffer convolution(const std::string & prefix, const Buffer & x, int t) const;
    Gguf file_;
    Kernels kernels_;
    Linears layers_;
};

}  // namespace irodori
