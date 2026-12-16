#pragma once

#include <cstdint>
#include <string>

namespace irodori::audio::celt {

// The range coder of RFC 6716, 4.1 and 5.1. Copying it saves the state, to try a coding and go back.
class Range {
public:
    explicit Range(int bytes) : data_(bytes, 0) {}

    void symbol(unsigned start, unsigned count, unsigned total);
    void flag(bool one, int logp);
    // A symbol by the probabilities of all of them in 256ths.
    void choice(int index, const uint8_t * pdf);
    void uniform(uint32_t index, uint32_t size);
    void raw(uint32_t value, int bits);

    // Cut the frame to this many bytes, the raw bits moved to its new end.
    void shrink(int bytes);

    int capacity() const { return int(data_.size()) * 64; }
    int used() const;  // Eighths of a bit, including termination.
    int tell() const;  // Whole bits, as the decoder counts them for its limits.
    int bits_left() const { return int(data_.size()) * 8 - tell(); }
    std::string finish();

private:
    void emit(uint32_t byte);

    std::string data_;
    int front_ = 0, raw_bits_ = 0;
    uint32_t base_ = 0, width_ = 1u << 31;
};

// The sum of n products, in 16 partial sums so that the compiler can use vectors.
inline float dot(const float * a, const float * b, int n) {
    float sum[16] = {};
    int i = 0;
    for (; i + 16 <= n; i += 16) for (int j = 0; j < 16; ++j) sum[j] += a[i + j] * b[i + j];
    for (int j = 0; i + j < n; ++j) sum[j] += a[i + j] * b[i + j];
    for (int j = 8; j; j /= 2) for (int k = 0; k < j; ++k) sum[k] += sum[k + j];
    return sum[0];
}

}  // namespace irodori::audio::celt
