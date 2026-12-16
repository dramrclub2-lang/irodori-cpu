#pragma once

#include <cstdint>
#include <string>

namespace irodori::audio::celt {

class Range {
public:
    explicit Range(int bytes) : data_(bytes, 0) {}

    void symbol(unsigned start, unsigned count, unsigned total);
    void flag(bool one, int logp);
    void uniform(uint32_t index, uint32_t size);
    void raw(uint32_t value, int bits);

    int capacity() const { return int(data_.size()) * 64; }
    int used() const;  // Eighths of a bit, including termination.
    int bits_left() const { return (capacity() - used()) / 8; }
    std::string finish();

private:
    void emit(uint32_t byte);

    std::string data_;
    int front_ = 0, raw_bits_ = 0;
    uint32_t base_ = 0, width_ = 1u << 31;
};

}  // namespace irodori::audio::celt
