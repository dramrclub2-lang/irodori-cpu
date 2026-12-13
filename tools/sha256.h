#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

// SHA-256 (FIPS 180-4), speech.cpp's, for checking a fetched model file without linking a library.
class Sha256 {
public:
    Sha256();
    void update(const void * data, size_t size);
    // The object takes no more bytes after either.
    std::array<uint8_t, 32> digest();
    std::string hex();

private:
    void block(const uint8_t * p);

    uint32_t state_[8];
    uint8_t buffer_[64];
    size_t buffered_ = 0;
    uint64_t length_ = 0;
};
