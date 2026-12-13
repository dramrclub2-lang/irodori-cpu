#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

// SHA-512 (FIPS 180-4), which an SSH signature made by ssh-keygen hashes its message with by default.
class Sha512 {
public:
    Sha512();
    void update(const void * data, size_t size);
    // The object takes no more bytes after it.
    std::array<uint8_t, 64> digest();

private:
    void block(const uint8_t * p);

    uint64_t state_[8];
    uint8_t buffer_[128];
    size_t buffered_ = 0;
    uint64_t length_ = 0;
};
