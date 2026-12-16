#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace irodori::audio {

// MSB-first bitstream writer used by both MP3 and AAC encoders.
class BitWriter {
public:
    explicit BitWriter(size_t reserve_bytes = 0) {
        if (reserve_bytes > 0) buf_.reserve(reserve_bytes);
    }

    void put(uint32_t value, int bits) {
        if (bits <= 0) return;
        const uint32_t masked = bits == 32 ? value : (value & ((1u << bits) - 1u));
        acc_ = (acc_ << bits) | masked;
        acc_bits_ += bits;
        while (acc_bits_ >= 8) {
            acc_bits_ -= 8;
            buf_.push_back(static_cast<uint8_t>((acc_ >> acc_bits_) & 0xFFu));
        }
    }

    void put_bytes(const uint8_t * data, size_t n) {
        if (acc_bits_ == 0) {
            buf_.insert(buf_.end(), data, data + n);
        } else {
            for (size_t i = 0; i < n; i++) put(data[i], 8);
        }
    }

    void align_byte() {
        if (acc_bits_ > 0) {
            buf_.push_back(static_cast<uint8_t>((acc_ << (8 - acc_bits_)) & 0xFFu));
            acc_ = 0;
            acc_bits_ = 0;
        }
    }

    size_t bit_pos() const { return buf_.size() * 8 + static_cast<size_t>(acc_bits_); }
    size_t byte_size() const { return buf_.size() + (acc_bits_ > 0 ? 1u : 0u); }
    const std::vector<uint8_t> & bytes() const { return buf_; }

    void append_to(std::string & out) {
        align_byte();
        out.append(reinterpret_cast<const char *>(buf_.data()), buf_.size());
    }

    void clear() {
        buf_.clear();
        acc_ = 0;
        acc_bits_ = 0;
    }

private:
    std::vector<uint8_t> buf_;
    uint64_t acc_ = 0;
    int acc_bits_ = 0;
};

}  // namespace irodori::audio
