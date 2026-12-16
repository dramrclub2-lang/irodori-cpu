#include "opus-range.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace irodori::audio::celt {

namespace {

int bit_length(uint32_t x) {
    return 32 - __builtin_clz(x);
}

}  // namespace

void Range::emit(uint32_t byte) {
    // We keep the whole frame for the raw bits anyway, so a carry can be applied in place.
    int i = front_;
    if (byte > 255) {
        for (;;) {
            if (i == 0) throw std::logic_error("Opus range carry past the start of the frame");
            --i;
            data_[i] = char(uint8_t(data_[i]) + 1);
            if (data_[i] != 0) break;
        }
    }
    if (front_ >= int(data_.size())) throw std::logic_error("Opus range exceeds the frame");
    data_[front_++] |= char(byte);
}

void Range::symbol(unsigned start, unsigned count, unsigned total) {
    const uint32_t unit = width_ / total;
    const uint32_t top = width_ - (total - start - count) * unit;
    const uint32_t bottom = start == 0 ? 0 : top - count * unit;
    base_ += bottom;
    width_ = top - bottom;
    while (width_ <= 1u << 23) {
        emit(base_ >> 23);
        base_ = (base_ << 8) & 0x7fffffff;
        width_ <<= 8;
    }
}

void Range::flag(bool one, int logp) {
    const unsigned total = 1u << logp;
    symbol(one ? total - 1 : 0, one ? 1 : total - 1, total);
}

void Range::choice(int index, const uint8_t * pdf) {
    unsigned start = 0;
    for (int i = 0; i < index; ++i) start += pdf[i];
    symbol(start, pdf[index], 256);
}

void Range::uniform(uint32_t index, uint32_t size) {
    const int extra = std::max(0, bit_length(size - 1) - 8);
    symbol(index >> extra, 1, ((size - 1) >> extra) + 1);
    raw(index, extra);
}

void Range::raw(uint32_t value, int bits) {
    if (raw_bits_ + bits > capacity() / 8) throw std::logic_error("Opus raw bits exceed the frame");
    while (bits > 0) {
        const int offset = raw_bits_ % 8;
        const int take = std::min(8 - offset, bits);
        data_[data_.size() - 1 - raw_bits_ / 8] |= char((value & ((1u << take) - 1)) << offset);
        value >>= take;
        raw_bits_ += take;
        bits -= take;
    }
}

void Range::shrink(int bytes) {
    const int raw = (raw_bits_ + 7) / 8, size = int(data_.size());
    if (bytes > size || front_ + raw > bytes) throw std::logic_error("Opus frame cut below its contents");
    data_.erase(size_t(bytes - raw), size_t(size - bytes));
}

int Range::tell() const { return 33 + front_ * 8 + raw_bits_ - bit_length(width_); }

int Range::used() const {
    int log = bit_length(width_);
    uint32_t fraction = width_ >> (log - 16);
    for (int i = 0; i < 3; ++i) {
        fraction = (fraction * fraction) >> 15;
        const int bit = fraction >> 16;
        log = 2 * log + bit;
        fraction >>= bit;
    }
    return (33 + front_ * 8 + raw_bits_) * 8 - log;
}

std::string Range::finish() {
    if (used() > capacity()) throw std::logic_error("Opus frame exceeds its bit budget");
    // Choose an aligned subinterval so that raw bits can occupy the low end of the last byte.
    uint32_t mask = (1u << (bit_length(width_) - 1)) - 1;
    uint32_t end = (base_ + mask) & ~mask;
    if (uint64_t(end) + mask >= uint64_t(base_) + width_) {
        mask >>= 1;
        end = (base_ + mask) & ~mask;
    }
    while (end) {
        emit(end >> 23);
        end = (end << 8) & 0x7fffffff;
    }
    return std::move(data_);
}

}  // namespace irodori::audio::celt
