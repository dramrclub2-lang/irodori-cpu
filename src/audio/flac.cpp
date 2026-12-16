#include "flac.h"

#include <algorithm>
#include <stdexcept>

#include "wav.h"

namespace irodori {
namespace {

constexpr size_t kBlock = 4096;

void put16(std::string & out, uint16_t v) {
    out += (char) (v >> 8);
    out += (char) v;
}

template <typename T> T crc(const std::string & out, size_t start, T polynomial) {
    constexpr int high = 8 * sizeof(T) - 1;
    T value = 0;
    for (size_t i = start; i < out.size(); i++) {
        value ^= (uint8_t) out[i] << (high - 7);
        for (int bit = 0; bit < 8; bit++) value = (T) ((value << 1) ^ ((value >> high) ? polynomial : 0));
    }
    return value;
}

// FLAC's frame numbers use the original UTF-8 coding, up to six bytes.
void frame_number(std::string & out, uint32_t v) {
    if (v < 128) {
        out += (char) v;
        return;
    }
    int n = 2;
    while (v >= (1u << (5 * n + 1))) n++;
    out += (char) ((0xffu << (8 - n)) | (v >> (6 * (n - 1))));
    for (int i = n - 2; i >= 0; i--) out += (char) (0x80 | ((v >> (6 * i)) & 63));
}

struct Bits {
    std::string & out;
    unsigned used = 0;

    void write(uint32_t value, unsigned n) {
        while (n) {
            if (!used) out += '\0';
            const unsigned take = std::min(8 - used, n);
            n -= take;
            out.back() |= (char) (((value >> n) & ((1u << take) - 1)) << (8 - used - take));
            used = (used + take) % 8;
        }
    }
};

uint32_t residual(const std::vector<int16_t> & s, size_t i, unsigned order) {
    int d = s[i];
    if (order >= 1) d -= s[i - 1];
    if (order >= 2) d -= s[i - 1] - s[i - 2];
    return d >= 0 ? 2 * d : -2 * d - 1;
}

void subframe(std::string & out, const std::vector<int16_t> & s) {
    if (std::all_of(s.begin(), s.end(), [&](int16_t x) { return x == s.front(); })) {
        out += '\0';
        put16(out, s.front());
        return;
    }
    // Choose a fixed predictor and a single Rice partition only if they beat verbatim, including the warm-up.
    size_t best = s.size() * 16;
    unsigned order = 0, rice = 0;
    for (unsigned p = 0; p <= 2 && p < s.size(); p++) {
        uint64_t sum = 0;
        for (size_t i = p; i < s.size(); i++) sum += residual(s, i, p);
        unsigned k = 0;
        while (k < 14 && (sum >> k) > s.size() - p) k++;
        size_t bits = 16 * p + 10 + (k + 1) * (s.size() - p);
        for (size_t i = p; i < s.size(); i++) bits += residual(s, i, p) >> k;
        if (bits < best) {
            best = bits;
            order = p;
            rice = k;
        }
    }
    if (best == s.size() * 16) {
        out += (char) 2;
        for (int16_t x : s) put16(out, x);
        return;
    }
    out += (char) (16 + 2 * order);
    for (unsigned i = 0; i < order; i++) put16(out, s[i]);
    Bits bits{out};
    bits.write(rice, 10);  // method 0, partition order 0, Rice parameter
    for (size_t i = order; i < s.size(); i++) {
        const uint32_t v = residual(s, i, order);
        const uint32_t zeros = v >> rice;
        out.append(zeros / 8, '\0');
        bits.write(1, zeros % 8 + 1);
        bits.write(v, rice);
    }
}

}  // namespace

FlacEncoder::FlacEncoder(int sample_rate) {
    if (sample_rate != 48000) throw std::invalid_argument("FLAC takes 48000 Hz");
    block_.reserve(kBlock);
}

void FlacEncoder::header(std::string & out) {
    if (started_) return;
    started_ = true;
    out += "fLaC";
    out.append("\x80\0\0\x22", 4);
    put16(out, kBlock);
    put16(out, kBlock);
    out.append(6, '\0');  // unknown frame sizes
    put16(out, 48000 >> 4);
    put16(out, 15 << 4);  // 48000's low nibble is 0, mono, 16 bits
    out.append(4 + 16, '\0');  // unknown total samples and MD5
}

void FlacEncoder::frame(std::string & out) {
    const size_t start = out.size();
    put16(out, 0xfff8);
    put16(out, 0x7008);  // explicit 16-bit block length, rate from STREAMINFO, mono signed 16-bit
    frame_number(out, number_++);
    put16(out, (uint16_t) (block_.size() - 1));
    out += (char) crc<uint8_t>(out, start, 0x07);
    subframe(out, block_);
    put16(out, crc<uint16_t>(out, start, 0x8005));
    block_.clear();
}

void FlacEncoder::write(const float * samples, size_t n, std::string & out) {
    header(out);
    for (size_t i = 0; i < n; i++) {
        block_.push_back(pcm16(samples[i]));
        if (block_.size() == kBlock) frame(out);
    }
}

void FlacEncoder::finish(std::string & out) {
    header(out);
    if (!block_.empty()) frame(out);
}

}  // namespace irodori
