#include "opus.h"
#include "opus-celt.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace irodori::audio {

namespace {

void append(std::string & out, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) out += char(value >> (8 * i));
}

uint32_t checksum(const char * data, size_t size) {
    uint32_t crc = 0;
    for (size_t i = 0; i < size; ++i) {
        crc ^= uint32_t(uint8_t(data[i])) << 24;
        for (int j = 0; j < 8; ++j) crc = (crc << 1) ^ ((crc >> 31) ? 0x04c11db7u : 0);
    }
    return crc;
}

std::string encode(const float * x, int bytes, celt::Energies & history, bool & intra) {
    using namespace celt;
    Range range(bytes);
    const bool silence = power(x, frame + overlap) == 0;
    range.flag(silence, 15);
    if (silence) {
        history.fill(-28);
        intra = true;
    } else {
        range.flag(false, 1);  // No pitch filter.
        const bool short_blocks = transient(x);
        range.flag(short_blocks, 3);
        const auto spectrum = mdct(x, short_blocks);
        const auto target = log_energy(spectrum);
        coarse(range, target, history, intra);
        intra = false;
        const auto allocation = allocate(range, short_blocks, spectrum);
        fine(range, allocation, target, history);
        shapes(range, allocation, spectrum, short_blocks);
        refine(range, allocation, target, history);
    }
    return range.finish();
}

}  // namespace

OpusEncoder::OpusEncoder(int sample_rate, int bitrate_kbps) : bitrate_(bitrate_kbps) {
    if (sample_rate != 48000) throw std::invalid_argument("Opus requires 48000 Hz input");
    if (bitrate_ < 16 || bitrate_ > 256) throw std::invalid_argument("Opus bitrate must be 16 to 256 kbps");
}

void OpusEncoder::page(unsigned flags, uint64_t granule, std::string & out) {
    const size_t start = out.size();
    out += "OggS";
    out += char(0);
    out += char(flags);
    append(out, granule, 8);
    append(out, serial_, 4);
    append(out, sequence_++, 4);
    append(out, 0, 4);
    out += char(lacing_.size());
    out += lacing_;
    out += payload_;
    const auto crc = checksum(out.data() + start, out.size() - start);
    for (int i = 0; i < 4; ++i) out[start + 22 + i] = char(crc >> (8 * i));
    lacing_.clear();
    payload_.clear();
}

void OpusEncoder::packet(int padding, bool last, std::string & out) {
    using namespace celt;
    // Alternate packet lengths at odd kbps. One byte of the packet is the fullband mono 20 ms TOC.
    const int bytes = (bitrate_ * 5 + int(frames_ % 2)) / 2;
    const auto frame_data = encode(input_.data(), bytes - 1, energy_, intra_);
    if (!frames_) {
        serial_ = checksum(frame_data.data(), frame_data.size());
        payload_ = "OpusHead";
        payload_ += char(1);
        payload_ += char(1);
        append(payload_, overlap, 2);
        append(payload_, 48000, 4);
        append(payload_, 0, 3);
        lacing_ += char(payload_.size());
        page(2, 0, out);

        constexpr char vendor[] = "irodori-cpu";
        payload_ = "OpusTags";
        append(payload_, sizeof(vendor) - 1, 4);
        payload_ += vendor;
        append(payload_, 0, 4);
        lacing_ += char(payload_.size());
        page(0, 0, out);
    }

    lacing_.append(bytes / 255, char(255));
    lacing_ += char(bytes % 255);
    payload_ += char(0xf8);
    payload_ += frame_data;
    ++frames_;
    // Deliver the first 20 ms immediately, then amortize the page header over four packets.
    if (last || frames_ % 4 == 1) page(last ? 4 : 0, frames_ * frame - padding, out);
    std::copy_n(input_.data() + frame, overlap, input_.data());
    filled_ = 0;
}

void OpusEncoder::write(const float * samples, size_t n, std::string & out) {
    using namespace celt;
    if (finished_) throw std::logic_error("cannot write to a finished Opus stream");
    while (n) {
        const size_t take = std::min(n, size_t(frame - filled_));
        for (size_t i = 0; i < take; ++i) {
            if (!std::isfinite(samples[i])) throw std::invalid_argument("non-finite Opus input sample");
            const float sample = std::clamp(samples[i], -1.0f, 1.0f);
            input_[overlap + filled_++] = sample - preemphasis * previous_;
            previous_ = sample;
        }
        n -= take;
        samples += take;
        if (filled_ == frame) packet(0, false, out);
    }
}

void OpusEncoder::finish(std::string & out) {
    using namespace celt;
    if (finished_) return;
    finished_ = true;
    int remaining = filled_ + overlap;
    std::fill(input_.begin() + overlap + filled_, input_.end(), 0);
    input_[overlap + filled_] = -preemphasis * previous_;
    if (remaining > frame) {
        packet(0, false, out);
        remaining -= frame;
        std::fill(input_.begin() + overlap, input_.end(), 0);
    }
    packet(frame - remaining, true, out);
}

}  // namespace irodori::audio
