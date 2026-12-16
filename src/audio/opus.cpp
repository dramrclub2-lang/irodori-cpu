#include "opus.h"
#include "opus-celt.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace irodori::audio {

namespace {

constexpr int frame = celt::frame;
constexpr int skip = 312;  // Samples the decoder drops from the start.
constexpr int most_packets = 25;  // On a page.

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

}  // namespace

// The samples waiting for their packets, and the packets' rate.
class OpusEncoder::Packets {
public:
    explicit Packets(int kbps) : asked_(kbps * 160) { samples_.assign(past + skip, 0); }

    void add(float sample) { samples_.push_back(sample); }
    bool ready() const { return samples_.size() >= size_t(past + needed); }
    void pad() { samples_.resize(std::max(samples_.size(), size_t(past + needed))); }

    std::string next() {
        // Eighths of a bit. The TOC, the lacing and the page headers take their part.
        constexpr double around = 64 * (2 + 27.0 / most_packets);
        const double target = asked_ - around;
        const double budget = std::clamp(target - excess_ / 50, 0.7 * target, 1.3 * target);
        celt::Range range(1275);
        std::array<float, frame> x;
        const float * s = samples_.data() + past + celt::overlap;
        for (int i = 0; i < frame; ++i) x[i] = s[i] - celt::preemphasis * s[i - 1];
        celt_.encode(range, x.data(), int(budget));
        samples_.erase(samples_.begin(), samples_.begin() + frame);
        const std::string data = range.finish();
        excess_ = std::max(excess_ + 64.0 * data.size() + around - asked_, -10 * asked_);
        return char(0xf8) + data;
    }

private:
    static constexpr int past = 1;  // For the pre-emphasis.
    static constexpr int needed = frame + celt::overlap;

    double asked_, excess_ = 0;
    std::vector<float> samples_;  // From `past` before the next frame.
    celt::Encoder celt_{0};
};

OpusEncoder::OpusEncoder(int sample_rate, int bitrate_kbps) {
    if (sample_rate != 48000) throw std::invalid_argument("Opus requires 48000 Hz input");
    if (bitrate_kbps < 16 || bitrate_kbps > 256) throw std::invalid_argument("Opus bitrate must be 16 to 256 kbps");
    packets_ = std::make_unique<Packets>(bitrate_kbps);
}

OpusEncoder::OpusEncoder(OpusEncoder &&) noexcept = default;
OpusEncoder::~OpusEncoder() = default;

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

void OpusEncoder::packet(bool last, std::string & out) {
    const std::string data = packets_->next();
    if (!frames_) {
        serial_ = checksum(data.data(), data.size());
        payload_ = "OpusHead";
        payload_ += char(1);
        payload_ += char(1);
        append(payload_, skip, 2);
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
    if (lacing_.size() + data.size() / 255 + 1 > 255) page(0, frames_ * frame, out);
    lacing_.append(data.size() / 255, char(255));
    lacing_ += char(data.size() % 255);
    payload_ += data;
    ++frames_;
    // Deliver the first 20 ms at once, then spread a page's header over more and more packets, up to half a second.
    if (++waiting_ == page_size_ || last) {
        page(last ? 4 : 0, last ? samples_ + skip : frames_ * frame, out);
        waiting_ = 0;
        page_size_ = std::min(2 * page_size_, most_packets);
    }
}

void OpusEncoder::write(const float * samples, size_t n, std::string & out) {
    if (finished_) throw std::logic_error("cannot write to a finished Opus stream");
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(samples[i])) throw std::invalid_argument("non-finite Opus input sample");
        packets_->add(std::clamp(samples[i], -1.0f, 1.0f));
        ++samples_;
        if (packets_->ready()) packet(false, out);
    }
}

void OpusEncoder::finish(std::string & out) {
    if (finished_) return;
    finished_ = true;
    const uint64_t frames = (samples_ + skip + frame - 1) / frame;
    while (frames_ < frames) {
        packets_->pad();
        packet(frames_ + 1 == frames, out);
    }
}

}  // namespace irodori::audio
