#include "opus.h"
#include "opus-celt.h"
#include "opus-silk.h"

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
    static constexpr auto table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i << 24;
            for (int j = 0; j < 8; ++j) c = (c << 1) ^ ((c >> 31) ? 0x04c11db7u : 0);
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0;
    for (size_t i = 0; i < size; ++i) crc = (crc << 8) ^ table[(crc >> 24) ^ uint8_t(data[i])];
    return crc;
}

}  // namespace

// The samples waiting for their packets, and the packets' rate.
class OpusEncoder::Packets {
public:
    // Under 56 kbps SILK codes the first 8 kHz and CELT the rest; from there on CELT alone sounds as good or better.
    explicit Packets(int kbps)
        : asked_(kbps * 160), hybrid_(kbps < 56), fineness_(1.42 * std::log2(kbps) - 8.67),
          celt_(hybrid_ ? celt::hybrid_band : 0) {
        samples_.assign(reach + skip, 0);
        speech_.assign(silk::past, 0);
    }

    void add(float sample) { samples_.push_back(sample); }
    bool ready() const { return samples_.size() >= size_t(reach + needed); }
    void pad() { samples_.resize(std::max(samples_.size(), size_t(reach + needed))); }

    std::string next() {
        // Eighths of a bit. The TOC, the lacing and the page headers take their part.
        constexpr double around = 64 * (2 + 27.0 / most_packets);
        const double target = asked_ - around;
        double budget = std::clamp(target - excess_ / 50, 0.7 * target, 1.3 * target);
        celt::Range range(1275);
        if (hybrid_) {
            // The bands over 8 kHz take the same bits in every frame, and SILK's quality moves slowly towards the
            // rate: over 2 s for what the stream is ahead or behind, over 8 s for what this speech needs.
            constexpr double bits_a_step = 1760, span = 100;
            downsample();
            silk_.encode(range, speech_.data() + silk::past, float(fineness_ - excess_ / (bits_a_step * span)));
            fineness_ = std::clamp(fineness_ - excess_ / (bits_a_step * span * 4 * span), -4.0, 8.0);
            range.flag(false, 12);  // No CELT frame besides for a change of mode.
            speech_.erase(speech_.begin(), speech_.begin() + silk::frame);
            budget = 8 * (0.03375 * asked_ - 33);
        }
        std::array<float, frame> x;
        const float * s = samples_.data() + reach + celt::overlap;
        for (int i = 0; i < frame; ++i) x[i] = s[i] - celt::preemphasis * s[i - 1];
        celt_.encode(range, x.data(), int(budget));
        samples_.erase(samples_.begin(), samples_.begin() + frame);
        const std::string data = range.finish();
        excess_ = std::max(excess_ + 64.0 * data.size() + around - asked_, -10 * asked_);
        return char(hybrid_ ? 0x78 : 0xf8) + data;
    }

private:
    static constexpr int reach = 96;  // Of the filter to 16 kHz.
    static constexpr int lag = 39;  // Of the decoder's filter from it.
    static constexpr int needed = frame + lag + 3 * silk::ahead + reach;

    void downsample() {
        static const auto filter = [] {
            std::array<float, 2 * reach + 1> h;
            double sum = 0;
            for (int i = -reach; i <= reach; ++i) {
                const double t = 3.141592653589793 * i / 3, w = 3.141592653589793 * i / (reach + 1);
                const double v = (i ? std::sin(t) / t : 1) * (0.42 + 0.5 * std::cos(w) + 0.08 * std::cos(2 * w));
                h[i + reach] = float(v);
                sum += v;
            }
            for (float & v : h) v = float(v / sum * 32768);
            return h;
        }();
        while (speech_.size() < size_t(silk::past + silk::frame + silk::ahead)) {
            const float * x = samples_.data() + lag + 3 * (speech_.size() - silk::past);
            speech_.push_back(celt::dot(filter.data(), x, 2 * reach + 1));
        }
    }

    double asked_, excess_ = 0;
    bool hybrid_;
    double fineness_;
    std::vector<float> samples_;  // From `reach` before the next frame.
    std::vector<float> speech_;  // At 16 kHz, from silk::past before the next frame.
    silk::Encoder silk_;
    celt::Encoder celt_;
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
