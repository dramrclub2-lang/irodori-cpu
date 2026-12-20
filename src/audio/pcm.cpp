#include "pcm.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "parallel.h"
#include "wav.h"

namespace irodori {
namespace {

void put(float s, std::string & out) {
    const uint16_t v = (uint16_t) pcm16(s);
    out += (char) v;
    out += (char) (v >> 8);
}

constexpr size_t radius = 127;

const auto & half_band() {
    // A half-band sinc with a Blackman window. Even taps away from the centre vanish; odd taps come in pairs.
    static const auto taps = [] {
        std::array<double, (radius + 1) / 2> h{};
        constexpr double pi = 3.14159265358979323846;
        for (size_t i = 0; i < h.size(); i++) {
            const double d = 2 * i + 1, a = pi * d / radius;
            const double window = 0.42 + 0.5 * std::cos(a) + 0.08 * std::cos(2 * a);
            h[i] = (i % 2 ? -1 : 1) * window / (pi * d);
        }
        return h;
    }();
    return taps;
}

}  // namespace

std::vector<float> upsample_24k(const std::vector<float> & input, size_t samples) {
    if (input.size() != (samples + 1) / 2) throw std::invalid_argument("wrong 24 kHz sample count");
    const auto & taps = half_band();
    std::vector<float> padded(taps.size() + input.size() + taps.size());
    std::copy(input.begin(), input.end(), padded.begin() + taps.size());
    std::vector<float> out(samples);
    const size_t pairs = samples / 2;
    parallel_for((pairs + 1023) / 1024, [&](int64_t block) {
        const size_t end = std::min(pairs, (size_t) (block + 1) * 1024);
        for (size_t i = block * 1024; i < end; i++) {
            out[i * 2] = input[i];
            const float * x = padded.data() + taps.size() + i;
            double sum[4] = {};
            for (size_t k = 0; k < taps.size(); k++) sum[k % 4] += taps[k] * (*(x - k) + x[1 + k]);
            out[i * 2 + 1] = (float) (2 * (sum[0] + sum[1] + sum[2] + sum[3]));
        }
    });
    if (samples % 2) out.back() = input.back();
    return out;
}

PcmEncoder::PcmEncoder(int sample_rate, int input_rate) {
    if (input_rate == 24000 && sample_rate == 24000) return;
    if (input_rate != 48000) throw std::invalid_argument("PCM cannot convert this input rate");
    if (sample_rate == 24000) pending_.resize(radius);
    else if (sample_rate != 48000) throw std::invalid_argument("PCM takes 24000 or 48000 Hz");
}

void PcmEncoder::write(const float * samples, size_t n, std::string & out) {
    if (!n) return;
    if (pending_.empty()) {
        out.reserve(out.size() + 2 * n);
        for (size_t i = 0; i < n; i++) put(samples[i], out);
        return;
    }
    pending_.insert(pending_.end(), samples, samples + n);
    decimate(out);
}

void PcmEncoder::finish(std::string & out) {
    if (pending_.empty()) return;
    pending_.resize(pending_.size() + radius);
    decimate(out);
}

void PcmEncoder::decimate(std::string & out) {
    const auto & taps = half_band();
    size_t i = radius;
    for (; i + radius < pending_.size(); i += 2) {
        double sum = 0.5 * pending_[i];
        for (size_t k = 0; k < taps.size(); k++) {
            const size_t d = 2 * k + 1;
            sum += taps[k] * (pending_[i - d] + pending_[i + d]);
        }
        put((float) sum, out);
    }
    pending_.erase(pending_.begin(), pending_.begin() + (i - radius));
}

}  // namespace irodori
