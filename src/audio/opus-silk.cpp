#include "opus-silk.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::silk {

bool Encoder::settles(const Frame & f) {
    static const auto waves = [] {
        std::array<std::array<float, 10>, 17> w;
        for (int i = 0; i < 17; ++i) for (int j = 0; j < 5; ++j) {
            w[i][j] = float(std::cos(3.141592653589793 * i * j / 16) / 128);
            w[i][5 + j] = float(std::sin(3.141592653589793 * i * j / 16) / 128);
        }
        return w;
    }();
    float most = 0;
    for (int i = 0; i < 17; ++i) {
        for (int k = 0; k < subframes; ++k) {
            float real = 0, imaginary = 0;
            for (int j = 0; j < 5; ++j) {
                real += waves[i][j] * f.taps_of(k)[j];
                imaginary += waves[i][5 + j] * f.taps_of(k)[j];
            }
            const float gain = 0.5f * std::log2(real * real + imaginary * imaginary + 1e-6f);
            growth_[i] = std::clamp(growth_[i] + gain * subframe / f.lag_of(k), 0.0f, 4.0f);
        }
        most = std::max(most, growth_[i]);
    }
    return most < 3;
}

void Encoder::encode(Range & range, const float * x, float fineness) {
    std::array<Shape, subframes> shapes;
    std::array<float, subframes> levels;
    for (int k = 0; k < subframes; ++k) {
        shapes[k] = find_shape(x + k * subframe + subframe / 2, fineness);
        levels[k] = shapes[k].level;
    }
    Frame f;
    const Pitch pitch = find_pitch(x);
    if (pitch.strength > 0.4f) {
        f.lag = pitch.lag;
        f.contour = pitch.contour;
        // On a steady tone the filters repeat each other, and the decoder's roundings would grow past the signal within
        // ten frames. Speech stays under 2.3 octaves (4,800 frames, 2026-12-16).
        f.voiced = find_taps(x, f, levels) > 0;
        if (!f.voiced) growth_.fill(0);
        if (f.voiced && !settles(f)) f.voiced = false;
    } else {
        growth_.fill(0);
    }

    find_envelope(x, shapes, started_ ? &lsf_ : nullptr, f);
    // The decoder adds an offset to every sample, which only the lowest gain keeps under a 16-bit step in silence.
    const bool silence = std::all_of(x, x + frame, [](float v) { return v == 0; });
    for (int k = 0; k < subframes; ++k) {
        const float step = silence ? gain(0) : levels[k];
        f.gain[k] = std::clamp(int(std::lround(std::log2(step / gain(0)) / 0.22744f)), 0, 63);
    }
    // The gain falls by at most four steps a subframe.
    for (int k = subframes - 2; k >= 0; --k) f.gain[k] = std::min(f.gain[k], f.gain[k + 1] + 4);
    for (int k = 0; k < subframes; ++k) gain_ = f.gain[k] = coded_gain(f.gain[k], gain_, k == 0);

    const Filter second = to_filter(f.envelope.lsf);
    const Filter first = f.blend < 4 ? to_filter(blended(lsf_, f.envelope.lsf, f.blend)) : second;
    quantize(x, f, {first, second}, shapes, memory_);
    code(range, f);
    lsf_ = f.envelope.lsf;
    started_ = true;
}

}  // namespace irodori::audio::silk
