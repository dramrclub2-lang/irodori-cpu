#include "opus-celt.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::celt {

void Encoder::encode(Range & range, const float * samples, int budget) {
    const bool hybrid = start_ > 0;
    const int begun = range.tell();
    std::array<float, overlap + frame> x;
    std::copy(tail_.begin(), tail_.end(), x.begin());
    std::copy_n(samples, frame, x.begin() + overlap);
    Pitch pitch;
    if (!hybrid) {
        const bool silence = power(x.data(), overlap + frame) == 0;
        range.flag(silence, 15);
        pitch = prefilter_.run(x.data(), !silence);
        if (silence) {
            std::copy_n(x.begin() + frame, overlap, tail_.begin());
            range.shrink(2);
            energy_.fill(-28);
            restart_ = true;
            return;
        }
        range.flag(pitch.gain > 0, 1);
        if (pitch.gain) {
            const int octave = 27 - __builtin_clz(pitch.period + 1);
            range.uniform(octave, 6);
            range.raw(pitch.period + 1 - (16 << octave), 4 + octave);
            range.raw(pitch.gain - 1, 3);
            range.symbol(0, 2, 4);  // The widest of three filters; the other two gained nothing on speech.
        }
    }
    std::copy_n(x.begin() + frame, overlap, tail_.begin());

    Choices c;
    Transient transient = find_transient(x.data());
    c.short_blocks = transient.strong;
    Spectrum spectrum = mdct(x.data(), c.short_blocks);
    Energies energy = log_energy(spectrum), steady = energy;
    if (c.short_blocks) {
        steady = log_energy(mdct(x.data(), false));
        for (float & e : steady) e += 1.5f;
    } else if (!hybrid && energy_jump(energy, energy_)) {
        c.short_blocks = true;
        for (float & e : steady) e += 1.5f;
        spectrum = mdct(x.data(), true);
        energy = log_energy(spectrum);
        transient.excess = 0.2f;
    }
    range.flag(c.short_blocks, 3);
    normalize(spectrum);

    const Prominence prominence = find_prominence(energy, steady, start_);
    c.boost = prominence.boost;
    const int bytes = budget / 64;
    if (!hybrid && bytes >= 15) choose_resolution(c, spectrum, prominence.importance, transient.excess, bytes);
    else c.tf_flag.fill(c.short_blocks);

    // A steady error is heard less than one that changes.
    Energies target = energy;
    for (int i = start_; i < bands; ++i) {
        if (std::abs(energy[i] - energy_[i]) < 2) target[i] -= 0.25f * error_[i];
    }
    coarse(range, start_, target, energy_, restart_);
    restart_ = false;
    code_resolution(range, start_, c);
    range.symbol(30, 2, 32);  // The strongest spreading of the pulses, as `shapes` applies it.
    if (boost_speech_) {
        // At the switch from SILK, keep more bits below 8 kHz and charge the extra signaling to the frame.
        c.trim = 10;
        for (int i = 0; i < hybrid_band; ++i) c.boost[i] += quantum(i);
    } else if (!hybrid) {
        c.trim = choose_trim(energy, transient.excess);
    }
    code_boosts(range, start_, c);

    int boosts = 0;
    for (int i = start_; i < bands; ++i) boosts += c.boost[i];
    const int used = range.used();
    float wanted = boost_speech_ ? budget - used : budget;
    if (!hybrid) {
        wanted = std::min(wanted, std::max(wanted / 4, 8 * 8 * edge[bands - 2] * prominence.depth));
        // More bits where the frame is louder than most.
        float follow = -10, sum = 0;
        for (int i = 0; i < bands; ++i) {
            follow = std::max(follow - 1, energy[i] - (c.short_blocks ? 1.5f : 0));
            sum += follow;
        }
        const float above = std::clamp(sum / bands - average_, -1.5f, 3.0f);
        average_ += 0.02f * above;
        if (transient.excess < 0.2f) wanted *= 1 + 0.1f * above;
    }
    int least = (used + boosts + 63) / 64 + 2;
    if (hybrid) least = std::max(least, (begun + 44) / 8);  // With fewer than 37 bits the decoder reads no flag before.
    range.shrink(std::clamp(int((wanted + used + 32) / 64), least, range.capacity() / 64));

    const Allocation allocation = allocate(range, start_, c);
    fine(range, start_, allocation, target, energy_);
    shapes(range, start_, allocation, c, spectrum, transients_ < 2);
    refine(range, start_, allocation, target, energy_);
    for (int i = start_; i < bands; ++i) error_[i] = std::clamp(target[i] - energy_[i], -0.5f, 0.5f);
    transients_ = c.short_blocks ? transients_ + 1 : 0;
}

}  // namespace irodori::audio::celt
