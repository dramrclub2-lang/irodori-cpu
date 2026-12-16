#include "opus-celt.h"

#include <algorithm>
#include <cmath>

// The pitch pre-filter takes part of the previous pitch period out of a frame. The decoder's post-filter puts it back
// and shapes the coding noise after the harmonics.
namespace irodori::audio::celt {

namespace {

constexpr int half_max = max_period / 2, half_frame = frame / 2;
constexpr float taps[] = {0.3066406250f, 0.2170410156f, 0.1296386719f};

// Half the rate, whitened: a fourth order prediction softened, with a zero that keeps the low frequencies.
void whiten(const float * x, int n, float * y) {
    const int m = n / 2;
    y[0] = 0.5f * x[0] + 0.25f * x[1];
    for (int i = 1; i < m; ++i) y[i] = 0.5f * x[2 * i] + 0.25f * (x[2 * i - 1] + x[2 * i + 1]);
    double r[5];
    for (int k = 0; k <= 4; ++k) {
        r[k] = 0;
        for (int i = k; i < m; ++i) r[k] += double(y[i]) * y[i - k];
        r[k] *= k ? 1 - (0.008 * k) * (0.008 * k) : 1.0001;
    }
    double a[4] = {}, error = r[0] + 1e-9;
    for (int i = 0; i < 4; ++i) {
        double sum = r[i + 1];
        for (int j = 0; j < i; ++j) sum -= a[j] * r[i - j];
        const double k = sum / error;
        double next[4];
        for (int j = 0; j < i; ++j) next[j] = a[j] - k * a[i - 1 - j];
        std::copy_n(next, i, a);
        a[i] = k;
        error *= 1 - k * k;
    }
    double f[5] = {}, soften = 1;
    for (int i = 0; i < 4; ++i) {
        soften *= 0.9;
        a[i] *= soften;
        f[i] -= a[i];
        f[i + 1] -= 0.8 * a[i];
    }
    f[0] += 0.8;
    for (int i = m - 1; i >= 0; --i) {
        double sum = y[i];
        for (int j = 0; j < std::min(5, i); ++j) sum += f[j] * y[i - 1 - j];
        y[i] = float(sum);
    }
}

struct Found {
    int period;
    float gain;
};

// The period whose last cycle predicts the frame best, or a fraction of it that does nearly as well.
Found search(const float * x, const Pitch & last) {
    std::array<float, half_max + half_frame> y;
    whiten(x, max_period + frame, y.data());
    const float * now = y.data() + half_max;
    const float own = dot(now, now, half_frame) + 1e-9f;
    std::array<float, half_max + 1> energy;
    energy[0] = own;
    for (int t = 1; t <= half_max; ++t) {
        energy[t] = std::max(0.0f, energy[t - 1] + now[-t] * now[-t] - now[half_frame - t] * now[half_frame - t]);
    }
    const auto gain = [&](float product, float e) { return product / std::sqrt(1e-9f + own * e); };

    constexpr int shortest = 3 * min_period / 2;
    // Locate the strongest periods at 12 kHz, then refine each within two lags at 24 kHz.
    std::array<float, (half_max + half_frame) / 2> coarse;
    for (size_t i = 0; i < coarse.size(); ++i) coarse[i] = y[2 * i] + y[2 * i + 1];
    const float * center = coarse.data() + half_max / 2;
    struct Peak { float score = 0; int lag = 0; };
    std::array<Peak, 6> peaks{};
    for (int t = shortest / 2; t < half_max / 2; ++t) {
        const float p = dot(center, center - t, half_frame / 2);
        if (p <= 0) continue;
        const float score = p * p / (1e-9f + energy[2 * t]);
        if (score <= peaks.back().score) continue;
        int at = int(peaks.size()) - 1;
        while (at && peaks[at - 1].score < score) {
            peaks[at] = peaks[at - 1];
            --at;
        }
        peaks[at] = {score, 2 * t};
    }
    int best = 0;
    float highest = 0, chosen = 0;
    for (const Peak & peak : peaks) {
        for (int t = std::max(shortest, peak.lag - 2); t <= std::min(half_max - 1, peak.lag + 2); ++t) {
            const float p = dot(now, now - t, half_frame);
            const float score = p > 0 ? p * p / (1e-9f + energy[t]) : 0;
            if (score > highest || (score == highest && t < best)) {
                highest = score;
                best = t;
                chosen = p;
            }
        }
    }
    if (!best) return {min_period, 0};

    int period = best;
    const float first = gain(chosen, energy[best]);
    float g = first, chosen_energy = energy[best];
    constexpr int check[] = {0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2};
    for (int k = 2; k <= 15; ++k) {
        const int t = (2 * best + k) / (2 * k);
        if (t < min_period / 2) break;
        // A true period also predicts from another multiple of it.
        int other = k == 2 ? (t + best > half_max ? best : best + t) : (2 * check[k] * best + k) / (2 * k);
        other = std::min(other, half_max);
        const float p = 0.5f * (dot(now, now - t, half_frame) + dot(now, now - other, half_frame));
        const float e = 0.5f * (energy[t] + energy[other]);
        const float candidate = gain(p, e);
        const int change = std::abs(t - last.period / 2);
        const float previous = last.gain * 0.09375f * (change <= 1 ? 1 : change <= 2 && 5 * k * k < best ? 0.5f : 0);
        float floor = std::max(0.3f, 0.7f * first - previous);
        if (t < 3 * min_period / 2) floor = std::max(0.4f, 0.85f * first - previous);
        if (candidate > floor) {
            period = t;
            g = candidate;
            chosen = p;
            chosen_energy = e;
        }
    }
    g = std::min(g, std::max(0.0f, chosen) / (chosen_energy + 1e-9f));

    float around[3];
    for (int k = 0; k < 3; ++k) around[k] = dot(now, now - std::min(half_max, period + k - 1), half_frame);
    int full = 2 * period;
    if (around[2] - around[0] > 0.7f * (around[1] - around[0])) ++full;
    else if (around[0] - around[2] > 0.7f * (around[1] - around[2])) --full;
    return {std::clamp(full, min_period, max_period - 2), g};
}

}  // namespace

Pitch Prefilter::run(float * x, bool enabled) {
    std::array<float, max_period + frame> now = history_;
    std::copy_n(x + overlap, frame, now.begin() + max_period);
    Pitch next{last_.period, 0};
    if (enabled) {
        const Found found = search(now.data(), last_);
        float gain = 0.7f * found.gain;
        float floor = std::abs(found.period - last_.period) * 10 > found.period ? 0.4f : 0.2f;
        if (last_.gain > 4) floor -= 0.1f;
        if (last_.gain > 5) floor -= 0.1f;
        if (gain >= std::max(0.2f, floor)) {
            const float before = last_.gain * 0.09375f;
            if (std::abs(gain - before) < 0.1f) gain = before;
            next = {found.period, std::clamp(int(gain * 32 / 3 + 0.5f), 1, 8)};
        }
    }

    const float * s = now.data() + max_period;
    const auto past = [&](const Pitch & p, int i) {
        const float * h = s + i - p.period;
        return 0.09375f * p.gain * (taps[0] * h[0] + taps[1] * (h[1] + h[-1]) + taps[2] * (h[2] + h[-2]));
    };
    static const auto fades = [] {
        std::array<float, overlap> f;
        for (int i = 0; i < overlap; ++i) {
            const double sine = std::sin(3.141592653589793 * (i + 0.5) / (2 * overlap));
            const double window = std::sin(3.141592653589793 / 2 * sine * sine);
            f[i] = float(window * window);
        }
        return f;
    }();
    for (int i = 0; i < frame; ++i) {
        const float fade = i < overlap ? fades[i] : 1;
        float out = s[i];
        if (next.gain) out -= fade * past(next, i);
        if (last_.gain && fade < 1) out -= (1 - fade) * past(last_, i);
        x[overlap + i] = out;
    }
    std::copy_n(now.data() + frame, max_period, history_.begin());
    last_ = next;
    return next;
}

}  // namespace irodori::audio::celt
