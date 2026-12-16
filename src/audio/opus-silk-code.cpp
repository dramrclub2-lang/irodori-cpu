#include "opus-silk.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::silk {

namespace {

constexpr int block = 16, blocks = frame / block;

int change_to(int step, int last) {
    // The index that brings the decoder nearest. Past a point each counts for two steps.
    int best = 0, least = 64;
    for (int i = 0; i <= 40; ++i) {
        const int reached = std::clamp(std::max(2 * i - 16, last + i - 4), 0, 63);
        if (std::abs(reached - step) < least) {
            least = std::abs(reached - step);
            best = i;
        }
    }
    return best;
}

void split(Range & range, const int * pulses, int n, int level) {
    if (n == 1) return;
    int left = 0, sum = 0;
    for (int i = 0; i < n; ++i) {
        sum += pulses[i];
        if (i < n / 2) left += pulses[i];
    }
    if (!sum) return;
    range.choice(left, splits[level][sum - 1]);
    split(range, pulses, n / 2, level + 1);
    split(range, pulses + n / 2, n / 2, level + 1);
}

void code_pulses(Range & range, const Frame & f) {
    int size[frame], sum[blocks], low_bits[blocks];
    for (int i = 0; i < frame; ++i) size[i] = std::abs(f.pulses[i]);
    for (int b = 0; b < blocks; ++b) {
        for (low_bits[b] = 0;; ++low_bits[b]) {
            sum[b] = 0;
            for (int i = b * block; i < (b + 1) * block; ++i) sum[b] += size[i];
            if (sum[b] <= 16) break;
            for (int i = b * block; i < (b + 1) * block; ++i) size[i] >>= 1;
        }
    }
    int level = 0;
    float least = 1e30f;
    for (int r = 0; r < 9; ++r) {
        float bits = cost(rate_level[f.voiced], r);
        for (int b = 0; b < blocks; ++b) bits += cost(pulse_count[r], low_bits[b] ? 17 : sum[b]);
        if (bits < least) {
            least = bits;
            level = r;
        }
    }
    range.choice(level, rate_level[f.voiced]);
    for (int b = 0; b < blocks; ++b) {
        for (int i = 0; i < low_bits[b]; ++i) range.choice(17, pulse_count[i ? 9 : level]);
        range.choice(sum[b], pulse_count[low_bits[b] ? low_bits[b] >= 10 ? 10 : 9 : level]);
    }
    for (int b = 0; b < blocks; ++b) split(range, size + b * block, block, 0);
    constexpr uint8_t low_bit[] = {136, 120};
    for (int b = 0; b < blocks; ++b) {
        if (!low_bits[b]) continue;
        for (int i = b * block; i < (b + 1) * block; ++i) {
            for (int j = low_bits[b] - 1; j >= 0; --j) range.choice((std::abs(f.pulses[i]) >> j) & 1, low_bit);
        }
    }
    for (int b = 0; b < blocks; ++b) {
        if (!sum[b] && !low_bits[b]) continue;
        const uint8_t below = negative[f.voiced][std::min(sum[b], 6)];
        const uint8_t sign[] = {below, uint8_t(256 - below)};
        for (int i = b * block; i < (b + 1) * block; ++i) if (f.pulses[i]) range.choice(f.pulses[i] > 0, sign);
    }
}

}  // namespace

float cost(const uint8_t * pdf, int index) {
    static const auto bits = [] {
        std::array<float, 257> b;
        b[0] = 1e6f;
        for (int i = 1; i <= 256; ++i) b[i] = 8 - std::log2(float(i));
        return b;
    }();
    return bits[pdf[index]];
}

int Frame::lag_of(int k) const { return std::clamp(lag + contours[contour][k], min_lag, max_lag); }

float gain(int step) {
    const int log = ((0x1D1C71 * step) >> 16) + 2090, i = log >> 7, f = log & 127;
    return float((1 << i) + (((-174 * f * (128 - f)) >> 16) + f) * ((1 << i) >> 7)) / 65536;
}

int coded_gain(int step, int last, bool first) {
    step = std::clamp(step, 0, 63);
    if (first) return std::max(step, last - 16);
    const int i = change_to(step, last);
    return std::clamp(std::max(2 * i - 16, last + i - 4), 0, 63);
}

void code(Range & range, const Frame & f) {
    range.flag(true, 1);  // Speech, and no copy of an earlier frame against losses.
    range.flag(false, 1);
    range.choice(2 * f.voiced, frame_type);

    range.choice(f.gain[0] >> 3, gain_high[f.voiced]);
    range.symbol(32 * (f.gain[0] & 7), 32, 256);
    for (int k = 1; k < subframes; ++k) range.choice(change_to(f.gain[k], f.gain[k - 1]), gain_change);

    const Envelope & e = f.envelope;
    range.choice(e.index, envelope_index[f.voiced]);
    for (int k = 0; k < order; ++k) {
        const int v = e.residual[k];
        range.choice(std::clamp(v, -4, 4) + 4, residual_index[residual_choice[e.index][k]]);
        if (std::abs(v) >= 4) range.choice(std::abs(v) - 4, residual_more);
    }
    range.choice(f.blend, interpolation);

    if (f.voiced) {
        range.choice((f.lag - min_lag) >> 3, lag_high);
        range.symbol(32 * ((f.lag - min_lag) & 7), 32, 256);
        range.choice(f.contour, contour_index);
        range.choice(f.periodicity, periodicity);
        for (int t : f.taps) range.choice(t, taps_index + first_taps[f.periodicity]);
        range.choice(0, memory_scale);
    }
    range.symbol(64 * f.seed, 64, 256);
    code_pulses(range, f);
}

}  // namespace irodori::audio::silk
