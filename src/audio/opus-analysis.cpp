#include "opus-celt.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::celt {

// Compares the energy's envelope, smeared as the ear masks (6.7 dB a millisecond after a sound and 13.9 before it),
// with its mean: a high mean of the inverse envelope means stretches in which a long block's noise would be heard.
Transient find_transient(const float * x) {
    constexpr int pairs = (frame + overlap) / 2;
    std::array<float, pairs> envelope;
    float a = 0, b = 0, sum = 0, level = 0;
    for (int i = 0; i < pairs; ++i) {
        float e = 0;
        for (int j = 0; j < 2; ++j) {
            // High-pass: (1 - 2/z + 1/z^2) / (1 - 1/z + 0.5/z^2).
            const float in = 32768 * x[2 * i + j], out = a + in;
            a = b + out - 2 * in;
            b = in - 0.5f * out;
            if (i >= 6) e += out * out;
        }
        sum += e;
        level = e + 0.9375f * level;
        envelope[i] = 0.0625f * level;
    }
    float peak = level = 0;
    for (int i = pairs - 1; i >= 0; --i) {
        level = envelope[i] + 0.875f * level;
        envelope[i] = 0.125f * level;
        peak = std::max(peak, envelope[i]);
    }
    const float mean = std::sqrt(sum / pairs * peak * 0.5f) + 1e-9f;
    float inverse = 0;
    int n = 0;
    for (int i = 12; i < pairs - 5; i += 4, ++n) inverse += std::min(85.0f, mean / (envelope[i] + 1e-9f));
    const float ratio = inverse / n;
    Transient t;
    t.strong = ratio > 6.25f;
    const float swing = std::clamp(std::sqrt(864 * ratio) - 42, 0.0f, 163.0f);
    t.excess = std::sqrt(std::max(0.0f, 0.0069f * swing - 0.139f));
    return t;
}

bool energy_jump(const Energies & now, const Energies & last) {
    Energies masked = last;
    for (int i = 1; i < bands; ++i) masked[i] = std::max(masked[i], masked[i - 1] - 1);
    for (int i = bands - 2; i >= 0; --i) masked[i] = std::max(masked[i], masked[i + 1] - 1);
    float rise = 0;
    for (int i = 2; i < bands - 1; ++i) rise += std::max(0.0f, std::max(0.0f, now[i]) - std::max(0.0f, masked[i]));
    return rise > bands - 3;
}

Prominence find_prominence(const Energies & energy, const Energies & steady, int start) {
    Prominence p;
    Energies floor;
    p.depth = -32;
    for (int i = 0; i < bands; ++i) {
        // The level of 24-bit noise after pre-emphasis.
        floor[i] = log_width[i] / 16.0f - 14.5f - mean_energy[i] / 16.0f + 0.0062f * (i + 5) * (i + 5);
        p.depth = std::max(p.depth, energy[i] - floor[i]);
    }
    // The envelope under the peaks: it climbs 9 dB a band and falls 12, but stays within 6 dB of the median around.
    Energies under;
    under[0] = steady[0];
    int last = 0;
    for (int i = 1; i < bands; ++i) {
        if (steady[i] > steady[i - 1] + 0.5f) last = i;
        under[i] = std::min(under[i - 1] + 1.5f, steady[i]);
    }
    for (int i = last - 1; i >= 0; --i) under[i] = std::min({under[i], under[i + 1] + 2, steady[i]});
    for (int i = 0; i < bands; ++i) {
        const int reach = i < 2 || i >= bands - 2 ? 1 : 2;
        const int middle = i < 2 ? 1 : i >= bands - 2 ? bands - 2 : i;
        std::array<float, 5> near;
        std::copy_n(steady.begin() + middle - reach, 2 * reach + 1, near.begin());
        std::nth_element(near.begin(), near.begin() + reach, near.begin() + 2 * reach + 1);
        under[i] = std::max({under[i], near[reach] - 1, floor[i]});
        const float over = i < start ? 0 : std::min(4.0f, std::max(0.0f, energy[i] - under[i]));
        p.importance[i] = std::floor(0.5f + 13 * std::exp2(over));
        const float weighted = std::min(4.0f, over * (i < 8 ? 2 : i < 12 ? 1 : 0.5f));
        const int steps = int(weighted * 8 * width(i) * 8 / std::max(48, 8 * width(i)));
        p.boost[i] = steps * quantum(i);
    }
    return p;
}

int choose_trim(const Energies & energy, float excess) {
    float tilt = 0;
    for (int i = 0; i < bands - 1; ++i) tilt += energy[i] * (2 + 2 * i - bands);
    // From 8, 24 dB over the usual middle of 4 at the lowest band, the pitch harmonics come out cleaner: PESQ rose from
    // 4.43 to 4.55 at 64 kbps on 12 sentences, for 0.003 of ViSQOL's similarity over 8 kHz (2026-12-16).
    const float trim = 8 - std::clamp((tilt / (bands - 1) + 1) / 6, -2.0f, 2.0f) - 2 * excess;
    return std::clamp(int(std::floor(0.5f + trim)), 0, 10);
}

namespace {

constexpr int change[2][2][2] = {{{0, -2}, {0, -3}}, {{3, 0}, {1, -1}}};

// The resolution at which a band's bins sum to the least, so that few pulses hold most of it.
int sparsest(const float * shape, int band, bool short_blocks, float bias) {
    const int n = 8 * width(band);
    const bool narrow = width(band) == 1;
    float x[8 * (edge[bands] - edge[bands - 1])];
    const auto cost = [&](const float * v, int octaves) {
        float sum = 0;
        for (int i = 0; i < n; ++i) sum += std::abs(v[i]);
        return sum * (1 + octaves * bias);
    };
    std::copy_n(shape, n, x);
    float least = cost(x, short_blocks ? 3 : 0);
    int best = 0;
    if (short_blocks && !narrow) {
        float finer[8 * (edge[bands] - edge[bands - 1])];
        std::copy_n(x, n, finer);
        haar(finer, n / 8, 8);
        const float c = cost(finer, 4);
        if (c < least) {
            least = c;
            best = -1;
        }
    }
    for (int k = 0; k < (short_blocks || narrow ? 3 : 4); ++k) {
        haar(x, n >> k, 1 << k);
        const float c = cost(x, short_blocks ? 2 - k : k + 1);
        if (c < least) {
            least = c;
            best = k + 1;
        }
    }
    // In halves of an octave, a band too narrow for the last step halfway to it.
    int twice = short_blocks ? 2 * best : -2 * best;
    if (narrow && (twice == 0 || twice == -6)) --twice;
    return twice;
}

}  // namespace

void choose_resolution(Choices & c, const Spectrum & shape, const Energies & importance, float excess, int bytes) {
    const float bias = 0.04f * std::max(-0.25f, 0.5f - excess);
    const float turn = std::max(80.0f, 20480.0f / bytes + 2);
    Bits wanted;
    for (int i = 0; i < bands; ++i) wanted[i] = sparsest(shape.data() + 8 * edge[i], i, c.short_blocks, bias);
    float least = 1e30f;
    for (int select = 0; select < (c.short_blocks ? 2 : 1); ++select) {
        const int * to = change[c.short_blocks][select];
        const auto miss = [&](int i, int flag) { return importance[i] * std::abs(wanted[i] - 2 * to[flag]); };
        float cost[2] = {miss(0, 0), miss(0, 1) + (c.short_blocks ? 0 : turn)};
        Bits from[2] = {};
        for (int i = 1; i < bands; ++i) {
            float next[2];
            for (int flag = 0; flag < 2; ++flag) {
                const bool turned = cost[1 - flag] + turn <= cost[flag];
                from[flag][i] = turned ? 1 - flag : flag;
                next[flag] = std::min(cost[flag], cost[1 - flag] + turn) + miss(i, flag);
            }
            cost[0] = next[0];
            cost[1] = next[1];
        }
        if (std::min(cost[0], cost[1]) >= least) continue;
        least = std::min(cost[0], cost[1]);
        c.tf_select = select;
        c.tf_flag[bands - 1] = cost[1] <= cost[0];
        for (int i = bands - 1; i > 0; --i) c.tf_flag[i - 1] = from[c.tf_flag[i]][i];
    }
}

}  // namespace irodori::audio::celt
