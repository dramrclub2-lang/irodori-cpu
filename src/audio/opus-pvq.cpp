#include "opus-celt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace irodori::audio::celt {

void haar(float * x, int n, int stride) {
    constexpr float half = 0.70710678f;
    for (int i = 0; i < stride; ++i) {
        for (int j = i; j + stride < n * stride; j += 2 * stride) {
            const float a = half * x[j], b = half * x[j + stride];
            x[j] = a + b;
            x[j + stride] = a - b;
        }
    }
}

namespace {

constexpr int max_bins = 176;
constexpr int max_index = 40;

constexpr int pulses(int index) {
    return index < 8 ? index : (8 + index % 8) << (index / 8 - 1);
}

// The decoder rounds the codebook cost up. Keep an upper bound throughout the three squarings:
// e.g. for 11 bins and 9 pulses the table gives 178 eighths, where ceil(8*log2(V)) gives 177.
int cost(uint32_t size) {
    int log = 31 - __builtin_clz(size);
    const uint64_t unit = uint64_t{1} << log;
    uint64_t f = (size * uint64_t{32768} + unit - 1) / unit;
    for (int i = 0; i < 3; ++i) {
        f = (f * f + 32767) >> 15;
        log *= 2;
        if (f >= 65536) {
            f = (f + 1) / 2;
            ++log;
        }
    }
    return log + (f > 32768);
}

struct Codebooks {
    uint32_t count[max_bins + 1][pulses(max_index) + 1] = {};
    int last[max_bins + 1] = {};
    int bits[max_bins + 1][max_index + 1] = {};

    Codebooks() {
        count[0][0] = 1;
        for (int n = 1; n <= max_bins; ++n) {
            count[n][0] = 1;
            for (int k = 1; k <= pulses(max_index); ++k) {
                const uint64_t total = uint64_t(count[n - 1][k]) + count[n][k - 1] + count[n - 1][k - 1];
                count[n][k] = uint32_t(std::min<uint64_t>(total, UINT32_MAX));
            }
            for (int j = 1; j <= max_index; ++j) {
                const uint32_t size = count[n][pulses(j)];
                if (size == UINT32_MAX) break;
                bits[n][j] = cost(size);
                last[n] = j;
            }
        }
    }

    int nearest(int n, int budget, int available) const {
        const int * b = bits[n];
        int j = int(std::lower_bound(b, b + last[n] + 1, budget) - b);
        if (j > last[n] || (j && budget - b[j - 1] <= b[j] - budget)) --j;
        while (j && b[j] > available) --j;
        return j;
    }

    uint32_t rank(const int * v, int n, int k) const {
        uint32_t index = 0;
        for (; n > 0 && k; --n, ++v) {
            // Negative first components follow all the nonnegative ones. Within each sign,
            // larger magnitudes come first (RFC 6716, 4.3.4.2).
            if (*v < 0) index += (count[n][k] - count[n - 1][k]) / 2 + count[n - 1][k];
            k -= std::abs(*v);
            index += (count[n][k] - count[n - 1][k]) / 2;
        }
        return index;
    }
};

void project(const float * x, int n, int k, int * v) {
    double magnitude[max_bins], norm = 0;
    for (int i = 0; i < n; ++i) {
        magnitude[i] = std::abs(x[i]);
        norm += magnitude[i];
    }
    const double scale = norm > 0 ? (k - 1) / norm : 0;
    double dot = 0;
    int length2 = 0;
    for (int i = 0; i < n; ++i) {
        v[i] = int(scale * magnitude[i]);
        k -= v[i];
        dot += magnitude[i] * v[i];
        length2 += v[i] * v[i];
    }
    // The decoder normalizes the result. Maximize squared correlation after each pulse.
    while (k-- > 0) {
        int best = 0;
        double numerator = -1, denominator = 1;
        for (int i = 0; i < n; ++i) {
            const double d = dot + magnitude[i];
            const int l = length2 + 2 * v[i] + 1;
            if (d * d * denominator > numerator * l) {
                best = i;
                numerator = d * d;
                denominator = l;
            }
        }
        length2 += 2 * v[best] + 1;
        ++v[best];
        dot += magnitude[best];
    }
    for (int i = 0; i < n; ++i) if (x[i] < 0) v[i] = -v[i];
}

// The angle drives integer bit allocation, so the decoder's fixed-point approximations
// in Appendix A must be used even for floating point input.
int product(int a, int b) { return (a * b + 16384) >> 15; }

int log_cosine(int angle) {
    const int x = (angle * angle + 4096) >> 13;
    const int correction = product(x, -7651 + product(x, 8277 + product(x, -626)));
    const int cosine = 32768 - x + correction;
    const int exponent = 32 - __builtin_clz(cosine);
    const int mantissa = cosine << (15 - exponent);
    return 2048 * exponent + product(mantissa, 7932 + product(mantissa, -2597));
}

int difference(int angle, int n, int lm, bool temporal) {
    if (angle == 0) return -16384;
    if (angle == 16384) return 16384;
    const int ratio = log_cosine(16384 - angle) - log_cosine(angle);
    int delta = product((n - 1) * 128, ratio);
    if (temporal) {
        if (angle > 8192) delta -= delta >> (4 - lm);
        else delta = std::min(0, delta + ((n * 8) >> (5 - lm)));
    }
    return delta;
}

int divisions(int n, int log_bins, int budget) {
    constexpr int exp2[] = {16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048};
    const int precision = std::min({budget / (2 * n - 1) + log_bins / 2 - 4, budget - log_bins - 32, 64});
    if (precision < 4) return 1;
    const int steps = exp2[precision % 8] >> (14 - precision / 8);
    return steps + steps % 2;
}

int theta(Range & range, const float * x, int n, int steps, bool temporal) {
    if (steps == 1) return 0;
    const double angle = std::atan2(std::sqrt(power(x + n, n)), std::sqrt(power(x, n)));
    const int code = int(std::round(angle * (2 / 3.141592653589793) * steps));
    if (temporal) {
        range.uniform(code, steps + 1);
    } else {
        const int peak = steps / 2 + 1;
        const int count = std::min(code, steps - code) + 1;
        const int before = count * (count - 1) / 2;
        const int start = code < peak ? before : peak * peak - before - count;
        range.symbol(start, count, peak * peak);
    }
    return code * 16384 / steps;
}

// Turn pairs of bins against each other before the pulses are placed, as the decoder turns them back: few pulses then
// spread over the band instead of sounding as tones.
void rotate(float * x, int n, int step, float c, float s) {
    for (int i = 0; i < n - step; ++i) {
        const float a = x[i], b = x[i + step];
        x[i + step] = c * b + s * a;
        x[i] = c * a - s * b;
    }
    for (int i = n - 2 * step - 1; i >= 0; --i) {
        const float a = x[i], b = x[i + step];
        x[i + step] = c * b + s * a;
        x[i] = c * a - s * b;
    }
}

// The strongest of the four settings: at 64 kbps the others took 0.02 from ViSQOL's score (2026-12-16).
void spread_out(float * x, int n, int k, int blocks) {
    if (2 * k >= n) return;
    const float gain = float(n) / (n + 5 * k);
    const float angle = 1.5707963f * 0.5f * gain * gain;
    const float c = std::cos(angle), s = std::sin(angle);
    int step = 0;
    if (n >= 8 * blocks) {
        // The square root of a block's bins, rounded.
        step = 1;
        while ((step * step + step) * blocks + blocks / 4 < n) ++step;
    }
    const int part = n / blocks;
    for (int b = 0; b < blocks; ++b) {
        rotate(x + b * part, part, 1, c, -s);
        if (step) rotate(x + b * part, part, step, s, -c);
    }
}

// Gather the bins of each block. Blocks that came of splitting a long one follow the order of their sequencies.
void by_block(float * x, int n, int blocks, bool split) {
    float t[max_bins];
    const int part = n / blocks;
    for (int b = 0; b < blocks; ++b) {
        int at = b;
        if (split) {
            int reversed = 0, gray = 0;
            for (int i = 1, j = blocks / 2; i < blocks; i *= 2, j /= 2) if (b & i) reversed |= j;
            for (int v = reversed; v; v >>= 1) gray ^= v;
            at = blocks - 1 - gray;
        }
        for (int j = 0; j < part; ++j) t[at * part + j] = x[j * blocks + b];
    }
    std::copy_n(t, n, x);
}

struct Partition {
    Range & range;
    const Codebooks & books;
    int available;
    int band;

    void encode(float * x, int n, int budget, int lm, int blocks) {
        if (n <= 2 || lm == -1 || budget <= books.bits[n][books.last[n]] + 11) {
            const int j = books.nearest(n, budget, available);
            if (!j) return;
            available -= books.bits[n][j];
            const int k = pulses(j);
            int v[max_bins];
            spread_out(x, n, k, blocks);
            project(x, n, k, v);
            range.uniform(books.rank(v, n, k), books.count[n][k]);
            return;
        }

        const int half = n / 2;
        const int steps = divisions(half, log_width[band] + 8 * (lm - 1), budget);
        const int before = range.used();
        const int angle = theta(range, x, half, steps, blocks > 1);
        const int spent = range.used() - before;
        budget -= spent;
        available -= spent;
        const int delta = difference(angle, half, lm - 1, blocks > 1);
        const int left = std::clamp((budget - delta) / 2, 0, budget);
        const int right = budget - left;

        // Code the more expensive half first. Only its savings past three bits may cross the split.
        const bool reverse = right > left;
        const int first = std::max(left, right);
        int second = std::min(left, right);
        const int start = available;
        const int subblocks = std::max(1, blocks / 2);
        encode(reverse ? x + half : x, half, first, lm - 1, subblocks);
        if (angle != 0 && angle != 16384) second += std::max(0, first - (start - available) - 24);
        encode(reverse ? x : x + half, half, second, lm - 1, subblocks);
    }
};

}  // namespace

void shapes(Range & range, int start, const Allocation & allocation, const Choices & c, Spectrum & spectrum,
            bool anti_collapse) {
    static const Codebooks books;
    const int capacity = range.capacity() - 8 * allocation.collapse_bit;
    int balance = allocation.balance;
    for (int i = start; i < allocation.coded; ++i) {
        const int before = range.used();
        const int share = balance / std::min(3, allocation.coded - i);
        const int budget = std::max(0, std::min({16383, capacity - before, allocation.shape[i] + share}));
        const int n = width(i) * 8;
        float * x = spectrum.data() + 8 * edge[i];
        int blocks = c.short_blocks ? 8 : 1;
        const bool split = !c.short_blocks;
        const int merge = std::max(0, c.tf[i]);
        for (int j = 0; j < merge; ++j) haar(x, n >> j, 1 << j);
        blocks >>= merge;
        for (int tf = c.tf[i]; tf < 0 && (n / blocks) % 2 == 0; ++tf) {
            haar(x, n / blocks, blocks);
            blocks *= 2;
        }
        if (blocks > 1) by_block(x, n, blocks << merge, split);
        Partition p{range, books, capacity - before - 1, i};
        p.encode(x, n, budget, 3, blocks);
        balance += allocation.shape[i] - (range.used() - before);
    }
    if (allocation.collapse_bit) range.raw(anti_collapse, 1);
}

}  // namespace irodori::audio::celt
