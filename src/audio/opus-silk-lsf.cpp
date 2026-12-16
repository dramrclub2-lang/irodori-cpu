#include "opus-silk.h"

#include <algorithm>
#include <cmath>

// The spectral envelope: prediction filters and line spectral frequencies (RFC 6716, 4.2.7.5). What the decoder
// computes in integers is computed here with the same roundings, as its filter reacts to them.
namespace irodori::audio::silk {

namespace {

using Weights = std::array<int, order>;

const std::array<Weights, 32> & weights() {
    static const auto all = [] {
        std::array<Weights, 32> w;
        for (int c = 0; c < 32; ++c) {
            for (int k = 0; k < order; ++k) {
                const int below = k ? envelopes[c][k - 1] : 0, above = k + 1 < order ? envelopes[c][k + 1] : 256;
                const int here = envelopes[c][k];
                const uint32_t square = uint32_t(1024 / (here - below) + 1024 / (above - here)) << 16;
                const int i = 32 - __builtin_clz(square), f = (square >> (i - 8)) & 127;
                const int y = (i & 1 ? 32768 : 46214) >> ((32 - i) >> 1);
                w[c][k] = y + ((213 * f * y) >> 16);
            }
        }
        return w;
    }();
    return all;
}

void stabilize(Lsf & lsf) {
    for (int round = 0; round < 20; ++round) {
        int at = 0, least = lsf[0] - spacing[0];
        for (int i = 1; i <= order; ++i) {
            const int room = (i < order ? lsf[i] : 32768) - lsf[i - 1] - spacing[i];
            if (room < least) {
                least = room;
                at = i;
            }
        }
        if (least >= 0) return;
        if (at == 0) {
            lsf[0] = spacing[0];
        } else if (at == order) {
            lsf[order - 1] = 32768 - spacing[order];
        } else {
            int low = spacing[at] >> 1, high = 32768 - (spacing[at] >> 1);
            for (int k = 0; k < at; ++k) low += spacing[k];
            for (int k = at + 1; k <= order; ++k) high -= spacing[k];
            const int center = std::clamp((lsf[at - 1] + lsf[at] + 1) >> 1, low, high);
            lsf[at - 1] = center - (spacing[at] >> 1);
            lsf[at] = lsf[at - 1] + spacing[at];
        }
    }
    std::sort(lsf.begin(), lsf.end());
    for (int k = 0; k < order; ++k) lsf[k] = std::max(lsf[k], (k ? lsf[k - 1] : 0) + spacing[k]);
    for (int k = order - 1; k >= 0; --k) {
        lsf[k] = std::min(lsf[k], (k + 1 < order ? lsf[k + 1] : 32768) - spacing[k + 1]);
    }
}

int step(int index) { return (((index * 1024) - (index > 0 ? 102 : index < 0 ? -102 : 0)) * 9830) >> 16; }

int weight_of(int envelope, int k) { return prediction[(prediction_choice[envelope] >> k) & 1][k]; }

Lsf decode(int envelope, const std::array<int, order> & residual) {
    Lsf lsf;
    int above = 0;
    for (int k = order - 1; k >= 0; --k) {
        above = (k + 1 < order ? (above * weight_of(envelope, k)) >> 8 : 0) + step(residual[k]);
        lsf[k] = std::clamp((envelopes[envelope][k] << 7) + (above * 16384) / weights()[envelope][k], 0, 32767);
    }
    stabilize(lsf);
    return lsf;
}

void widen(std::array<int64_t, order> & a, int64_t chirp) {
    int64_t power = chirp;
    for (auto & v : a) {
        v = (v * power) >> 16;
        power = (chirp * power + 32768) >> 16;
    }
}

bool stable(const std::array<int64_t, order> & q17) {
    std::array<int64_t, order> a;
    int64_t sum = 0;
    for (int n = 0; n < order; ++n) {
        a[n] = (q17[n] + 16) >> 5;
        sum += a[n];
        a[n] *= 4096;
    }
    if (sum > 4096) return false;
    int64_t inverse = int64_t{1} << 30;
    for (int k = order - 1; k >= 0; --k) {
        if (std::abs(a[k]) > 16773022) return false;
        const int64_t rc = -a[k] * 128, div = (int64_t{1} << 30) - ((rc * rc) >> 32);
        inverse = ((inverse * div) >> 32) << 2;
        if (inverse < 107374) return false;
        if (!k) break;
        const int b1 = 32 - __builtin_clz(uint32_t(div)), b2 = b1 - 16;
        const int64_t q = ((int64_t{1} << 29) - 1) / (div >> (b2 + 1));
        const int64_t error = (int64_t{1} << 29) - (((div << (15 - b2)) * q) >> 16);
        const int64_t g = (q << 16) + ((error * q) >> 13);
        std::array<int64_t, order> next;
        for (int n = 0; n < k; ++n) {
            const int64_t v = a[n] - ((a[k - n - 1] * rc + (int64_t{1} << 30)) >> 31);
            next[n] = (v * g + (int64_t{1} << (b1 - 1))) >> b1;
        }
        std::copy_n(next.begin(), k, a.begin());
    }
    return true;
}

}  // namespace

Filter to_filter(const Lsf & lsf) {
    std::array<int64_t, order> c;
    for (int k = 0; k < order; ++k) {
        const int i = lsf[k] >> 8, f = lsf[k] & 255;
        c[cosine_order[k]] = (cosine[i] * 256 + (cosine[i + 1] - cosine[i]) * f + 4) >> 3;
    }
    constexpr int half = order / 2;
    int64_t poly[2][half + 2] = {};
    for (int s = 0; s < 2; ++s) {
        int64_t * p = poly[s];
        p[0] = 65536;
        p[1] = -c[s];
        for (int k = 1; k < half; ++k) {
            int64_t last[half + 2];
            std::copy_n(p, half + 2, last);
            last[k + 1] = last[k - 1];
            for (int j = 1; j <= k + 1; ++j) {
                p[j] = last[j] + (j > 1 ? last[j - 2] : 0) - ((c[2 * k + s] * last[j - 1] + 32768) >> 16);
            }
        }
    }
    std::array<int64_t, order> a;
    for (int k = 0; k < half; ++k) {
        const int64_t sum = poly[0][k + 1] + poly[0][k], difference = poly[1][k + 1] - poly[1][k];
        a[k] = -difference - sum;
        a[order - 1 - k] = difference - sum;
    }
    for (int round = 0;; ++round) {
        int at = 0;
        for (int k = 1; k < order; ++k) if (std::abs(a[k]) > std::abs(a[at])) at = k;
        const int64_t largest = std::min<int64_t>((std::abs(a[at]) + 16) >> 5, 163838);
        if (largest <= 32767) break;
        if (round == 10) {
            for (auto & v : a) v = std::clamp<int64_t>((v + 16) >> 5, -32768, 32767) * 32;
            break;
        }
        widen(a, 65470 - ((largest - 32767) << 14) / ((largest * (at + 1)) >> 2));
    }
    for (int i = 0; i < 16 && !stable(a); ++i) widen(a, 65536 - (2 << i));
    Filter result;
    for (int k = 0; k < order; ++k) result[k] = float((a[k] + 16) >> 5) / 4096;
    return result;
}

Lsf blended(const Lsf & before, const Lsf & now, int quarters) {
    Lsf lsf;
    for (int k = 0; k < order; ++k) lsf[k] = before[k] + ((quarters * (now[k] - before[k])) >> 2);
    return lsf;
}

bool to_lsf(const double * filter, Lsf & lsf) {
    constexpr int half = order / 2, grid = 512;
    static const auto cosines = [] {
        std::array<double, grid + 1> x;
        for (int i = 0; i <= grid; ++i) x[i] = std::cos(3.141592653589793 * i / grid);
        return x;
    }();
    std::array<double, order> a;
    std::copy_n(filter, order, a.begin());
    for (int round = 0; round < 12; ++round) {
        // The symmetric and the antisymmetric polynomial without their roots at pi and 0, by cosines.
        double poly[2][half + 1];
        poly[0][0] = poly[1][0] = 1;
        for (int k = 1; k <= half; ++k) {
            poly[0][k] = -a[k - 1] - a[order - k] - poly[0][k - 1];
            poly[1][k] = -a[k - 1] + a[order - k] + poly[1][k - 1];
        }
        const auto value = [&](int s, double x) {
            double b1 = 0, b2 = 0;
            for (int k = 0; k < half; ++k) {
                const double b = 2 * x * b1 - b2 + poly[s][k];
                b2 = b1;
                b1 = b;
            }
            return x * b1 - b2 + 0.5 * poly[s][half];
        };
        // Bracket the roots in order, then bisect them together. When two share a cell, separate them first.
        double high[order], low[order];
        bool positive[order];
        int cell[order];
        int found = 0;
        double from = 1, last = value(0, 1);
        for (int i = 1; i <= grid && found < order;) {
            const int s = found & 1;
            const double now = value(s, cosines[i]);
            if ((last > 0) == (now > 0)) {
                from = cosines[i++];
                last = now;
                continue;
            }
            high[found] = from;
            low[found] = cosines[i];
            positive[found] = last > 0;
            cell[found++] = i;
            last = value(1 - s, from);
            if ((last > 0) != (value(1 - s, cosines[i]) > 0)) {
                double h = from, l = cosines[i];
                for (int j = 0; j < 16; ++j) {
                    const double middle = 0.5 * (h + l);
                    ((value(s, middle) > 0) == positive[found - 1] ? h : l) = middle;
                }
                from = l;
                last = value(1 - s, from);
            }
        }
        if (found == order) {
            for (int j = 0; j < 16; ++j) {
                for (int k = 0; k < order; ++k) {
                    const double middle = 0.5 * (high[k] + low[k]);
                    const bool left = (value(k & 1, middle) > 0) == positive[k];
                    high[k] = left ? middle : high[k];
                    low[k] = left ? low[k] : middle;
                }
            }
            for (int k = 0; k < order; ++k) {
                // The decoder's cosine is linear between its table's entries.
                const double x = 4096 * low[k];
                int at = (cell[k] - 1) / (grid / 128);
                while (at && cosine[at] < x) --at;
                while (at < 127 && cosine[at + 1] > x) ++at;
                lsf[k] = std::clamp(int(256 * (at + (cosine[at] - x) / (cosine[at] - cosine[at + 1])) + 0.5), 0, 32767);
            }
            return true;
        }
        double chirp = 1 - 0.002 * (1 << std::min(round, 7)), power = chirp;
        for (double & v : a) {
            v *= power;
            power *= chirp;
        }
    }
    return false;
}

int nearest(const Lsf & lsf, bool voiced, Envelope * out, int n) {
    constexpr float rate = 5;  // A bit's worth in errors.
    // Errors count as the frequencies lie close together, where they change the spectrum most.
    std::array<float, order> importance;
    for (int k = 0; k < order; ++k) {
        const int below = lsf[k] - (k ? lsf[k - 1] : 0), above = (k + 1 < order ? lsf[k + 1] : 32768) - lsf[k];
        importance[k] = 1.0f / std::max(below, 3) + 1.0f / std::max(above, 3);
    }
    struct Path {
        float score;
        int above;
        std::array<int, order> residual;
    };
    static const auto index_cost = [] {
        std::array<std::array<float, 21>, 8> c;
        for (int p = 0; p < 8; ++p) {
            for (int v = -10; v <= 10; ++v) {
                const int inner = std::clamp(v, -4, 4);
                c[p][v + 10] = cost(residual_index[p], inner + 4);
                if (std::abs(v) >= 4) c[p][v + 10] += cost(residual_more, std::abs(v) - 4);
            }
        }
        return c;
    }();
    std::array<std::pair<float, int>, 32> first;
    for (int c = 0; c < 32; ++c) {
        float error = 0;
        for (int k = 0; k < order; ++k) {
            const float d = float(lsf[k] - (envelopes[c][k] << 7));
            error += importance[k] * d * d;
        }
        first[c] = {error, c};
    }
    std::sort(first.begin(), first.end());
    std::array<std::pair<float, Envelope>, 8> results;
    constexpr int tried = int(results.size());
    for (int t = 0; t < tried; ++t) {
        const int c = first[t].second;
        constexpr int wide = 4;
        Path paths[2][3 * wide];
        paths[0][0] = {rate * cost(envelope_index[voiced], c), 0, {}};
        int count = 1, side = 0;
        for (int k = order - 1; k >= 0; --k) {
            const float target = float(lsf[k] - (envelopes[c][k] << 7));
            const float scale = 16384.0f / weights()[c][k];
            int next = 0;
            for (int p = 0; p < count; ++p) {
                const Path & from = paths[side][p];
                const int base = k + 1 < order ? (from.above * weight_of(c, k)) >> 8 : 0;
                const int middle = int(std::lround((target / scale - base) / 153.6f));
                for (int d = -1; d <= 1; ++d) {
                    const int index = std::clamp(middle + d, -10, 10);
                    if (index != middle + d && d) continue;
                    Path & to = paths[1 - side][next++];
                    to = from;
                    to.above = base + step(index);
                    const float error = target - to.above * scale;
                    to.score += importance[k] * error * error + rate * index_cost[residual_choice[c][k]][index + 10];
                    to.residual[k] = index;
                }
            }
            side = 1 - side;
            count = std::min(next, wide);
            std::partial_sort(paths[side], paths[side] + count, paths[side] + next,
                              [](const Path & a, const Path & b) { return a.score < b.score; });
        }
        const Path & best = paths[side][0];
        Envelope e;
        e.index = c;
        e.residual = best.residual;
        e.bits = cost(envelope_index[voiced], c);
        for (int k = 0; k < order; ++k) e.bits += index_cost[residual_choice[c][k]][best.residual[k] + 10];
        results[t] = {best.score, e};
    }
    n = std::min(n, tried);
    std::partial_sort(results.begin(), results.begin() + n, results.end(),
                      [](const auto & a, const auto & b) { return a.first < b.first; });
    for (int i = 0; i < n; ++i) {
        out[i] = results[i].second;
        out[i].lsf = decode(out[i].index, out[i].residual);
    }
    return n;
}

}  // namespace irodori::audio::silk
