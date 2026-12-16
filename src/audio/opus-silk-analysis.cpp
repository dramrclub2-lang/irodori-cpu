#include "opus-silk.h"
#include "fft.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::silk {

namespace {

constexpr double pi = 3.141592653589793;

using celt::dot;

// Levinson's recursion: the predictor of the next sample, and the error's power.
double predictor(const double * r, int n, double * a) {
    double error = r[0];
    for (int i = 0; i < n; ++i) {
        double sum = r[i + 1];
        for (int j = 0; j < i; ++j) sum -= a[j] * r[i - j];
        const double k = sum / error;
        std::array<double, 32> last;
        std::copy_n(a, i, last.begin());
        for (int j = 0; j < i; ++j) a[j] = last[j] - k * last[i - 1 - j];
        a[i] = k;
        error *= 1 - k * k;
    }
    return error;
}

constexpr int window = 256, bins = window / 2 + 1;

}  // namespace

Shape find_shape(const float * center, float fineness) {
    static const Fft fft(window);
    static const auto tables = [] {
        struct {
            std::array<float, window> shape;
            std::array<std::array<float, shape_order + 1>, bins> cosines;
        } t;
        double sum = 0;
        for (int i = 0; i < window; ++i) sum += std::pow(std::sin(pi * (i + 0.5) / window), 4);
        for (int i = 0; i < window; ++i) {
            t.shape[i] = float(std::pow(std::sin(pi * (i + 0.5) / window), 2) / std::sqrt(sum));
        }
        for (int i = 0; i < bins; ++i) {
            const double both = (i == 0 || i == bins - 1 ? 1.0 : 2.0) / window;
            for (int k = 0; k <= shape_order; ++k) t.cosines[i][k] = float(std::cos(pi * i * k / (bins - 1)) * both);
        }
        return t;
    }();
    std::array<float, window> x;
    for (int i = 0; i < window; ++i) x[i] = center[i - window / 2] * tables.shape[i];
    std::array<float, bins> p;
    fft.real_spectrum(x.data(), p.data(), nullptr);
    float mean = 0;
    for (float & v : p) {
        v = std::log(v * v + 10);  // The floor is 80 dB under full scale.
        mean += v / bins;
    }
    // In a quiet bin the noise falls by half as many dB as the signal, and in a quiet subframe by most of them.
    std::array<double, shape_order + 1> r{};
    for (int i = 0; i < bins; ++i) {
        const float noise = std::exp(0.52f * p[i] + (0.83f - 0.52f) * mean - 1.3862944f * fineness);
        for (int k = 0; k <= shape_order; ++k) r[k] += noise * tables.cosines[i][k];
    }
    r[0] *= 1.0001;
    std::array<double, shape_order> a;
    Shape s;
    s.level = float(std::sqrt(predictor(r.data(), shape_order, a.data())));
    for (int k = 0; k < shape_order; ++k) s.filter[k] = float(a[k]);
    for (int k = 0; k <= order; ++k) s.correlation[k] = float(r[k]);
    return s;
}

namespace {

constexpr int reach = max_lag + 12;

// The signal less its short-term prediction, from `reach` samples before the frame to its end.
std::array<float, reach + frame> whiten(const float * x) {
    constexpr int length = past - 160 + frame + ahead;
    static const auto window = [] {
        std::array<float, length> w;
        for (int i = 0; i < length; ++i) w[i] = float(std::sin(pi * (i + 0.5) / length));
        return w;
    }();
    std::array<float, length> w;
    for (int i = 0; i < length; ++i) w[i] = x[i - past + 160] * window[i];
    std::array<double, order + 1> r;
    for (int k = 0; k <= order; ++k) r[k] = dot(w.data(), w.data() + k, length - k);
    r[0] = r[0] * 1.001 + 1;
    std::array<double, order> a;
    predictor(r.data(), order, a.data());
    std::array<float, reach + frame> out;
    std::array<float, order> f;
    double chirp = 1;
    for (int k = 0; k < order; ++k) f[order - 1 - k] = float(a[k] * (chirp *= 0.99));
    for (int i = 0; i < reach + frame; ++i) out[i] = x[i - reach] - dot(f.data(), x + i - reach - order, order);
    return out;
}

struct Pitch {
    float strength = 0;  // The correlation with the last period, 0 to 1.
    int lag = min_lag, contour = 0;
};

Pitch find_pitch(const std::array<float, reach + frame> & r) {
    // By the lag of each subframe, held at its limits past them.
    constexpr int margin = 9, lags = max_lag - min_lag + 1;
    std::array<std::array<float, lags + 2 * margin>, subframes> product, energy;
    float own = 1;
    for (int k = 0; k < subframes; ++k) {
        const float * now = r.data() + reach + k * subframe;
        own += dot(now, now, subframe);
        float e = dot(now - min_lag, now - min_lag, subframe);
        for (int i = 0; i < lags; ++i) {
            const float * then = now - min_lag - i;
            product[k][margin + i] = dot(now, then, subframe);
            energy[k][margin + i] = std::max(0.0f, e);
            e += then[-1] * then[-1] - then[subframe - 1] * then[subframe - 1];
        }
        for (auto * v : {&product[k], &energy[k]}) {
            std::fill_n(v->begin(), margin, (*v)[margin]);
            std::fill_n(v->end() - margin, margin, (*v)[margin + lags - 1]);
        }
    }
    // A multiple of the period matches as well as the period.
    static const auto bias = [] {
        std::array<float, lags> b;
        for (int i = 0; i < lags; ++i) b[i] = float(0.03 * std::log2(1 + double(i) / min_lag));
        return b;
    }();
    Pitch best;
    // The penalties are at most 0.03 log2(9) + 0.005 * 8. A lower score cannot pass the 0.4 voicing threshold.
    float highest = 0.25f;
    for (int c = 0; c < 34; ++c) {
        const float rare = 0.005f * cost(contour_index, c);
        // Compare squared correlations in blocks. Leave room for rounding at the cutoff, then score survivors in order.
        constexpr int block = 16;
        static_assert((lags - 1) % block == 0);
        for (int i = 0; i < lags - 1; i += block) {
            float p[block], e[block];
            int possible = 0;
            for (int j = 0; j < block; ++j) {
                float sum = 0, power = own;
                for (int k = 0; k < subframes; ++k) {
                    const int t = margin + contours[c][k] + i + j;
                    sum += product[k][t];
                    power += own * energy[k][t];
                }
                p[j] = sum;
                e[j] = power;
                const float limit = highest + bias[i + j] + rare - 1e-5f;
                possible |= (std::max(sum, 0.0f) * sum > limit * limit * power) << j;
            }
            for (; possible; possible &= possible - 1) {
                const int j = __builtin_ctz(possible);
                const float strength = p[j] / std::sqrt(e[j]), score = strength - bias[i + j] - rare;
                if (score > highest) {
                    highest = score;
                    best = {strength, min_lag + i + j, c};
                }
            }
        }
    }
    return best;
}

}  // namespace

bool find_pitch(const float * x, Frame & f, const std::array<float, subframes> & noise) {
    const auto r = whiten(x);
    const Pitch pitch = find_pitch(r);
    if (pitch.strength <= 0.4f) return false;
    f.lag = pitch.lag;
    f.contour = pitch.contour;
    std::array<std::array<float, 56>, subframes> bits;
    float without = 0;
    for (int k = 0; k < subframes; ++k) {
        const float * now = r.data() + reach + k * subframe, * then = now - f.lag_of(k) + 2;
        float a[5][5], b[5];
        for (int i = 0; i < 5; ++i) {
            b[i] = dot(now, then - i, subframe);
            for (int j = 0; j <= i; ++j) a[i][j] = a[j][i] = dot(then - i, then - j, subframe);
        }
        // Earlier output carries its noise into the prediction.
        const float own = dot(now, now, subframe), spoiled = subframe * noise[k] * noise[k] / 12;
        for (int i = 0; i < 5; ++i) a[i][i] += spoiled;
        without += 0.5f * subframe * std::log2(own + spoiled);
        for (int t = 0; t < 56; ++t) {
            float error = own + spoiled;
            for (int i = 0; i < 5; ++i) {
                const float v = taps[t][i] / 128.0f;
                error -= 2 * v * b[i];
                for (int j = 0; j < 5; ++j) error += v * a[i][j] * taps[t][j] / 128.0f;
            }
            bits[k][t] = 0.5f * subframe * std::log2(std::max(error, spoiled));
        }
    }
    float least = 1e30f;
    for (int p = 0; p < 3; ++p) {
        float sum = cost(periodicity, p);
        std::array<int, subframes> chosen;
        for (int k = 0; k < subframes; ++k) {
            float low = 1e30f;
            for (int t = 0; t < count_taps[p]; ++t) {
                const float c = bits[k][first_taps[p] + t] + cost(taps_index + first_taps[p], t);
                if (c < low) {
                    low = c;
                    chosen[k] = t;
                }
            }
            sum += low;
        }
        if (sum < least) {
            least = sum;
            f.periodicity = p;
            f.taps = chosen;
        }
    }
    return without - least - cost(lag_high, (f.lag - min_lag) >> 3) - 3 - cost(contour_index, f.contour) - 1 > 0;
}

namespace {

// The signal without what the pitch filters predict, from `order` samples before each subframe.
using Segments = std::array<std::array<float, order + subframe>, subframes>;

Segments unpitched(const float * x, const Frame & f) {
    Segments s;
    for (int k = 0; k < subframes; ++k) {
        const float * now = x + k * subframe - order;
        std::copy_n(now, order + subframe, s[k].begin());
        if (!f.voiced) continue;
        const float * then = now - f.lag_of(k) + 2;
        for (int j = 0; j < 5; ++j) {
            const float tap = f.taps_of(k)[j] / 128.0f;
            for (int i = 0; i < order + subframe; ++i) s[k][i] -= tap * then[i - j];
        }
    }
    return s;
}

using Matrix = std::array<std::array<double, order + 1>, order + 1>;

// Solves for the predictor that leaves the least energy, with white noise of this share of the signal added.
bool solve(const Matrix & m, double noise, double * a) {
    double l[order][order], y[order];
    for (int i = 0; i < order; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = m[i + 1][j + 1] + (i == j ? noise * m[0][0] : 0);
            for (int k = 0; k < j; ++k) sum -= l[i][k] * l[j][k];
            if (i == j) {
                if (sum <= 0) return false;
                l[i][i] = std::sqrt(sum);
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
        double sum = m[i + 1][0];
        for (int k = 0; k < i; ++k) sum -= l[i][k] * y[k];
        y[i] = sum / l[i][i];
    }
    for (int i = order - 1; i >= 0; --i) {
        double sum = y[i];
        for (int k = i + 1; k < order; ++k) sum -= l[k][i] * a[k];
        a[i] = sum / l[i][i];
    }
    return true;
}

// Whether the filter is far enough from ringing on its own. Near the power gain of 10000 that a decoder allows, the
// roundings of libopus's and ffmpeg's came apart by as much as 13 dB under a voiced closure (2026-12-16).
bool steady(const Filter & f) {
    constexpr double most_gain = 2000;
    std::array<double, order> a;
    std::copy(f.begin(), f.end(), a.begin());
    double inverse = 1;
    for (int k = order - 1; k >= 0; --k) {
        const double rc = a[k], left = 1 - rc * rc;
        if ((inverse *= left) < 1 / most_gain) return false;
        const auto last = a;
        for (int j = 0; j < k; ++j) a[j] = (last[j] + rc * last[k - 1 - j]) / left;
    }
    return true;
}

double energy_after(const Matrix & m, const Filter & f) {
    double v[order + 1] = {1}, sum = 0;
    for (int i = 0; i < order; ++i) v[i + 1] = -f[i];
    for (int i = 0; i <= order; ++i) {
        double row = 0;
        for (int j = 0; j <= order; ++j) row += m[i][j] * v[j];
        sum += row * v[i];
    }
    return sum;
}

}  // namespace

void find_envelope(const float * x, const std::array<Shape, subframes> & shapes, const Lsf * before, Frame & f) {
    const Segments segments = unpitched(x, f);
    // Each half's correlations in squared steps, with a tenth of the noise that earlier output carries.
    std::array<Matrix, 2> halves{};
    for (int k = 0; k < subframes; ++k) {
        const double scale = 1.0 / (shapes[k].level * shapes[k].level);
        const float * s = segments[k].data() + order;
        const double noise = 0.1 * subframe / 12 * scale;
        for (int i = 0; i <= order; ++i) {
            for (int j = 0; j <= i; ++j) {
                const double v = scale * dot(s - i, s - j, subframe) + noise * shapes[k].correlation[i - j];
                halves[k / 2][i][j] += v;
                if (i != j) halves[k / 2][j][i] += v;
            }
        }
    }
    Matrix both = halves[0];
    for (int i = 0; i <= order; ++i) for (int j = 0; j <= order; ++j) both[i][j] += halves[1][i][j];

    const auto bits = [&](const Matrix & m, const Filter & a) {
        const double samples = 2 * subframe;
        return 0.5 * samples * std::log2(0.1 + energy_after(m, a) / samples);
    };
    // No quantized filter for the first half can beat the unrestricted least-squares fit.
    double floor = 0.5 * (2 * subframe) * std::log2(0.1);
    double optimal[order];
    if (solve(halves[0], 0, optimal)) {
        double error = halves[0][0][0];
        for (int i = 0; i < order; ++i) error -= optimal[i] * halves[0][i + 1][0];
        if (error > 0) floor = subframe * std::log2(0.1 + error / (2 * subframe)) - 1e-5;
    }
    double previous = 1e30;
    if (before) {
        const Filter a = to_filter(*before);
        if (steady(a)) previous = bits(halves[0], a);
    }
    double least = 1e30;
    for (const Matrix * m : {&both, &halves[1]}) {
        if (m == &halves[1] && !before) break;
        for (double noise : {1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1}) {
            double a[order];
            Lsf wanted;
            if (!solve(*m, noise, a) || !to_lsf(a, wanted)) continue;
            bool found = false;
            std::array<Envelope, 3> choices;
            const int n = nearest(wanted, f.voiced, choices.data(), int(choices.size()));
            for (int i = 0; i < n; ++i) {
                const Filter second = to_filter(choices[i].lsf);
                if (!steady(second)) continue;
                found = true;
                const double after = bits(halves[1], second) + choices[i].bits;
                if (after + floor >= least) continue;
                for (int blend = before ? 0 : 4; blend <= 4; ++blend) {
                    const float rate = cost(interpolation, blend);
                    if (after + floor + rate >= least) continue;
                    const bool between = blend > 0 && blend < 4;
                    const Filter first = between ? to_filter(blended(*before, choices[i].lsf, blend)) : second;
                    const double sum = after + (blend ? bits(halves[0], first) : previous) + rate;
                    if (sum < least && (!between || steady(first))) {
                        least = sum;
                        f.envelope = choices[i];
                        f.blend = blend;
                    }
                }
            }
            if (found) break;
        }
    }
    if (least == 1e30) {
        Lsf flat;
        for (int k = 0; k < order; ++k) flat[k] = 32768 * (k + 1) / (order + 1);
        nearest(flat, f.voiced, &f.envelope, 1);
        f.blend = 4;
    }
}

}  // namespace irodori::audio::silk
