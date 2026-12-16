#include "opus-celt.h"

#include <algorithm>
#include <cmath>
#include <complex>

namespace irodori::audio::celt {

namespace {

constexpr double pi = 3.141592653589793;
using Complex = std::complex<double>;

template<int N>
class Transform {
    static constexpr int length = N / 2;
    std::array<Complex, length> roots_, rotation_;
    std::array<double, overlap> window_;

    void fft(const Complex * input, Complex * output, int stride) const {
        const int n = length / stride;
        if (n == 1) {
            *output = *input;
            return;
        }
        const int radix = n % 2 == 0 ? 2 : n % 3 == 0 ? 3 : 5;
        const int part = n / radix;
        for (int j = 0; j < radix; ++j) fft(input + j * stride, output + j * part, stride * radix);
        for (int k = 0; k < part; ++k) {
            if (radix == 2) {
                const Complex t = output[part + k] * roots_[k * stride];
                output[part + k] = output[k] - t;
                output[k] += t;
            } else {
                Complex sums[5];
                for (int i = 0; i < radix; ++i) {
                    sums[i] = output[k];
                    for (int j = 1; j < radix; ++j) {
                        sums[i] += output[k + j * part] * roots_[((k + i * part) * j % n) * stride];
                    }
                }
                for (int i = 0; i < radix; ++i) output[k + i * part] = sums[i];
            }
        }
    }

public:
    Transform() {
        for (int i = 0; i < length; ++i) {
            roots_[i] = std::polar(1.0, 2 * pi * i / length);
            rotation_[i] = std::polar(1.0, pi * (i + 0.125) / N);
        }
        for (int i = 0; i < overlap; ++i) {
            const double sine = std::sin(pi * (i + 0.5) / (2 * overlap));
            window_[i] = std::sin(pi / 2 * sine * sine);
        }
    }

    void run(const float * x, float * spectrum) const {
        // Fold the nonzero part of the 2N window onto a DCT-IV. The first sample is at (N-120)/2.
        double folded[N] = {};
        for (int i = 0; i < N + overlap; ++i) {
            double value = x[i];
            if (i < overlap) value *= window_[i];
            if (i >= N) value *= window_[N + overlap - 1 - i];
            const int t = i + N - overlap / 2;
            if (t < N) folded[t] += value;
            else if (t < 2 * N) folded[2 * N - 1 - t] -= value;
            else folded[t - 2 * N] -= value;
        }
        // Even bins pair with the odd bins in reverse order in a half-length complex transform.
        Complex in[length], out[length];
        for (int i = 0; i < length; ++i) {
            in[i] = Complex(folded[2 * i], -folded[N - 1 - 2 * i]) * rotation_[i];
        }
        fft(in, out, 1);
        for (int i = 0; i < length; ++i) {
            const Complex pair = out[i] * rotation_[i] * (32768.0 / length);
            spectrum[2 * i] = float(pair.real());
            spectrum[N - 1 - 2 * i] = float(pair.imag());
        }
    }
};

}  // namespace

double power(const float * x, int n) {
    double sum = 0;
    for (int i = 0; i < n; ++i) sum += double(x[i]) * x[i];
    return sum;
}

Spectrum mdct(const float * x, bool short_blocks) {
    Spectrum result{};
    if (short_blocks) {
        static const Transform<overlap> transform;
        for (int t = 0; t < 8; ++t) {
            float block[overlap];
            transform.run(x + t * overlap, block);
            for (int i = 0; i < edge[bands]; ++i) result[8 * i + t] = block[i];
        }
    } else {
        static const Transform<frame> transform;
        transform.run(x, result.data());
    }
    return result;
}

Energies log_energy(const Spectrum & spectrum) {
    Energies result;
    for (int i = 0; i < bands; ++i) {
        const double sum = power(spectrum.data() + 8 * edge[i], 8 * width(i));
        result[i] = float(0.5 * std::log2(std::max(sum, 1e-10)) - mean_energy[i] / 16.0);
    }
    return result;
}

void normalize(Spectrum & spectrum) {
    for (int i = 0; i < bands; ++i) {
        float * x = spectrum.data() + 8 * edge[i];
        const float scale = float(1 / std::sqrt(1e-20 + power(x, 8 * width(i))));
        for (int j = 0; j < 8 * width(i); ++j) x[j] *= scale;
    }
}

}  // namespace irodori::audio::celt
