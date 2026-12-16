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

    static Complex product(Complex a, Complex b) {
        return {a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real()};
    }

    template<int n>
    void fft(const Complex * input, Complex * output) const {
        constexpr int stride = length / n;
        if constexpr (n == 5) {
            for (int i = 0; i < 5; ++i) {
                Complex sum = input[0];
                for (int j = 1; j < 5; ++j) sum += product(input[j * stride], roots_[i * j % 5 * stride]);
                output[i] = sum;
            }
        } else if constexpr (n == 15) {
            for (int j = 0; j < 3; ++j) fft<5>(input + j * stride, output + j * 5);
            for (int k = 0; k < 5; ++k) {
                const Complex a = output[k], b = output[k + 5], c = output[k + 10];
                for (int i = k; i < 15; i += 5) {
                    output[i] = a + product(b, roots_[i * stride]) + product(c, roots_[2 * i % 15 * stride]);
                }
            }
        } else {
            static_assert(n % 2 == 0);
            constexpr int half = n / 2;
            fft<half>(input, output);
            fft<half>(input + stride, output + half);
            for (int k = 0; k < half; ++k) {
                const Complex t = product(output[half + k], roots_[k * stride]);
                output[half + k] = output[k] - t;
                output[k] += t;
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
        double folded[N];
        constexpr int half = overlap / 2;
        for (int i = 0; i < half; ++i) {
            folded[N - half + i] = x[i] * window_[i] - x[overlap - 1 - i] * window_[overlap - 1 - i];
            folded[i] = -x[N + half - 1 - i] * window_[half + i] - x[N + half + i] * window_[half - 1 - i];
        }
        for (int i = overlap; i < N; ++i) folded[N + half - 1 - i] = -x[i];
        // Even bins pair with the odd bins in reverse order in a half-length complex transform.
        Complex in[length], out[length];
        for (int i = 0; i < length; ++i) {
            in[i] = product({folded[2 * i], -folded[N - 1 - 2 * i]}, rotation_[i]);
        }
        fft<length>(in, out);
        for (int i = 0; i < length; ++i) {
            const Complex pair = product(out[i], rotation_[i]) * (32768.0 / length);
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
