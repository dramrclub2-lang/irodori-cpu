#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace irodori::audio {

/**
 * |re + i im|, as glibc's hypotf computes it, in double precision. hypotf itself got a new symbol version in glibc 2.35
 * on aarch64, which the Linux arm64 release, built for glibc 2.34, must not need.
 */
inline float magnitude(float re, float im) { return (float) std::sqrt((double) re * re + (double) im * im); }

// Power-of-two forward complex FFT (sign -1 in exponent, unnormalized).
class Fft {
public:
    explicit Fft(size_t n);

    size_t size() const { return n_; }

    // In-place complex FFT: re and im each have size n_.
    void forward(float * re, float * im) const;

    // Real-input power spectrum and phase (first n_/2 + 1 bins) using a packed N/2 complex FFT.
    // Either power or phase may be nullptr.
    void real_spectrum(const float * x, float * mag, float * phase) const;

private:
    size_t n_ = 0;
    std::vector<size_t> bitrev_;
    std::vector<float> tw_re_;
    std::vector<float> tw_im_;
};

// Forward MDCT matching ISO/IEC 13818-7 (AAC):
//   X[k] = 2 * sum_{n=0}^{N-1} z[n] * cos((2*pi/N) * (n + N/4 + 1/2) * (k + 1/2)), k = 0..N/2-1.
// Computed via an N/4-point complex FFT. N must be a power of two >= 16.
class Mdct {
public:
    explicit Mdct(size_t n);

    size_t size() const { return n_; }

    // z has n_ samples (already windowed); out receives n_/2 spectral coefficients.
    void forward(const float * z, float * out) const;

private:
    size_t n_ = 0;
    size_t m_ = 0;  // n_ / 2
    size_t q_ = 0;  // n_ / 4
    Fft fft_;
    std::vector<float> tw_re_;
    std::vector<float> tw_im_;
};

}  // namespace irodori::audio
