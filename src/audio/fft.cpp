#include "audio/fft.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace irodori::audio {

namespace {

constexpr double kPi = 3.14159265358979323846;

bool is_power_of_two(size_t n) { return n >= 2 && (n & (n - 1)) == 0; }

}  // namespace

Fft::Fft(size_t n) : n_(n) {
    if (!is_power_of_two(n)) throw std::invalid_argument("FFT size must be a power of two >= 2");
    size_t log2n = 0;
    for (size_t v = n; v > 1; v >>= 1) log2n++;
    bitrev_.resize(n);
    for (size_t i = 0; i < n; i++) {
        size_t r = 0;
        for (size_t b = 0; b < log2n; b++) r = (r << 1) | ((i >> b) & 1u);
        bitrev_[i] = r;
    }
    tw_re_.resize(n / 2);
    tw_im_.resize(n / 2);
    for (size_t k = 0; k < n / 2; k++) {
        const double angle = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
        tw_re_[k] = static_cast<float>(std::cos(angle));
        tw_im_[k] = static_cast<float>(std::sin(angle));
    }
}

void Fft::forward(float * re, float * im) const {
    for (size_t i = 0; i < n_; i++) {
        const size_t j = bitrev_[i];
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (size_t len = 2; len <= n_; len <<= 1) {
        const size_t half = len >> 1;
        const size_t step = n_ / len;
        for (size_t base = 0; base < n_; base += len) {
            for (size_t k = 0; k < half; k++) {
                const float wr = tw_re_[k * step];
                const float wi = tw_im_[k * step];
                const size_t u = base + k;
                const size_t v = u + half;
                const float tr = wr * re[v] - wi * im[v];
                const float ti = wr * im[v] + wi * re[v];
                re[v] = re[u] - tr;
                im[v] = im[u] - ti;
                re[u] += tr;
                im[u] += ti;
            }
        }
    }
}

void Fft::real_spectrum(const float * x, float * mag, float * phase) const {
    float stack_re[2048], stack_im[2048];
    std::vector<float> heap_re, heap_im;
    float * re = stack_re;
    float * im = stack_im;
    if (n_ > 2048) {
        heap_re.resize(n_);
        heap_im.resize(n_);
        re = heap_re.data();
        im = heap_im.data();
    }
    std::copy(x, x + n_, re);
    std::fill(im, im + n_, 0.0f);
    forward(re, im);
    const size_t bins = n_ / 2 + 1;
    for (size_t k = 0; k < bins; k++) {
        if (mag) mag[k] = std::hypot(re[k], im[k]);
        if (phase) phase[k] = std::atan2(im[k], re[k]);
    }
}

Mdct::Mdct(size_t n) : n_(n), m_(n / 2), q_(n / 4), fft_(n / 4) {
    if (!is_power_of_two(n) || n < 16) throw std::invalid_argument("MDCT size must be a power of two >= 16");
    tw_re_.resize(q_);
    tw_im_.resize(q_);
    for (size_t k = 0; k < q_; k++) {
        const double angle = -kPi * (static_cast<double>(k) + 0.125) / static_cast<double>(m_);
        tw_re_[k] = static_cast<float>(std::cos(angle));
        tw_im_[k] = static_cast<float>(std::sin(angle));
    }
}

void Mdct::forward(const float * z, float * out) const {
    // Fold N windowed samples into M = N/2 DCT-IV inputs u[0..M-1], then evaluate DCT-IV via Q = N/4 FFT.
    float stack_re[512], stack_im[512];
    std::vector<float> heap_re, heap_im;
    float * re = stack_re;
    float * im = stack_im;
    if (q_ > 512) {
        heap_re.resize(q_);
        heap_im.resize(q_);
        re = heap_re.data();
        im = heap_im.data();
    }
    auto u_at = [&](size_t r) -> float {
        if (r < q_) return -z[3 * q_ + r] - z[3 * q_ - 1 - r];
        const size_t j = r - q_;
        return z[j] - z[2 * q_ - 1 - j];
    };
    for (size_t p = 0; p < q_; p++) {
        const float a = u_at(2 * p);
        const float b = u_at(m_ - 1 - 2 * p);
        const float wr = tw_re_[p];
        const float wi = tw_im_[p];
        re[p] = a * wr - b * wi;
        im[p] = a * wi + b * wr;
    }
    fft_.forward(re, im);
    for (size_t q = 0; q < q_; q++) {
        const float wr = tw_re_[q];
        const float wi = tw_im_[q];
        const float yr = re[q] * wr - im[q] * wi;
        const float yi = re[q] * wi + im[q] * wr;
        out[2 * q] = 2.0f * yr;
        out[m_ - 1 - 2 * q] = -2.0f * yi;
    }
}

}  // namespace irodori::audio
