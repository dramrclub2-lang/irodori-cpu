#include "audio/aac-tables.h"

#include <cmath>
#include <vector>

namespace irodori::audio::aac {

namespace {

constexpr double kPi = 3.14159265358979323846;

// ISO/IEC 13818-7 Tables 45..53: scalefactor band offsets.
constexpr int kSwbLong48[50] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80,
    88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384,
    416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896,
    928, 1024,
};
constexpr int kSwbShort48[15] = {
    0, 4, 8, 12, 16, 20, 28, 36, 44, 56, 68, 80, 96, 112, 128,
};
constexpr int kSwbLong32[52] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56, 64, 72, 80,
    88, 96, 108, 120, 132, 144, 160, 176, 196, 216, 240, 264, 292, 320, 352, 384,
    416, 448, 480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800, 832, 864, 896,
    928, 960, 992, 1024,
};
constexpr int kSwbLong24[48] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 52, 60, 68, 76,
    84, 92, 100, 108, 116, 124, 136, 148, 160, 172, 188, 204, 220, 240, 260, 284,
    308, 336, 364, 396, 432, 468, 508, 552, 600, 652, 704, 768, 832, 896, 960, 1024,
};
constexpr int kSwbShort24[16] = {
    0, 4, 8, 12, 16, 20, 24, 28, 36, 44, 52, 64, 76, 92, 108, 128,
};
constexpr int kSwbLong16[44] = {
    0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 100, 112, 124, 136,
    148, 160, 172, 184, 196, 212, 228, 244, 260, 280, 300, 320, 344, 368, 396, 424,
    456, 492, 532, 572, 616, 664, 716, 772, 832, 896, 960, 1024,
};
constexpr int kSwbShort16[16] = {
    0, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 60, 72, 88, 108, 128,
};

constexpr RateConfig kRateConfigs[] = {
    {48000, 3, 49, 14, 40, 14, kSwbLong48, kSwbShort48},
    {44100, 4, 49, 14, 42, 14, kSwbLong48, kSwbShort48},
    {32000, 5, 51, 14, 51, 14, kSwbLong32, kSwbShort48},
    {24000, 6, 47, 15, 46, 14, kSwbLong24, kSwbShort24},
    {22050, 7, 47, 15, 46, 14, kSwbLong24, kSwbShort24},
    {16000, 8, 43, 15, 42, 14, kSwbLong16, kSwbShort16},
};

double bessel_i0(double x) {
    const double q = x * x * 0.25;
    double sum = 1.0, term = 1.0;
    for (int k = 1; term > sum * 1e-16; k++) {
        term *= q / (static_cast<double>(k) * k);
        sum += term;
    }
    return sum;
}

// ISO/IEC 13818-7 Section 15.3.2: sine and Kaiser-Bessel Derived (KBD) MDCT windows.
void build_sine_window(float * w, int n) {
    for (int i = 0; i < n; i++) {
        w[i] = static_cast<float>(std::sin(kPi / n * (i + 0.5)));
    }
}

void build_kbd_window(float * w, int n, double alpha) {
    const int half = n / 2;
    const double denom = bessel_i0(kPi * alpha);
    std::vector<double> kern(static_cast<size_t>(half + 1));
    double total = 0.0;
    for (int p = 0; p <= half; p++) {
        const double r = (static_cast<double>(p) - half * 0.5) / (half * 0.5);
        const double arg = kPi * alpha * std::sqrt(std::max(0.0, 1.0 - r * r));
        kern[static_cast<size_t>(p)] = bessel_i0(arg) / denom;
        total += kern[static_cast<size_t>(p)];
    }
    double acc = 0.0;
    for (int i = 0; i < half; i++) {
        acc += kern[static_cast<size_t>(i)];
        const float v = static_cast<float>(std::sqrt(acc / total));
        w[i] = v;
        w[n - 1 - i] = v;
    }
}

}  // namespace

const RateConfig * rate_config(int sample_rate) {
    for (const auto & cfg : kRateConfigs) {
        if (cfg.sample_rate == sample_rate) return &cfg;
    }
    return nullptr;
}

const float * long_window(int shape) {
    static const auto wins = [] {
        struct W { float v[2][2048]; };
        W w{};
        build_sine_window(w.v[kShapeSine], 2048);
        build_kbd_window(w.v[kShapeKbd], 2048, 4.0);
        return w;
    }();
    return wins.v[shape == kShapeKbd ? kShapeKbd : kShapeSine];
}

const float * short_window(int shape) {
    static const auto wins = [] {
        struct W { float v[2][256]; };
        W w{};
        build_sine_window(w.v[kShapeSine], 256);
        build_kbd_window(w.v[kShapeKbd], 256, 6.0);
        return w;
    }();
    return wins.v[shape == kShapeKbd ? kShapeKbd : kShapeSine];
}

float pow43(int q) {
    static const auto tbl = [] {
        struct T { float v[kMaxQuant + 1]; };
        T t{};
        for (int i = 0; i <= kMaxQuant; i++) t.v[i] = std::pow(static_cast<float>(i), 4.0f / 3.0f);
        return t;
    }();
    if (q >= 0 && q <= kMaxQuant) return tbl.v[q];
    return std::pow(static_cast<float>(q), 4.0f / 3.0f);
}

}  // namespace irodori::audio::aac
