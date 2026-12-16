// The checks of the codec's kernels for kernels-check: the residual units, direct and through the DFT, the upsampling by
// F(3, 2) and the single-channel conv_out, at the widths of the codec's own decoder and of the distilled ones, whose last
// blocks have 48 and 24 channels.

#include <algorithm>
#include <cstdio>
#include <tuple>

#include "kernels-check.h"
#include "kernels/spectral.h"
#include "kernels/upsample.h"

namespace irodori {

namespace {

// The bins' values stay for the run: the plain kernels read F32 weights in place.
std::vector<Packed> spectrum(const Kernels & k, const Source & w, Format format) {
    static std::vector<std::vector<std::vector<float>>> kept;
    kept.push_back(spectral::weights(w));
    const std::vector<std::vector<float>> & m = kept.back();
    std::vector<Packed> bins(spectral::kBins);
    for (int b = 0; b < spectral::kBins; b++) {
        const int64_t in = spectral::is_real(b) ? w.in : 2 * w.in;
        k.pack({DType::F32, m[(size_t) b].data(), in, w.out, 1}, format, bins[(size_t) b]);
    }
    return bins;
}

/** The alpha, inv_alpha and bias of a snake and the convolution of `c` outputs after it. */
struct Params {
    std::vector<float> alpha, inv, bias;

    Params(int64_t c, std::mt19937 & g) : alpha((size_t) c), inv((size_t) c), bias((size_t) c) {
        std::normal_distribution<float> unit(0.0f, 1.0f);
        for (size_t i = 0; i < alpha.size(); i++) {
            alpha[i] = 0.5f + std::fabs(unit(g));
            inv[i] = 1.0f / alpha[i];
            bias[i] = 0.1f * unit(g);
        }
    }
    Snake snake() const { return {alpha.data(), inv.data()}; }
};

/** Residual units of `c` channels with random weights of `type`, and what they point to. */
struct Units {
    std::vector<Weight> weights;
    std::vector<Packed> packed;
    std::vector<std::vector<Packed>> bins;
    std::vector<Params> params;
    std::vector<ResidualUnit> units;

    Units(const Kernels & k, DType type, int64_t c, const std::vector<int64_t> & dilations, bool through_dft, std::mt19937 & g) {
        const Format f = format_for(k.precision, type, "weight");
        packed.resize(2 * dilations.size());
        for (size_t i = 0; i < packed.size(); i++) {
            weights.push_back(weight(type, c, c, i % 2 ? 1 : 7, g));
            k.pack(weights.back().source, f, packed[i]);
            if (through_dft && i % 2 == 0) bins.push_back(spectrum(k, weights.back().source, f));
            params.emplace_back(c, g);
        }
        for (size_t j = 0; j < dilations.size(); j++) {
            const Params & a = params[2 * j], & b = params[2 * j + 1];
            units.push_back({a.snake(), &packed[2 * j], a.bias.data(), dilations[j], b.snake(), &packed[2 * j + 1], b.bias.data(),
                             through_dft ? bins[j].data() : nullptr});
        }
    }
};

/** Whether the first `count` units give, fused, the values of their parts run one after another. */
bool equal_to_parts(const Kernels & k, const std::vector<ResidualUnit> & units, int count, const std::vector<float> & x, int64_t t, int64_t c) {
    std::vector<float> parts = x, work(x.size()), h(x.size()), y(x.size()), fused = x;
    for (int j = 0; j < count; j++) {
        const ResidualUnit & u = units[(size_t) j];
        if (u.spectrum) {
            k.snake(parts.data(), work.data(), t, c, u.snake1.alpha, u.snake1.inv_alpha);
            k.conv1d_spectral(work.data(), t, u.spectrum, u.bias1, u.dilation, h.data());
        } else {
            k.snake_conv1d(parts.data(), t, u.snake1, work.data(), *u.conv1, u.bias1, u.dilation, h.data());
        }
        k.snake_conv1d(h.data(), t, u.snake2, h.data(), *u.conv2, u.bias2, 1, y.data());
        for (size_t i = 0; i < parts.size(); i++) parts[i] += y[i];
    }
    const float * result = k.residual_units(fused.data(), t, units.data(), count, work.data());
    return std::equal(parts.begin(), parts.end(), result);
}

}  // namespace

/**
 * The codec's residual convolutions through the DFT: the fastest kernels against the plain ones, to the bit at int8,
 * where both take the same transforms lane by lane and the same integer sums, and to their summation order's rounding
 * at f32 and bf16; both as close to the taps' own product as a rounding apart, where a wrong bin or block falls to a few
 * dB; and the residual units equal to their parts.
 */
bool check_spectral(const Kernels & fast, const Kernels & plain, Precision p) {
    std::mt19937 g(23);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    const Format f = format_for(p, DType::F32, "weight");
    const double plain_bound = f == Format::Int8 ? INFINITY : 100, direct_bound = f == Format::Int8 ? 30 : f == Format::BF16 ? 35 : 100;
    // 72 is no width of a block: 8 channels past a vector of 64 int8 values, as 24 is 8 past one of 16 floats.
    for (int64_t c : {96, 72, 48, 24}) {
        const Weight w = weight(DType::F32, c, c, 7, g);
        const std::vector<Packed> fb = spectrum(fast, w.source, f), pb = spectrum(plain, w.source, f);
        Packed direct;
        fast.pack(w.source, f, direct);
        std::vector<float> bias((size_t) c);
        for (float & v : bias) v = 0.1f * unit(g);
        for (int64_t d : {1, 3, 9}) {
            for (int64_t t : {500, 61, 7}) {
                // Smooth in time, as the codec's activations are.
                std::vector<float> x((size_t) (t * c));
                for (int64_t i = 0; i < c; i++) {
                    float s = 0;
                    for (int64_t n = 0; n < t; n++) s = x[(size_t) (n * c + i)] = 0.9f * s + unit(g);
                }
                std::vector<float> ya(x.size()), yb(x.size()), yd(x.size());
                fast.conv1d_spectral(x.data(), t, fb.data(), bias.data(), d, ya.data());
                plain.conv1d_spectral(x.data(), t, pb.data(), bias.data(), d, yb.data());
                fast.conv1d(x.data(), t, direct, bias.data(), d, yd.data());
                const double to_plain = snr(ya, yb), near = snr(ya, yd);
                const bool pass = to_plain >= plain_bound && near >= direct_bound;
                ok = ok && pass;
                std::printf("%-5s spectral %3lld ch, dilation %lld, %3lld rows %s %s from plain, %.1f dB from the taps' product\n",
                            precision_name(p), (long long) c, (long long) d, (long long) t, pass ? "ok    " : "FAILED", snr_text(to_plain).c_str(),
                            near);
            }
        }
    }
    for (int64_t c : {96, 48, 24}) {
        const Units u(fast, DType::F32, c, {1, 3, 9}, true, g);
        // 900 rows of dilation 1 are three groups of blocks, whose neighbours read across them.
        for (int64_t t : {900, 250, 7}) {
            std::vector<float> x((size_t) (t * c));
            for (float & v : x) v = unit(g);
            const bool same = equal_to_parts(fast, u.units, 3, x, t, c);
            ok = ok && same;
            std::printf("%-5s spectral 3 residual units of %lld ch, %3lld rows %s\n", precision_name(p), (long long) c, (long long) t,
                        same ? "ok     equal to their parts" : "FAILED not equal to their parts");
        }
    }
    return ok;
}

/**
 * The codec's transposed convolutions by F(3, 2): to the plain kernels' values as check_spectral holds its own, as close
 * to the taps' products as a rounding apart, and with a snake the same as on the snake of their input.
 */
bool check_upsample(const Kernels & fast, const Kernels & plain, Precision p) {
    std::mt19937 g(29);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    const Format f = format_for(p, DType::F32, "weight");
    const double plain_bound = f == Format::Int8 ? INFINITY : 100, direct_bound = f == Format::Int8 ? 30 : f == Format::BF16 ? 35 : 100;
    // Those of the distilled decoders' last three blocks, and 70 to 24, no width of a block.
    for (auto [in, out, stride] : {std::tuple<int64_t, int64_t, int64_t>{96, 48, 10}, {70, 24, 2}, {192, 96, 10}, {192, 96, 8}, {96, 48, 8},
                                   {96, 48, 2}, {48, 24, 2}}) {
        const Weight w = weight(DType::F32, in, out, 2 * stride, g);
        const std::vector<std::vector<float>> products = upsample::weights(w.source);
        std::vector<Packed> fw(upsample::kProducts), pw(upsample::kProducts);
        for (size_t m = 0; m < products.size(); m++) {
            fast.pack({DType::F32, products[m].data(), in, stride * out, 1}, f, fw[m]);
            plain.pack({DType::F32, products[m].data(), in, stride * out, 1}, f, pw[m]);
        }
        Packed direct;
        fast.pack(w.source, f, direct);
        std::vector<float> bias((size_t) out), biases, alpha((size_t) in), inv((size_t) in);
        for (float & v : bias) v = 0.1f * unit(g);
        for (int64_t j = 0; j < stride; j++) biases.insert(biases.end(), bias.begin(), bias.end());
        for (size_t i = 0; i < alpha.size(); i++) inv[i] = 1.0f / (alpha[i] = 0.5f + std::fabs(unit(g)));
        const Snake snake{alpha.data(), inv.data()};
        // 400 frames are three of a thread's groups; 1 and 2 leave a four of products without some of its frames.
        for (int64_t t : {400, 63, 2, 1}) {
            std::vector<float> x((size_t) (t * in));
            for (float & v : x) v = unit(g);
            const size_t n = (size_t) (t * stride * out);
            std::vector<float> ya(n), yb(n), yd(n), ys(n), yp(n), work(x.size());
            fast.upsample(x.data(), t, nullptr, fw.data(), biases.data(), ya.data());
            plain.upsample(x.data(), t, nullptr, pw.data(), biases.data(), yb.data());
            fast.conv_transpose(x.data(), t, direct, bias.data(), stride, yd.data());
            fast.upsample(x.data(), t, &snake, fw.data(), biases.data(), ys.data());
            fast.snake(x.data(), work.data(), t, in, snake.alpha, snake.inv_alpha);
            fast.upsample(work.data(), t, nullptr, fw.data(), biases.data(), yp.data());
            const double to_plain = snr(ya, yb), near = snr(ya, yd);
            const bool pass = to_plain >= plain_bound && near >= direct_bound && ys == yp;
            ok = ok && pass;
            std::printf("%-5s upsample %3lld to %2lld ch, stride %2lld, %3lld rows %s %s from plain, %.1f dB from the taps' product%s\n",
                        precision_name(p), (long long) in, (long long) out, (long long) stride, (long long) t, pass ? "ok    " : "FAILED",
                        snr_text(to_plain).c_str(), near, ys == yp ? "" : ", its snake differs");
        }
    }
    return ok;
}

/**
 * conv_out of each decoder, one channel of the 96, 48 or 24 before it: its product as the plain kernels', to the bit at
 * int8, and with its snake the same as on the snake of its input, which is the plain kernels' to a rounding.
 */
bool check_conv_out(const Kernels & fast, const Kernels & plain, Precision p) {
    std::mt19937 g(31);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    const Format f = format_for(p, DType::F32, "weight");
    for (int64_t c : {96, 48, 24}) {
        const Weight w = weight(DType::F32, c, 1, 7, g);
        Packed a, b;
        fast.pack(w.source, f, a);
        plain.pack(w.source, f, b);
        const Params s(c, g);
        for (int64_t t : {385, 53, 3}) {
            std::vector<float> x((size_t) (t * c)), sa(x.size()), sb(x.size()), work(x.size()), ya((size_t) t), yb(ya.size()), yp(ya.size());
            for (float & v : x) v = unit(g);
            fast.snake(x.data(), sa.data(), t, c, s.alpha.data(), s.inv.data());
            plain.snake(x.data(), sb.data(), t, c, s.alpha.data(), s.inv.data());
            fast.conv1d(sa.data(), t, a, s.bias.data(), 1, ya.data());
            plain.conv1d(sa.data(), t, b, s.bias.data(), 1, yb.data());
            fast.snake_conv1d(x.data(), t, s.snake(), work.data(), a, s.bias.data(), 1, yp.data());
            const double snakes = snr(sa, sb), to_plain = snr(ya, yb);
            const bool pass = snakes >= 100 && to_plain >= (f == Format::Int8 ? INFINITY : 100) && yp == ya;
            ok = ok && pass;
            std::printf("%-5s conv_out of %2lld ch, %3lld rows %s %s from plain, its snake %.1f dB%s\n", precision_name(p), (long long) c, (long long) t,
                        pass ? "ok    " : "FAILED", snr_text(to_plain).c_str(), snakes, yp == ya ? "" : ", not equal to its parts");
        }
    }
    return ok;
}

/** Residual units whose conv1 multiplies its taps, as those of the codec's own blk.0 do; 24 channels are half a tile of AVX-512's. */
bool check_residual_units(const Kernels & fast, Precision p, DType type) {
    std::mt19937 g(37);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    for (int64_t c : {96, 24}) {
        if (type == DType::Q8_0 && c % kQ8Block != 0) continue;
        const Units u(fast, type, c, {3, 9}, false, g);
        // The last chunk of 96 may have just one row. Its dilated taps still reach into the previous chunk.
        for (int64_t t : {250, 193, 7}) {
            std::vector<float> x((size_t) (t * c));
            for (float & v : x) v = unit(g);
            for (int count : {1, 2}) {
                const bool same = equal_to_parts(fast, u.units, count, x, t, c);
                ok = ok && same;
                std::printf("%-5s from %-4s %d residual unit%s of %lld ch, %3lld rows %s\n", precision_name(p), type_name(type), count,
                            count == 1 ? "" : "s", (long long) c, (long long) t,
                            same ? "ok     equal to their parts" : "FAILED not equal to their parts");
            }
        }
    }
    return ok;
}

}  // namespace irodori
