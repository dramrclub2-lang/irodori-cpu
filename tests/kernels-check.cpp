// Checks every set of kernels this CPU runs against the plain ones, at every precision and from every weight type:
// random weights and inputs through a linear layer, a dilated convolution and a transposed one. int8 must agree to the
// bit, since both add the same integer sums in the same order; float32, half and BF16 only to their summation order's
// rounding, since the plain kernels sum in another order. The codec's residual units, which the fastest kernels fuse,
// must give their parts' values to the bit in the same set. Attention runs in float32 at every precision.
//
// usage: kernels-check

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "kernels.h"
#include "kernels/spectral.h"
#include "kernels/upsample.h"
#include "numeric.h"

using namespace irodori;

namespace {

double snr(const std::vector<float> & a, const std::vector<float> & b) {
    double signal = 0, noise = 0;
    for (size_t i = 0; i < a.size(); i++) {
        signal += (double) b[i] * b[i];
        noise += (double) (a[i] - b[i]) * (a[i] - b[i]);
    }
    return noise == 0 ? INFINITY : 10 * std::log10(signal / noise);
}

/** A weight of `type` with values of about unit size, ne = [in, out, k], and the storage that holds it. */
struct Weight {
    std::vector<float> f32;
    std::vector<uint16_t> f16;
    std::vector<Q8Block> q8;
    Source source;
};

Weight weight(DType type, int64_t in, int64_t out, int64_t k, std::mt19937 & g) {
    std::normal_distribution<float> d(0.0f, 1.0f / std::sqrt((float) (in * k)));
    Weight w;
    w.f32.resize((size_t) (in * out * k));
    for (float & v : w.f32) v = d(g);
    w.source = {type, w.f32.data(), in, out, k};
    if (type == DType::F16) {
        for (float v : w.f32) w.f16.push_back(f16_bits(v));
        w.source.data = w.f16.data();
    } else if (type == DType::Q8_0) {
        for (size_t at = 0; at < w.f32.size(); at += kQ8Block) {
            Q8Block b;
            const float scale = quantize(&w.f32[at], kQ8Block, b.q);
            b.d = f16_bits(scale);
            w.q8.push_back(b);
        }
        w.source.data = w.q8.data();
    }
    return w;
}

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
    for (int64_t c : {96, 48}) {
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
                            precision_name(p), (long long) c, (long long) d, (long long) t, pass ? "ok    " : "FAILED",
                            std::isinf(to_plain) ? "equal" : (std::to_string(to_plain) + " dB").c_str(), near);
            }
        }
    }
    const int64_t c = 96;
    std::vector<Weight> ws;
    std::vector<Packed> packed(6);
    std::vector<std::vector<Packed>> bins;
    std::vector<std::vector<float>> params;
    for (int i = 0; i < 6; i++) {
        ws.push_back(weight(DType::F32, c, c, i % 2 ? 1 : 7, g));
        fast.pack(ws.back().source, f, packed[(size_t) i]);
        if (i % 2 == 0) bins.push_back(spectrum(fast, ws.back().source, f));
        std::vector<float> alpha((size_t) c), inv((size_t) c), bias((size_t) c);
        for (int64_t k = 0; k < c; k++) {
            alpha[(size_t) k] = 0.5f + std::fabs(unit(g));
            inv[(size_t) k] = 1.0f / alpha[(size_t) k];
            bias[(size_t) k] = 0.1f * unit(g);
        }
        params.push_back(alpha);
        params.push_back(inv);
        params.push_back(bias);
    }
    auto snake_of = [&](int i) { return Snake{params[(size_t) (3 * i)].data(), params[(size_t) (3 * i + 1)].data()}; };
    auto bias_of = [&](int i) { return params[(size_t) (3 * i + 2)].data(); };
    ResidualUnit units[3];
    for (int j = 0, d = 1; j < 3; j++, d *= 3) {
        units[j] = {snake_of(2 * j), &packed[(size_t) (2 * j)], bias_of(2 * j), d, snake_of(2 * j + 1),
                    &packed[(size_t) (2 * j + 1)], bias_of(2 * j + 1), bins[(size_t) j].data()};
    }
    // 900 rows of dilation 1 are three groups of blocks, whose neighbours read across them.
    for (int t : {900, 250, 7}) {
        std::vector<float> x((size_t) (t * c));
        for (float & v : x) v = unit(g);
        std::vector<float> parts = x, work(x.size()), h(x.size()), y(x.size()), fused = x;
        for (const ResidualUnit & u : units) {
            fast.snake(parts.data(), work.data(), t, c, u.snake1.alpha, u.snake1.inv_alpha);
            fast.conv1d_spectral(work.data(), t, u.spectrum, u.bias1, u.dilation, h.data());
            fast.snake_conv1d(h.data(), t, u.snake2, h.data(), *u.conv2, u.bias2, 1, y.data());
            for (size_t i = 0; i < parts.size(); i++) parts[i] += y[i];
        }
        const float * result = fast.residual_units(fused.data(), t, units, 3, work.data());
        const bool same = std::equal(parts.begin(), parts.end(), result);
        ok = ok && same;
        std::printf("%-5s spectral 3 residual units, %3d rows %s\n", precision_name(p), t,
                    same ? "ok     equal to their parts" : "FAILED not equal to their parts");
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
    for (auto [in, out, stride] : {std::tuple<int64_t, int64_t, int64_t>{96, 48, 10}, {70, 24, 2}}) {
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
            std::printf("%-5s upsample %2lld to %2lld ch, stride %2lld, %3lld rows %s %s from plain, %.1f dB from the taps' product%s\n",
                        precision_name(p), (long long) in, (long long) out, (long long) stride, (long long) t, pass ? "ok    " : "FAILED",
                        std::isinf(to_plain) ? "equal" : (std::to_string(to_plain) + " dB").c_str(), near, ys == yp ? "" : ", its snake differs");
        }
    }
    return ok;
}

bool check_dit_ops(const Kernels & fast, const Kernels & plain) {
    std::mt19937 g(19);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    bool ok = true;
    // Include non-multiple-of-16 dimensions to exercise masked tails alongside DiT's 1280 and 64.
    for (int64_t dim : {1280, 70, 18}) {
        const int64_t rows = 23;
        std::vector<float> x(rows * dim), shift(dim), scale(dim), d(rows * dim), gate(dim), ya(rows * dim), yb(rows * dim);
        for (auto * a : {&x, &shift, &scale, &d, &gate}) {
            for (float & v : *a) v = unit(g);
        }
        fast.rms_norm_modulate(x.data(), rows, dim, 1e-6f, shift.data(), scale.data(), ya.data());
        plain.rms_norm_modulate(x.data(), rows, dim, 1e-6f, shift.data(), scale.data(), yb.data());
        const double dm = snr(ya, yb);
        if (!(dm >= 120)) {
            std::printf("rms_norm_modulate dim %lld FAILED SNR %.1f dB\n", (long long) dim, dm);
            ok = false;
        }
        std::vector<float> xa = x, xb = x;
        fast.add_gated(xa.data(), d.data(), gate.data(), rows, dim);
        plain.add_gated(xb.data(), d.data(), gate.data(), rows, dim);
        const double dg = snr(xa, xb);
        if (!(dg >= 120)) {
            std::printf("add_gated dim %lld FAILED SNR %.1f dB\n", (long long) dim, dg);
            ok = false;
        }
    }
    for (auto [heads, rope_heads, head_dim] : {std::tuple{20, 10, 64}, std::tuple{6, 6, 36}, std::tuple{4, 2, 18}}) {
        const int64_t frames = 7, rows = 2 * frames, dim = heads * head_dim;
        std::vector<float> q(rows * dim), k(rows * dim), qw(dim), kw(dim), rope(frames * head_dim);
        for (auto * a : {&q, &k, &qw, &kw}) {
            for (float & v : *a) v = unit(g);
        }
        for (int64_t f = 0; f < frames; f++) {
            for (int64_t j = 0; j < head_dim / 2; j++) {
                const float angle = 0.37f * (float) (f + 1) * (float) (j + 1);
                rope[f * head_dim + 2 * j] = std::cos(angle);
                rope[f * head_dim + 2 * j + 1] = std::sin(angle);
            }
        }
        std::vector<float> qa = q, qb = q, ka = k, kb = k;
        fast.qk_norm_rope(qa.data(), ka.data(), rows, frames, heads, rope_heads, head_dim, 1e-6f, qw.data(), kw.data(), rope.data());
        plain.qk_norm_rope(qb.data(), kb.data(), rows, frames, heads, rope_heads, head_dim, 1e-6f, qw.data(), kw.data(), rope.data());
        const double dq = snr(qa, qb), dk = snr(ka, kb);
        if (!(dq >= 120 && dk >= 120)) {
            std::printf("qk_norm_rope %dx%d FAILED SNR %.1f / %.1f dB\n", heads, head_dim, dq, dk);
            ok = false;
        }
    }
    std::printf("dit ops %s\n", ok ? "ok" : "FAILED");
    return ok;
}

// The BF16 attention against the plain one, which rounds the same values, and against the float32 attention, from
// which a wrong layout or pair would fall to a few dB.
bool check_attention_bf16(const Kernels & fast, const Kernels & plain) {
    if (!fast.attention_bf16 || !plain.attention_bf16) return true;
    std::mt19937 g(13);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    constexpr int64_t heads = 3;
    bool ok = true;
    for (int64_t dim : {32, 64}) {
        const int64_t width = heads * dim, nq = 29, l0 = 7, l1 = 23, l2 = 18;
        std::vector<float> q(nq * width), k0(l0 * width), v0(l0 * width), k1(l1 * width), v1(l1 * width), k2(l2 * width),
            v2(l2 * width), y(q.size()), ref(q.size()), full(q.size());
        for (auto * a : {&q, &k0, &v0, &k1, &v1, &k2, &v2}) {
            for (float & x : *a) x = unit(g);
        }
        const KvSegment segs[3] = {{k0.data(), v0.data(), l0, 1.0f}, {k1.data(), v1.data(), l1, 0.75f}, {k2.data(), v2.data(), l2, 1.0f}};
        const float scale = 1.0f / std::sqrt((float) dim);
        for (int n_segs : {1, 3}) {
            fast.attention_bf16(q.data(), nq, segs, n_segs, heads, dim, scale, y.data());
            plain.attention_bf16(q.data(), nq, segs, n_segs, heads, dim, scale, ref.data());
            plain.attention(q.data(), nq, segs, n_segs, heads, dim, scale, full.data());
            const double d = snr(y, ref), f = snr(y, full);
            const bool good = d >= 60 && f >= 30;
            std::printf("attention bf16 dim %lld, %d segments %s %.1f dB from plain, %.1f dB from float32\n", (long long) dim, n_segs,
                        good ? "ok    " : "FAILED", d, f);
            ok = ok && good;
        }
    }
    return ok;
}

bool check_attention(const Kernels & fast, const Kernels & plain) {
    std::mt19937 g(11);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    constexpr int64_t heads = 3;
    bool ok = true;
    for (int64_t dim = 16; dim <= 128; dim += 16) {
        const int64_t width = heads * dim;
        double worst = INFINITY;
        // Shrinking the final block must not let the previous call's keys into the softmax.
        for (auto [nq, nk] : {std::pair{24, 64}, {13, 33}, {12, 32}, {7, 17}, {5, 15}, {1, 1}}) {
            std::vector<float> q(nq * width), k(nk * width), v(nk * width), y(q.size()), ref(q.size());
            for (auto * a : {&q, &k, &v}) {
                for (float & x : *a) x = unit(g);
            }
            const float scale = 1.0f / std::sqrt((float) dim);
            const KvSegment seg{k.data(), v.data(), nk, 1.0f};
            fast.attention(q.data(), nq, &seg, 1, heads, dim, scale, y.data());
            plain.attention(q.data(), nq, &seg, 1, heads, dim, scale, ref.data());
            const double d = snr(y, ref);
            if (!(d >= 100)) {
                std::printf("attention dim %lld, %d queries, %d keys FAILED SNR %.1f dB\n", (long long) dim, nq, nk, d);
                ok = false;
            }
            worst = std::min(worst, d);
        }
        // Multi-segment attention with unaligned segment boundaries and non-unit speaker scaling.
        {
            const int64_t nq = 19, l0 = 7, l1 = 23, l2 = 19;
            std::vector<float> q(nq * width), k0(l0 * width), v0(l0 * width), k1(l1 * width), v1(l1 * width),
                k2(l2 * width), v2(l2 * width), y(q.size()), ref(q.size());
            for (auto * a : {&q, &k0, &v0, &k1, &v1, &k2, &v2}) {
                for (float & x : *a) x = unit(g);
            }
            const KvSegment segs[3] = {{k0.data(), v0.data(), l0, 1.0f}, {k1.data(), v1.data(), l1, 0.75f},
                                       {k2.data(), v2.data(), l2, 1.0f}};
            const float scale = 1.0f / std::sqrt((float) dim);
            fast.attention(q.data(), nq, segs, 3, heads, dim, scale, y.data());
            plain.attention(q.data(), nq, segs, 3, heads, dim, scale, ref.data());
            const double d = snr(y, ref);
            if (!(d >= 100)) {
                std::printf("attention segments dim %lld FAILED SNR %.1f dB\n", (long long) dim, d);
                ok = false;
            }
            worst = std::min(worst, d);
        }
        std::printf("attention dim %lld minimum SNR %.1f dB\n", (long long) dim, worst);
    }
    return ok;
}

// Equal signs on adjacent full-scale bytes expose saturation in a signed 16-bit pair sum. Include
// a zero row, both signs, a partial panel and a partial block.
bool check_extremes(const Kernels & fast, const Kernels & plain) {
    constexpr int in = 129, out = 53, rows = 35;
    std::vector<float> x(rows * in), w(out * in), bias(out), got(rows * out), ref(rows * out);
    for (int i = 0; i < in; i++) {
        for (int r = 1; r < rows; r++) x[r * in + i] = ((r + i / 4) & 1) ? 127 : -127;
        for (int o = 0; o < out; o++) w[o * in + i] = ((o + i / 2) & 1) ? 127 : -127;
    }
    const Source src{DType::F32, w.data(), in, out, 1};
    Packed a, b;
    fast.pack(src, Format::Int8, a);
    plain.pack(src, Format::Int8, b);
    fast.conv1d(x.data(), rows, a, bias.data(), 1, got.data());
    plain.conv1d(x.data(), rows, b, bias.data(), 1, ref.data());
    std::printf("int8 full-scale pairs %s\n", got == ref ? "ok" : "FAILED");
    return got == ref;
}

}  // namespace

int main() {
    // A line at a time, so that a kernel this CPU cannot run shows where it stopped.
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool ok = true, compared = false;
    for (const KernelSet & set : kernel_sets()) {
        if (std::string(set.name) == "plain") continue;
        std::mt19937 g(7);
        std::normal_distribution<float> unit(0.0f, 1.0f);
        for (Precision p : {Precision::F32, Precision::BF16, Precision::Int8}) {
            std::string note;
            if (set.fit(Precisions{p, p, Precision::F32}, note) != Fit::Runs) {
                std::printf("%s, %s: not run here: %s\n", set.name, precision_name(p), note.c_str());
                continue;
            }
            std::printf("%s, %s:\n", set.name, precision_name(p));
            compared = true;
            Kernels fast = kernels_at(set.kernels(), p);
            const Kernels & plain = plain_kernels();
            if (p == Precision::F32) {
                std::vector<float> ta(4097), tb(4097);
                for (size_t i = 0; i < ta.size(); i++) ta[i] = tb[i] = -8.0f + 16.0f * (float) i / (float) (ta.size() - 1);
                for (float v : {-100.0f, -20.0f, -0.500001f, -0.5f, -0.499999f, -0.0f, 0.0f, 0.499999f, 0.5f, 0.500001f, 20.0f, 100.0f}) {
                    ta.push_back(v);
                    tb.push_back(v);
                }
                fast.tanh(ta.data(), (int64_t) ta.size());
                plain.tanh(tb.data(), (int64_t) tb.size());
                const double dt = snr(ta, tb);
                float nan = std::nanf("");
                fast.tanh(&nan, 1);
                const bool pass = dt >= 120 && std::isnan(nan);
                ok = ok && pass;
                std::printf("tanh %s SNR %.1f dB\n", pass ? "ok" : "FAILED", dt);
            }
            if (p == Precision::F32) ok = check_dit_ops(fast, plain) && ok;
            if (p == Precision::F32) {
                ok = check_attention(fast, plain) && ok;
                std::string bf16_note;
                if (set.fit(Precisions{p, p, Precision::BF16}, bf16_note) == Fit::Runs) {
                    ok = check_attention_bf16(fast, plain) && ok;
                } else {
                    std::printf("attention bf16 not run here: %s\n", bf16_note.c_str());
                }
            }
            if (p == Precision::Int8) ok = check_extremes(fast, plain) && ok;
            ok = check_spectral(fast, plain, p) && ok;
            if (fast.upsample) ok = check_upsample(fast, plain, p) && ok;
            if (p == Precision::F32) {
                // Compact Format::Q8_0 linear layers: full tiles, tail tiles, out=1 (run_rows_out1), R=1, R=4, R=12, and linear_group.
                struct Q8Shape {
                    const char * name;
                    int64_t in, out, t;
                };
                for (const Q8Shape & s : {Q8Shape{"q8 linear", 1280, 200, 37}, Q8Shape{"q8 tail", 96, 33, 13},
                                          Q8Shape{"q8 out1", 96, 1, 19}, Q8Shape{"q8 r1", 768, 80, 1},
                                          Q8Shape{"q8 r3", 768, 80, 3}, Q8Shape{"q8 r7", 768, 80, 7}}) {
                    Weight w = weight(DType::Q8_0, s.in, s.out, 1, g);
                    Packed a, b;
                    fast.pack(w.source, Format::Q8_0, a);
                    plain.pack(w.source, Format::Q8_0, b);
                    std::vector<float> x((size_t) (s.t * s.in)), bias((size_t) s.out);
                    for (float & v : x) v = unit(g);
                    for (float & v : bias) v = 0.1f * unit(g);
                    std::vector<float> ya((size_t) (s.t * s.out)), yb(ya.size());
                    fast.conv1d(x.data(), s.t, a, bias.data(), 1, ya.data());
                    plain.conv1d(x.data(), s.t, b, bias.data(), 1, yb.data());
                    const double d = snr(ya, yb);
                    const bool pass = d >= 100;
                    ok = ok && pass;
                    std::printf("q8_0  from Q8_0 %-14s %s SNR %s\n", s.name, pass ? "ok    " : "FAILED",
                                std::isinf(d) ? "equal" : (std::to_string(d) + " dB").c_str());
                }
                const int64_t in = 96, t = 29, outs_dim[3] = {96, 65, 33};
                std::vector<Weight> gw;
                std::vector<Packed> gp(3);
                std::vector<std::vector<float>> gb(3), gy_group(3), gy_sep(3);
                LinearOut louts[3];
                for (int i = 0; i < 3; i++) {
                    gw.push_back(weight(DType::Q8_0, in, outs_dim[i], 1, g));
                    fast.pack(gw.back().source, Format::Q8_0, gp[i]);
                    gb[i].resize((size_t) outs_dim[i]);
                    for (float & v : gb[i]) v = 0.1f * unit(g);
                    gy_group[i].resize((size_t) (t * outs_dim[i]));
                    gy_sep[i].resize((size_t) (t * outs_dim[i]));
                    louts[i] = {&gp[i], gb[i].data(), gy_group[i].data()};
                }
                std::vector<float> gx((size_t) (t * in));
                for (float & v : gx) v = unit(g);
                fast.linear_group(gx.data(), t, louts, 3, nullptr, nullptr);
                bool same = true;
                for (int i = 0; i < 3; i++) {
                    fast.conv1d(gx.data(), t, gp[i], gb[i].data(), 1, gy_sep[i].data());
                    same = same && std::equal(gy_group[i].begin(), gy_group[i].end(), gy_sep[i].begin());
                }
                ok = ok && same;
                std::printf("q8_0  from Q8_0 linear_group 96 %s\n", same ? "ok     equal to separate calls" : "FAILED differs from separate calls");
            }
            for (DType type : {DType::F32, DType::F16, DType::Q8_0}) {
                // in 96 and 1280 are whole blocks; 70 is not, as the speaker encoder's 1996 is not. 65 leaves an unpaired BF16
                // value, and 33 channels a single one in the last panel. out 80 leaves int8's last tile of 48 channels 32,
                // which it takes with two vectors.
                struct Shape {
                    const char * name;
                    int64_t in, out, k, dilation, stride, t;
                };
                for (const Shape & s : {Shape{"linear", 1280, 200, 1, 1, 0, 37}, Shape{"linear", 70, 33, 1, 1, 0, 13},
                                        Shape{"linear", 96, 80, 1, 1, 0, 29}, Shape{"linear odd", 65, 33, 1, 1, 0, 11},
                                        Shape{"conv k7 d3", 96, 64, 7, 3, 0, 50},
                                        Shape{"conv k7 out1", 96, 1, 7, 1, 0, 53}, Shape{"conv odd out1", 65, 1, 3, 1, 0, 19},
                                        Shape{"transposed s4", 96, 48, 8, 0, 4, 21}}) {
                    if (type == DType::Q8_0 && (s.in * s.out * s.k) % kQ8Block != 0) continue;
                    if (type == DType::Q8_0 && s.in % kQ8Block != 0) continue;
                    Weight w = weight(type, s.in, s.out, s.k, g);
                    const Format f = format_for(p, type, "weight");
                    Packed a, b;
                    fast.pack(w.source, f, a);
                    plain.pack(w.source, f, b);
                    std::vector<float> x((size_t) (s.t * s.in)), bias((size_t) s.out);
                    for (float & v : x) v = unit(g);
                    for (float & v : bias) v = 0.1f * unit(g);
                    const int64_t rows = s.stride ? s.t * s.stride : s.t;
                    std::vector<float> ya((size_t) (rows * s.out)), yb(ya.size());
                    if (s.stride) {
                        fast.conv_transpose(x.data(), s.t, a, bias.data(), s.stride, ya.data());
                        plain.conv_transpose(x.data(), s.t, b, bias.data(), s.stride, yb.data());
                    } else {
                        fast.conv1d(x.data(), s.t, a, bias.data(), s.dilation, ya.data());
                        plain.conv1d(x.data(), s.t, b, bias.data(), s.dilation, yb.data());
                    }
                    const double d = snr(ya, yb);
                    // Float32 sums may differ in order. The scaled integer sums must be added in tap order.
                    const double bound = f == Format::Int8 ? INFINITY : 100;
                    const bool pass = d >= bound;
                    ok = ok && pass;
                    std::printf("%-5s from %-4s %-14s %s SNR %s\n", precision_name(p), type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0", s.name,
                                pass ? "ok    " : "FAILED", std::isinf(d) ? "equal" : (std::to_string(d) + " dB").c_str());
                }

                // linear_group sharing one input across three layers must match individual conv1d calls to the bit.
                for (int64_t in : {int64_t{96}, int64_t{65}}) {
                    if (type == DType::Q8_0 && in % kQ8Block != 0) continue;
                    const int64_t t = 37;
                    const Format f = format_for(p, type, "weight");
                    const int64_t outs_dim[3] = {96, 65, 33};
                    std::vector<Weight> gw;
                    std::vector<Packed> gp(3);
                    std::vector<std::vector<float>> gb(3), gy_group(3), gy_sep(3);
                    LinearOut louts[3];
                    for (int i = 0; i < 3; i++) {
                        gw.push_back(weight(type, in, outs_dim[i], 1, g));
                        fast.pack(gw.back().source, f, gp[i]);
                        gb[i].resize((size_t) outs_dim[i]);
                        for (float & v : gb[i]) v = 0.1f * unit(g);
                        gy_group[i].resize((size_t) (t * outs_dim[i]));
                        gy_sep[i].resize((size_t) (t * outs_dim[i]));
                        louts[i] = {&gp[i], gb[i].data(), gy_group[i].data()};
                    }
                    std::vector<float> gx((size_t) (t * in));
                    for (float & v : gx) v = unit(g);
                    fast.linear_group(gx.data(), t, louts, 3, nullptr, nullptr);
                    bool same = true;
                    for (int i = 0; i < 3; i++) {
                        fast.conv1d(gx.data(), t, gp[i], gb[i].data(), 1, gy_sep[i].data());
                        same = same && std::equal(gy_group[i].begin(), gy_group[i].end(), gy_sep[i].begin());
                    }
                    // Fused RmsModulate + linear_group must also match rms_norm_modulate followed by conv1d to the bit.
                    std::vector<float> shift((size_t) in), scale((size_t) in), gh(gx.size()), work(gx.size());
                    for (float & v : shift) v = 0.2f * unit(g);
                    for (float & v : scale) v = 0.2f * unit(g);
                    const RmsModulate mod{1e-6f, shift.data(), scale.data()};
                    fast.linear_group(gx.data(), t, louts, 3, &mod, work.data());
                    fast.rms_norm_modulate(gx.data(), t, in, mod.eps, mod.shift, mod.scale, gh.data());
                    for (int i = 0; i < 3; i++) {
                        fast.conv1d(gh.data(), t, gp[i], gb[i].data(), 1, gy_sep[i].data());
                        same = same && std::equal(gy_group[i].begin(), gy_group[i].end(), gy_sep[i].begin());
                    }
                    ok = ok && same;
                    std::printf("%-5s from %-4s linear_group %-2lld %s\n", precision_name(p),
                                type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0", (long long) in,
                                same ? "ok     equal to separate calls" : "FAILED differs from separate calls");
                }

                const int64_t c = 96;
                const Format f = format_for(p, type, "weight");
                std::vector<Weight> ws;
                std::vector<Packed> packed(4);
                std::vector<std::vector<float>> params;
                for (int i = 0; i < 4; i++) {
                    ws.push_back(weight(type, c, c, i % 2 ? 1 : 7, g));
                    fast.pack(ws.back().source, f, packed[(size_t) i]);
                }
                // alpha, inv_alpha and the bias of each of the four snakes and convolutions.
                for (int i = 0; i < 4; i++) {
                    std::vector<float> alpha((size_t) c), inv((size_t) c), bias((size_t) c);
                    for (int64_t k = 0; k < c; k++) {
                        alpha[(size_t) k] = 0.5f + std::fabs(unit(g));
                        inv[(size_t) k] = 1.0f / alpha[(size_t) k];
                        bias[(size_t) k] = 0.1f * unit(g);
                    }
                    params.push_back(alpha);
                    params.push_back(inv);
                    params.push_back(bias);
                }
                auto snake_of = [&](int i) { return Snake{params[(size_t) (3 * i)].data(), params[(size_t) (3 * i + 1)].data()}; };
                auto bias_of = [&](int i) { return params[(size_t) (3 * i + 2)].data(); };
                const ResidualUnit units[2] = {{snake_of(0), &packed[0], bias_of(0), 3, snake_of(1), &packed[1], bias_of(1)},
                                               {snake_of(2), &packed[2], bias_of(2), 9, snake_of(3), &packed[3], bias_of(3)}};
                // The last chunk of 96 may have just one row. Its dilated taps still reach into the previous chunk.
                for (int t : {250, 193, 7}) {
                    std::vector<float> x((size_t) (t * c));
                    for (float & v : x) v = unit(g);
                    std::vector<float> parts = x, work(x.size()), h(x.size()), y(x.size());
                    for (int count : {1, 2}) {
                        const ResidualUnit & u = units[count - 1];
                        fast.snake_conv1d(parts.data(), t, u.snake1, work.data(), *u.conv1, u.bias1, u.dilation, h.data());
                        fast.snake_conv1d(h.data(), t, u.snake2, h.data(), *u.conv2, u.bias2, 1, y.data());
                        for (size_t i = 0; i < parts.size(); i++) parts[i] += y[i];
                        std::vector<float> fused = x;
                        const float * result = fast.residual_units(fused.data(), t, units, count, work.data());
                        const bool same = std::equal(parts.begin(), parts.end(), result);
                        ok = ok && same;
                        std::printf("%-5s from %-4s %d residual unit%s, %3d rows %s\n", precision_name(p),
                                    type == DType::F32 ? "F32" : type == DType::F16 ? "F16" : "Q8_0", count, count == 1 ? "" : "s", t,
                                    same ? "ok     equal to their parts" : "FAILED not equal to their parts");
                    }
                }
            }
        }
    }
    if (!compared) std::printf("this CPU runs no set but the plain one; nothing to compare\n");
    std::printf(ok ? "ok\n" : "FAILED\n");
    return ok ? 0 : 1;
}
