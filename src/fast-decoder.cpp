#include "fast-decoder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "audio/fft.h"
#include "parallel.h"
#include "stages.h"

namespace irodori {

namespace {

using Buffer = std::vector<float>;
constexpr int dim = 256, hidden = 1152, head = 32, window = 30;
constexpr int fft = 1280, stride = 320;
constexpr double pi = 3.14159265358979323846;

bool attends(int i) { return i == 2 || i == 4 || i == 6; }

void normalize(float * x, const Buffer & weight) {
    rms_norm(x, 1, (int) weight.size(), 1e-5f);
    for (size_t i = 0; i < weight.size(); i++) x[i] *= weight[i];
}

void rotate(float * x, const Buffer & weight, const float * rope) {
    normalize(x, weight);
    for (int i = 0; i < head / 2; i++) {
        const float a = x[i], b = x[i + head / 2], c = rope[i], s = rope[i + head / 2];
        x[i] = a * c - b * s;
        x[i + head / 2] = a * s + b * c;
    }
}

// Split the 1280 frequencies by their residue mod 5. The real part of the forward transform
// of the conjugate spectrum is the unscaled inverse. Each subsequence needs just a 256-point FFT.
struct Inverse {
    audio::Fft transform{fft / 5};
    std::array<float, fft> cosine, sine, hann;

    Inverse() {
        for (int i = 0; i < fft; i++) {
            cosine[i] = (float) std::cos(2 * pi * i / fft);
            sine[i] = (float) std::sin(2 * pi * i / fft);
            hann[i] = 0.5f - 0.5f * cosine[i];
        }
    }

    void frame(const float * spec, float * out) const {
        float re[fft], im[fft];
        constexpr int size = fft / 5;
        for (int i = 0; i <= fft / 2; i++) {
            const float mag = std::exp(std::min(8.0f, spec[i])), phase = spec[i + fft / 2 + 1];
            const int k = i % 5 * size + i / 5;
            re[k] = mag * std::cos(phase);
            im[k] = 0;
            if (i && i < fft / 2) {
                const int j = (fft - i) % 5 * size + (fft - i) / 5;
                re[j] = re[k];
                im[k] = -mag * std::sin(phase);
                im[j] = -im[k];
            }
        }
        for (int k = 0; k < fft; k += size) transform.forward(re + k, im + k);
        for (int i = 0; i < fft; i++) {
            float sum = re[i % size];
            for (int j = 1; j < 5; j++) {
                const int k = j * size + i % size, a = (i * j) % fft;
                sum += re[k] * cosine[a] + im[k] * sine[a];
            }
            out[i] = sum * hann[i] / fft;
        }
    }
};

Buffer istft(const Buffer & spec, int t) {
    static const Inverse inv;
    Buffer frames((size_t) t * fft), audio((size_t) t * stride);
    parallel_for(t, [&](int64_t i) { inv.frame(spec.data() + i * (fft + 2), frames.data() + i * fft); });
    parallel_for(t, [&](int64_t i) {
        for (int n = 0; n < stride; n++) {
            const int p = (int) i * stride + n + (fft - stride) / 2;
            float sum = 0, envelope = 0;
            for (int j = std::max(0, p / stride - 3); j <= std::min(t - 1, p / stride); j++) {
                const int k = p - j * stride;
                sum += frames[j * fft + k];
                envelope += inv.hann[k] * inv.hann[k];
            }
            audio[i * stride + n] = sum / envelope * 0.92f;
        }
    });
    return audio;
}

}  // namespace

std::vector<FastWeight> fast_weights() {
    std::vector<FastWeight> weights{{"in_proj.weight", 32, dim}, {"in_proj.bias", dim}};
    for (int i = 0; i < 8; i++) {
        const std::string p = "layers." + std::to_string(i) + ".";
        if (attends(i)) {
            for (const std::string name : {"q", "k", "v", "o", "g"}) {
                weights.push_back({p + "self_attn." + name + "_proj.weight", dim,
                                   name == "g" ? 8 : name == "k" || name == "v" ? 64 : dim});
            }
            for (const std::string name : {"q", "k"}) weights.push_back({p + "self_attn." + name + "_norm.weight", head});
        } else {
            weights.push_back({p + "conv.in_proj.weight", dim, 3 * dim});
            weights.push_back({p + "conv.conv.weight", dim * 7});
            weights.push_back({p + "conv.out_proj.weight", dim, dim});
        }
        weights.push_back({p + "feed_forward.w1.weight", dim, hidden});
        weights.push_back({p + "feed_forward.w3.weight", dim, hidden});
        weights.push_back({p + "feed_forward.w2.weight", hidden, dim});
        for (const std::string name : {"operator", "post_operator", "ffn", "post_ffn"}) weights.push_back({p + name + "_norm.weight", dim});
    }
    weights.push_back({"norm.weight", dim});
    weights.push_back({"head.weight", dim, fft + 2});
    weights.push_back({"head.bias", fft + 2});
    return weights;
}

FastDecoder::FastDecoder(const std::string & path, const Kernels & kernels)
    : file_(path), kernels_(kernels_at(kernels, Precision::F32)), layers_(file_, kernels_, Linears::Use::Once) {
    if (file_.str("general.architecture") != "irodori-lfm" || file_.u64("speech.sample_rate") != 24000)
        throw std::runtime_error("expected an Irodori 24 kHz LFM decoder");
    for (const auto & w : fast_weights()) {
        const Tensor & t = file_.tensor(w.name);
        std::vector<int64_t> dims{w.in};
        if (w.out) dims.push_back(w.out);
        if (t.type != DType::F32 || t.ne != dims) throw std::runtime_error("invalid fast decoder tensor " + w.name);
        if (w.out) {
            const auto bias = w.name.substr(0, w.name.size() - 6) + "bias";
            layers_.add(w.name, w.name == "in_proj.weight" || w.name == "head.weight" ? bias : "");
        } else if (w.name.find(".bias") == std::string::npos) layers_.add_norm(w.name);
    }
}

Buffer FastDecoder::convolution(const std::string & p, const Buffer & x, int t) const {
    auto a = layers_.apply(p + "in_proj.weight", x, t);
    const auto & taps = layers_.norm(p + "conv.weight");
    Buffer b(x.size());
    parallel_for(t, [&](int64_t i) {
        float * row = a.data() + i * 3 * dim;
        for (int d = 0; d < dim; d++) row[d] *= row[d + 2 * dim];
    });
    parallel_for(t, [&](int64_t i) {
        const int lo = std::max(0, 3 - (int) i), hi = std::min(7, t + 3 - (int) i);
        for (int d = 0; d < dim; d++) {
            float s = 0;
            for (int j = lo; j < hi; j++) s += taps[7 * d + j] * a[(i + j - 3) * 3 * dim + d];
            b[i * dim + d] = s * a[i * 3 * dim + dim + d];
        }
    });
    count_macs((double) t * dim * 7);
    return layers_.apply(p + "out_proj.weight", b, t);
}

Buffer FastDecoder::attention(const std::string & p, const Buffer & x, const Buffer & rope, int t) const {
    Buffer q, k, v, g;
    layers_.apply_group(x, t, {{p + "q_proj.weight", &q}, {p + "k_proj.weight", &k}, {p + "v_proj.weight", &v}, {p + "g_proj.weight", &g}});
    const auto & qw = layers_.norm(p + "q_norm.weight"), & kw = layers_.norm(p + "k_norm.weight");
    parallel_for(t, [&](int64_t i) {
        const auto r = rope.data() + i * head;
        for (int h = 0; h < 8; h++) rotate(q.data() + i * dim + h * head, qw, r);
        for (int h = 0; h < 2; h++) rotate(k.data() + i * 64 + h * head, kw, r);
    });
    const int radius = std::min(window, t - 1);
    count_macs(2.0 * dim * (t * (2 * radius + 1) - radius * (radius + 1)));
    parallel_for(t, [&](int64_t i) {
        const int lo = std::max(0, (int) i - window), hi = std::min(t, (int) i + window + 1);
        for (int h = 0; h < 8; h++) {
            float * query = q.data() + i * dim + h * head;
            float scores[2 * window + 1], peak = -INFINITY;
            for (int j = lo; j < hi; j++) {
                const float * key = k.data() + j * 64 + h / 4 * head;
                float sum[8] = {};
                for (int d = 0; d < head; d++) sum[d % 8] += query[d] * key[d];
                const float score = ((sum[0] + sum[4]) + (sum[1] + sum[5]) + (sum[2] + sum[6]) + (sum[3] + sum[7])) / std::sqrt(32.0f);
                scores[j - lo] = score;
                peak = std::max(peak, score);
            }
            float total = 0, result[head] = {};
            for (int j = lo; j < hi; j++) {
                const float w = std::exp(scores[j - lo] - peak);
                total += w;
                const float * value = v.data() + j * 64 + h / 4 * head;
                for (int d = 0; d < head; d++) result[d] += w * value[d];
            }
            const float scale = 1.0f / (total * (1.0f + std::exp(-g[i * 8 + h])));
            for (int d = 0; d < head; d++) query[d] = result[d] * scale;
        }
    });
    return layers_.apply(p + "o_proj.weight", q, t);
}

Buffer FastDecoder::decode(const Buffer & latent, const std::function<bool()> & cancelled) const {
    if (latent.empty() || latent.size() % 32) throw std::invalid_argument("fast decoder needs [frames, 32]");
    const int t = (int) (latent.size() / 32) * 3;
    const auto input = layers_.apply("in_proj.weight", latent, t / 3);
    Buffer x((size_t) t * dim), rope((size_t) t * head), y(x.size()), a, b;
    float freq[head / 2];
    for (int j = 0; j < head / 2; j++) freq[j] = 1.0f / std::pow(1e6f, (float) j / (head / 2));
    for (int i = 0; i < t; i++) {
        std::copy_n(input.data() + i / 3 * dim, dim, x.data() + i * dim);
        for (int j = 0; j < head / 2; j++) {
            const float phase = i * freq[j];
            rope[i * head + j] = std::cos(phase);
            rope[i * head + j + head / 2] = std::sin(phase);
        }
    }
    auto norm = [&](Buffer & data, const std::string & name, bool add) {
        const Buffer & w = layers_.norm(name + ".weight");
        parallel_for(t, [&](int64_t i) {
            float * row = data.data() + i * dim;
            normalize(row, w);
            if (add) for (int d = 0; d < dim; d++) x[i * dim + d] += row[d];
        });
    };
    for (int i = 0; i < 8; i++) {
        if (cancelled && cancelled()) return {};
        const std::string p = "layers." + std::to_string(i) + ".";
        y = x;
        norm(y, p + "operator_norm", false);
        y = attends(i) ? attention(p + "self_attn.", y, rope, t) : convolution(p + "conv.", y, t);
        norm(y, p + "post_operator_norm", true);
        y = x;
        norm(y, p + "ffn_norm", false);
        layers_.apply_group(y, t, {{p + "feed_forward.w1.weight", &a}, {p + "feed_forward.w3.weight", &b}});
        kernels_.swiglu(a.data(), b.data(), (int64_t) a.size());
        layers_.apply_into(p + "feed_forward.w2.weight", a, t, y);
        norm(y, p + "post_ffn_norm", true);
    }
    norm(x, "norm", false);
    return istft(layers_.apply("head.weight", x, t), t);
}

}  // namespace irodori
