#include "codec-conv.h"

#include <stdexcept>
#include <utility>

#include "kernels/spectral.h"
#include "kernels/upsample.h"

namespace irodori {

namespace {

/** Packs each of `values`, [out][in(i)], and keeps those that a set reads in place. */
template <typename In>
std::vector<Packed> pack_all(const Kernels & kernels, std::vector<std::vector<float>> values, const In & in, int64_t out, Format format,
                             std::vector<std::vector<float>> & in_place) {
    std::vector<Packed> packed(values.size());
    bool kept = false;
    for (size_t i = 0; i < values.size(); i++) {
        kernels.pack({DType::F32, values[i].data(), in((int) i), out, 1}, format, packed[i]);
        kept = kept || packed[i].values == values[i].data();
    }
    if (kept) in_place = std::move(values);
    return packed;
}

}  // namespace

CodecConv::CodecConv(const Gguf & m, const Kernels & kernels, const std::string & name, Use use) {
    const Tensor & weight = m.tensor(name + ".weight");
    if (weight.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    in = weight.ne[0];
    out = weight.ne[1];
    k = weight.ne[2];
    const Tensor & b = m.tensor(name + ".bias");
    bias.assign(b.f32(), b.f32() + b.elements());
    const Source source{weight.type, weight.data, in, out, k};
    const Format format = format_for(kernels.precision, weight.type, name + ".weight");
    const Format computed = format_for(kernels.precision, DType::F32, name + ".weight");
    // A residual unit's conv1 runs through the DFT (kernels/spectral.h). Its bins hold 32 C^2 values where the taps
    // hold 7 C^2: at int8 blk.0's 768 channels too ran the 20 sentences 1.8% faster (RTFx 7.737 to 7.875 under 1.5
    // CPUs with 2 threads) for a peak 41 MiB higher (897 to 938 MiB), and at f32 its bins would take about 200 MiB
    // more, so it stays direct (2026-12-16).
    constexpr int64_t spectral_most = 384;
    // An upsampling's products hold twice its taps' values: 7 MiB more at int8 for blk.1 to blk.3, and 27 for blk.0's
    // 1536 channels, whose multiply-adds are a tenth of theirs.
    constexpr int64_t upsample_most = 768;
    if (use == Use::Residual && k == spectral::kWidth && in == out && spectral::takes(in) && in <= spectral_most) {
        const auto inputs = [&](int bin) { return spectral::is_real(bin) ? in : 2 * in; };
        spectrum = pack_all(kernels, spectral::weights(source), inputs, out, computed, in_place);
    } else if (use == Use::Upsampling && kernels.upsample && weight.type == DType::F32 && k % 4 == 0 && in <= upsample_most) {
        const int64_t stride = k / 2;
        products = pack_all(kernels, upsample::weights(source), [&](int) { return in; }, stride * out, computed, in_place);
        for (int64_t j = 0; j < stride; j++) products_bias.insert(products_bias.end(), bias.begin(), bias.end());
    } else {
        kernels.pack(source, format, w);
        if (w.values != weight.data) m.release(weight);
        return;
    }
    w.format = computed;
    w.in = in;
    w.out = out;
    w.k = k;
    m.release(weight);
}

double CodecConv::macs(int64_t t, int64_t dilation) const {
    if (!products.empty()) return upsample::macs(t, in, products[0].out);
    if (spectrum.empty()) return (double) t * in * out * k;
    const spectral::Blocks blocks{t, dilation};
    int64_t n = 0;
    for (int64_t p = 0; p < dilation; p++) n += blocks.count(p);
    return (double) n * (2 + 4 * (spectral::kBins - 2)) * in * out;
}

}  // namespace irodori
