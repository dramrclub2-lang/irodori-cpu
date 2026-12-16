#include "codec-conv.h"

#include <stdexcept>
#include <utility>

#include "kernels/spectral.h"

namespace irodori {

CodecConv::CodecConv(const Gguf & m, const Kernels & kernels, const std::string & name, bool residual) {
    const Tensor & weight = m.tensor(name + ".weight");
    if (weight.ne.size() != 3) throw std::runtime_error(name + ".weight is not [in, out, k]");
    in = weight.ne[0];
    out = weight.ne[1];
    k = weight.ne[2];
    const Tensor & b = m.tensor(name + ".bias");
    bias.assign(b.f32(), b.f32() + b.elements());
    const Format format = format_for(kernels.precision, weight.type, name + ".weight");
    // A residual unit's conv1 runs through the DFT (kernels/spectral.h). Its bins hold 32 C^2 values where the taps
    // hold 7 C^2: at int8 blk.0's 768 channels too ran the 20 sentences 1.8% faster (RTFx 7.737 to 7.875 under 1.5
    // CPUs with 2 threads) for a peak 41 MiB higher (897 to 938 MiB), and at f32 its bins would take about 200 MiB
    // more, so it stays direct (2026-12-16).
    constexpr int64_t spectral_most = 384;
    if (residual && k == spectral::kWidth && in == out && in % 16 == 0 && in <= spectral_most) {
        std::vector<std::vector<float>> values = spectral::weights({weight.type, weight.data, in, out, k});
        const Format bins_format = format_for(kernels.precision, DType::F32, name + ".weight");
        spectrum.resize(spectral::kBins);
        bool in_place = false;
        for (int i = 0; i < spectral::kBins; i++) {
            kernels.pack({DType::F32, values[(size_t) i].data(), spectral::is_real(i) ? in : 2 * in, out, 1}, bins_format, spectrum[(size_t) i]);
            in_place = in_place || spectrum[(size_t) i].values == values[(size_t) i].data();
        }
        if (in_place) spectrum_values = std::move(values);
        w.format = format;
        w.in = in;
        w.out = out;
        w.k = k;
        m.release(weight);
        return;
    }
    kernels.pack({weight.type, weight.data, in, out, k}, format, w);
    if (w.values != weight.data) m.release(weight);
}

double CodecConv::macs(int64_t t, int64_t dilation) const {
    if (spectrum.empty()) return (double) t * in * out * k;
    const spectral::Blocks blocks{t, dilation};
    int64_t n = 0;
    for (int64_t p = 0; p < dilation; p++) n += blocks.count(p);
    return (double) n * (2 + 4 * (spectral::kBins - 2)) * in * out;
}

}  // namespace irodori
