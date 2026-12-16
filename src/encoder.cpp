#include "encoder.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "stages.h"

namespace irodori {

namespace {

constexpr int kResidualUnits = 3;
constexpr int64_t kWindow = 100;

}  // namespace

CodecEncoder::CodecEncoder(const Gguf & model, const Kernels & kernels) : m_(model), k_(kernels_at(kernels, Precision::F32)) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    rates_ = m_.ints("irodori-tts.codec.encoder_rates");
    add_conv("codec.enc.conv_in");
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.enc.blk." + std::to_string(b);
        for (int j = 0; j < kResidualUnits; j++) {
            add_conv(blk + ".res." + std::to_string(j) + ".conv1", true);
            add_conv(blk + ".res." + std::to_string(j) + ".conv2");
        }
        if (rates_[b] <= 0 || rates_[b] % 2 != 0) throw std::runtime_error("the encoder's rates must be even, as its strided convolutions pad by half");
        add_down(blk + ".down", rates_[b]);
    }
    add_conv("codec.enc.conv_out");
    // A stride s spans s extra samples, half on each side. A dilated width k adds (k - 1) d / 2 on each side.
    // On v5 this reaches 9,953 samples past a frame, or 6 frames on each side of the window.
    int64_t reach = (convs_.at("codec.enc.conv_out").k - 1) / 2;
    for (size_t b = rates_.size(); b-- > 0;) {
        reach = reach * rates_[b] + rates_[b] / 2;
        for (int j = 0, d = 1; j < kResidualUnits; j++, d *= 3) {
            const std::string res = "codec.enc.blk." + std::to_string(b) + ".res." + std::to_string(j);
            reach += (convs_.at(res + ".conv1").k - 1) * d / 2;
        }
    }
    reach += (convs_.at("codec.enc.conv_in").k - 1) / 2;
    margin_ = (reach + hop_ - 1) / hop_;
    const Tensor & mean = m_.tensor("codec.bottleneck.mean.weight"), & bias = m_.tensor("codec.bottleneck.mean.bias");
    CodecConv & c = convs_["codec.bottleneck.mean"];
    c.in = mean.ne[0];
    c.out = mean.ne[1];
    c.k = 1;
    c.bias.assign(bias.f32(), bias.f32() + bias.elements());
    k_.pack({mean.type, mean.data, c.in, c.out, 1}, Format::F32, c.w);
    if (c.w.values != mean.data) m_.release(mean);
    if (c.out != latent_dim_) throw std::runtime_error("codec.bottleneck.mean does not give the latent");
}

void CodecEncoder::add_conv(const std::string & name, bool residual) {
    if (m_.tensor(name + ".weight").type != DType::F32) throw std::runtime_error(name + ".weight is not F32");
    convs_.emplace(name, CodecConv(m_, k_, name, residual));
}

// A convolution of width 2s and stride s padded by s / 2 reads two consecutive frames of s samples of its padded
// input, which time-major rows of s · C values already are: a width-2 convolution over those rows, its two taps the
// file's halves.
void CodecEncoder::add_down(const std::string & name, int64_t stride) {
    const Tensor & first = m_.tensor(name + ".first"), & second = m_.tensor(name + ".second"), & bias = m_.tensor(name + ".bias");
    if (first.type != DType::F32 || second.type != DType::F32 || first.ne != second.ne || first.ne.size() != 2) {
        throw std::runtime_error(name + "'s halves are not two F32 matrices of one shape");
    }
    CodecConv & c = convs_[name];
    c.in = first.ne[0];
    c.out = first.ne[1];
    c.k = 2;
    if (c.in % stride != 0) throw std::runtime_error(name + " does not read whole frames of its stride");
    std::vector<float> taps;
    taps.reserve((size_t) (first.elements() + second.elements()));
    taps.assign(first.f32(), first.f32() + first.elements());
    taps.insert(taps.end(), second.f32(), second.f32() + second.elements());
    m_.release(first);
    m_.release(second);
    c.bias.assign(bias.f32(), bias.f32() + bias.elements());
    k_.pack({DType::F32, taps.data(), c.in, c.out, 2}, Format::F32, c.w);
    if (c.w.values == taps.data()) c.taps = std::move(taps);
}

// Use the largest window from the start. Growing two buffers after the first, shorter window left another
// 100 MiB resident on macOS even after the old buffers had been freed.
CodecEncoder::Workspace CodecEncoder::workspace(int64_t t) const {
    int64_t most = t * convs_.at("codec.enc.conv_in").out;
    for (size_t b = 0; b < rates_.size(); b++) {
        const CodecConv & down = convs_.at("codec.enc.blk." + std::to_string(b) + ".down");
        t /= rates_[b];
        most = std::max(most, (t + 1) * std::max(down.in, down.out));
    }
    most = std::max(most, t * convs_.at("codec.enc.conv_out").out);
    return {allocate_pages<float>((size_t) most), allocate_pages<float>((size_t) most)};
}

Snake CodecEncoder::snake(const std::string & name) const {
    return {m_.tensor(name + ".alpha").f32(), m_.tensor(name + ".inv_alpha").f32()};
}

std::vector<float> CodecEncoder::encode_frames(const std::vector<float> & samples) const {
    Workspace work = workspace((int64_t) samples.size());
    return encode_window(samples.data(), (int64_t) samples.size(), work);
}

std::vector<float> CodecEncoder::encode_window(const float * samples, int64_t t, Workspace & work) const {
    if (t == 0 || t % hop_ != 0) throw std::logic_error("the encoder takes a whole number of frames");
    const CodecConv & input = convs_.at("codec.enc.conv_in"), & output = convs_.at("codec.enc.conv_out");
    int64_t c = input.out;
    float * x = work.a.get(), * a = work.b.get();
    auto run = [&](const CodecConv & conv, const float * src, int64_t rows, float * dst) {
        k_.conv1d(src, rows, conv.w, conv.bias.data(), 1, dst);
        count_macs(conv.macs(rows));
    };
    if (input.in != 1) throw std::logic_error("the encoder takes mono audio");
    run(input, samples, t, x);
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.enc.blk." + std::to_string(b);
        ResidualUnit units[kResidualUnits];
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            const CodecConv & first = convs_.at(res + ".conv1"), & second = convs_.at(res + ".conv2");
            if (first.in != c || first.out != second.in || second.out != c || second.k != 1) {
                throw std::logic_error(res + " does not fit the encoder block");
            }
            units[j] = {snake(res + ".snake1"), &first.w, first.bias.data(), dilation, snake(res + ".snake2"), &second.w, second.bias.data(),
                        first.bins()};
            count_macs(first.macs(t, dilation) + second.macs(t));
        }
        if (k_.residual_units(x, t, units, kResidualUnits, a) == a) std::swap(x, a);
        const CodecConv & down = convs_.at(blk + ".down");
        const int64_t s = rates_[b], pad = s / 2 * c;
        if (down.in != s * c || t % s != 0) throw std::logic_error(blk + " does not fit the encoder's stride");
        const Snake pre = snake(blk + ".snake");
        std::fill_n(a, pad, 0.0f);
        k_.snake(x, a + pad, t, c, pre.alpha, pre.inv_alpha);
        std::fill_n(a + pad + t * c, pad, 0.0f);
        t /= s;
        // The padded input has t + 1 rows. The last output is discarded.
        run(down, a, t + 1, x);
        c = down.out;
    }
    const CodecConv & mean = convs_.at("codec.bottleneck.mean");
    if (c != output.in || output.out != mean.in) throw std::logic_error("the encoder's last layers do not fit");
    const Snake pre = snake("codec.enc.snake");
    k_.snake(x, x, t, c, pre.alpha, pre.inv_alpha);
    run(output, x, t, a);
    std::vector<float> latent((size_t) (t * mean.out));
    run(mean, a, t, latent.data());
    return latent;
}

std::vector<float> CodecEncoder::encode(const std::vector<float> & audio, int64_t last) const {
    const int64_t length = (int64_t) audio.size();
    const int64_t remainder = length % hop_;
    std::vector<float> padded = audio;
    if (remainder) {
        // torch's reflect padding, which repeats the samples before the last one in reverse.
        if (hop_ - remainder >= length) throw std::runtime_error("the reference is shorter than one frame of the codec");
        for (int64_t i = 0; i < hop_ - remainder; i++) padded.push_back(audio[(size_t) (length - 2 - i)]);
    }
    const int64_t frames = (int64_t) padded.size() / hop_;
    const int64_t start = last < 0 ? 0 : std::max<int64_t>(0, frames - last);
    std::vector<float> latent((size_t) ((frames - start) * latent_dim_));
    if (start == frames) return latent;
    // The windows stand at multiples of kWindow whatever `last` is, as a residual unit takes its DFT's blocks from the
    // start of what it is given: a frame's last bits follow from where its window starts.
    const int64_t first = start / kWindow * kWindow, available = frames - std::max<int64_t>(0, first - margin_);
    Workspace work = workspace(std::min(available, kWindow + 2 * margin_) * hop_);
    for (int64_t a = first; a < frames; a += kWindow) {
        const int64_t b = std::min(frames, a + kWindow), kept = std::max(a, start);
        const int64_t from = std::max<int64_t>(0, a - margin_), to = std::min(frames, b + margin_);
        const std::vector<float> got = encode_window(padded.data() + from * hop_, (to - from) * hop_, work);
        std::copy(got.begin() + (kept - from) * latent_dim_, got.begin() + (b - from) * latent_dim_, latent.begin() + (kept - start) * latent_dim_);
    }
    return latent;
}

}  // namespace irodori
