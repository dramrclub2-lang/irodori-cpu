#include "encoder.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "parallel.h"
#include "stages.h"

namespace irodori {

namespace {

constexpr int kResidualUnits = 3;
// The head, the encoder's first blocks, holds 87% of its activations (983 KB a frame in float32) and most of its
// multiply-adds, and reads 129 samples past its own: it runs in chunks of kChunk frames, each on one thread and in its
// cache, and only the blocks after it on whole windows. It advances kStep frames at a time, which 2, 3, 4, 6 and 8
// threads share evenly.
constexpr size_t kHeadBlocks = 2;
constexpr int64_t kChunk = 4, kStep = 96;
static_assert(kStep % kChunk == 0);

thread_local Pages<float> t_head[2];

}  // namespace

CodecEncoder::CodecEncoder(const Gguf & model, const Kernels & kernels) : m_(model), k_(kernels_at(kernels, Precision::F32)) {
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    rates_ = m_.ints("irodori-tts.codec.encoder_rates");
    if (rates_.size() <= kHeadBlocks) throw std::runtime_error("the encoder has too few blocks");
    add_conv("codec.enc.conv_in");
    if (convs_.at("codec.enc.conv_in").in != 1) throw std::runtime_error("the encoder does not take mono audio");
    int64_t channels = convs_.at("codec.enc.conv_in").out, head_stride = 1;
    for (size_t b = 0; b < rates_.size(); b++) {
        const std::string blk = "codec.enc.blk." + std::to_string(b);
        for (int j = 0; j < kResidualUnits; j++) {
            const std::string res = blk + ".res." + std::to_string(j);
            add_conv(res + ".conv1", CodecConv::Use::Residual);
            add_conv(res + ".conv2");
            const CodecConv & first = convs_.at(res + ".conv1"), & second = convs_.at(res + ".conv2");
            if (first.in != channels || first.out != second.in || second.out != channels || second.k != 1) {
                throw std::runtime_error(res + " does not fit the encoder block");
            }
        }
        if (rates_[b] <= 0 || rates_[b] % 2 != 0) throw std::runtime_error("the encoder's rates must be even, as its strided convolutions pad by half");
        add_down(blk + ".down", rates_[b]);
        const CodecConv & down = convs_.at(blk + ".down");
        if (down.in != rates_[b] * channels) throw std::runtime_error(blk + " does not fit the encoder's stride");
        channels = down.out;
        if (b < kHeadBlocks) {
            head_stride *= rates_[b];
            head_out_ = channels;
        }
    }
    if (hop_ % head_stride != 0) throw std::runtime_error("the encoder's rates do not divide its hop");
    head_rows_ = hop_ / head_stride;
    add_conv("codec.enc.conv_out");
    // The samples past its own that the first `blocks` blocks read for an output that is read `rows` rows past its own.
    // A stride s spans s extra samples, half on each side. A dilated width k adds (k - 1) d / 2 on each side.
    auto reach = [&](size_t blocks, int64_t rows) {
        for (size_t b = blocks; b-- > 0;) {
            rows = rows * rates_[b] + rates_[b] / 2;
            for (int j = 0, d = 1; j < kResidualUnits; j++, d *= 3) {
                const std::string res = "codec.enc.blk." + std::to_string(b) + ".res." + std::to_string(j);
                rows += (convs_.at(res + ".conv1").k - 1) * d / 2;
            }
        }
        return rows + (convs_.at("codec.enc.conv_in").k - 1) / 2;
    };
    // On v5 the whole reaches 9,953 samples past a frame, or 6 frames on each side of the window, taken as whole chunks.
    const int64_t beyond = reach(rates_.size(), (convs_.at("codec.enc.conv_out").k - 1) / 2);
    margin_ = (beyond + kChunk * hop_ - 1) / (kChunk * hop_) * kChunk;
    if (2 * margin_ > kStep) throw std::runtime_error("the encoder reads too far past a frame");
    head_halo_ = (reach(kHeadBlocks, 0) + head_stride - 1) / head_stride * head_stride;
    const Tensor & mean = m_.tensor("codec.bottleneck.mean.weight"), & bias = m_.tensor("codec.bottleneck.mean.bias");
    CodecConv & c = convs_["codec.bottleneck.mean"];
    c.in = mean.ne[0];
    c.out = mean.ne[1];
    c.k = 1;
    c.bias.assign(bias.f32(), bias.f32() + bias.elements());
    k_.pack({mean.type, mean.data, c.in, c.out, 1}, Format::F32, c.w);
    if (c.w.values != mean.data) m_.release(mean);
    if (c.out != latent_dim_) throw std::runtime_error("codec.bottleneck.mean does not give the latent");
    if (channels != convs_.at("codec.enc.conv_out").in || convs_.at("codec.enc.conv_out").out != c.in) {
        throw std::runtime_error("the encoder's last layers do not fit");
    }
}

void CodecEncoder::add_conv(const std::string & name, CodecConv::Use use) {
    if (m_.tensor(name + ".weight").type != DType::F32) throw std::runtime_error(name + ".weight is not F32");
    convs_.emplace(name, CodecConv(m_, k_, name, use));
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

Snake CodecEncoder::snake(const std::string & name) const {
    return {m_.tensor(name + ".alpha").f32(), m_.tensor(name + ".inv_alpha").f32()};
}

int64_t CodecEncoder::blocks_room(size_t from, size_t to, int64_t t) const {
    int64_t most = 0;
    for (size_t b = from; b < to; b++) {
        const CodecConv & down = convs_.at("codec.enc.blk." + std::to_string(b) + ".down");
        t /= rates_[b];
        most = std::max(most, (t + 1) * std::max(down.in, down.out));
    }
    return most;
}

float * CodecEncoder::run_blocks(size_t from, size_t to, float * x, float * work, int64_t & t) const {
    for (size_t b = from; b < to; b++) {
        const std::string blk = "codec.enc.blk." + std::to_string(b);
        const CodecConv & down = convs_.at(blk + ".down");
        const int64_t s = rates_[b], c = down.in / s, pad = s / 2 * c;
        ResidualUnit units[kResidualUnits];
        for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
            const std::string res = blk + ".res." + std::to_string(j);
            const CodecConv & first = convs_.at(res + ".conv1"), & second = convs_.at(res + ".conv2");
            units[j] = {snake(res + ".snake1"), &first.w, first.bias.data(), dilation, snake(res + ".snake2"), &second.w, second.bias.data(),
                        first.bins()};
        }
        if (k_.residual_units(x, t, units, kResidualUnits, work) == work) std::swap(x, work);
        const Snake pre = snake(blk + ".snake");
        std::fill_n(work, pad, 0.0f);
        k_.snake(x, work + pad, t, c, pre.alpha, pre.inv_alpha);
        std::fill_n(work + pad + t * c, pad, 0.0f);
        t /= s;
        // The padded input has t + 1 rows. The last output is discarded.
        k_.conv1d(work, t + 1, down.w, down.bias.data(), 1, x);
    }
    return x;
}

/** The multiply-adds of block b on t rows, and the rows of its output in t. */
double CodecEncoder::block_macs(size_t b, int64_t & t) const {
    const std::string blk = "codec.enc.blk." + std::to_string(b);
    double macs = 0;
    for (int j = 0, dilation = 1; j < kResidualUnits; j++, dilation *= 3) {
        const std::string res = blk + ".res." + std::to_string(j);
        macs += convs_.at(res + ".conv1").macs(t, dilation) + convs_.at(res + ".conv2").macs(t);
    }
    t /= rates_[b];
    return macs + convs_.at(blk + ".down").macs(t);
}

void CodecEncoder::encode_head(const std::vector<float> & samples, int64_t from, int64_t to, float * rows) const {
    const CodecConv & input = convs_.at("codec.enc.conv_in");
    const int64_t total = (int64_t) samples.size(), frame = head_rows_ * head_out_, stride = hop_ / head_rows_;
    const int64_t longest = kChunk * hop_ + 2 * head_halo_;
    const int64_t room = std::max(longest * input.out, blocks_room(0, kHeadBlocks, longest));
    parallel_for((to - from + kChunk - 1) / kChunk, [&](int64_t i) {
        for (auto & b : t_head) {
            if (!b) b = allocate_pages<float>((size_t) room);
        }
        const int64_t f0 = from + i * kChunk, f1 = std::min(to, f0 + kChunk);
        const int64_t lo = std::max<int64_t>(0, f0 * hop_ - head_halo_), hi = std::min(total, f1 * hop_ + head_halo_);
        int64_t t = hi - lo;
        k_.conv1d(samples.data() + lo, t, input.w, input.bias.data(), 1, t_head[0].get());
        const float * y = run_blocks(0, kHeadBlocks, t_head[0].get(), t_head[1].get(), t) + (f0 * hop_ - lo) / stride * head_out_;
        std::copy_n(y, (f1 - f0) * frame, rows + i * kChunk * frame);
    });
    // Without the chunks' halos, as the decoder counts its chunks.
    int64_t t = (to - from) * hop_;
    double macs = input.macs(t);
    for (size_t b = 0; b < kHeadBlocks; b++) macs += block_macs(b, t);
    count_macs(macs);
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
    const CodecConv & output = convs_.at("codec.enc.conv_out"), & mean = convs_.at("codec.bottleneck.mean");
    const Snake pre = snake("codec.enc.snake");
    const int64_t frame = head_rows_ * head_out_, kept = 2 * margin_;
    // Use the largest window from the start. Growing two buffers after the first, shorter window left another
    // 100 MiB resident on macOS even after the old buffers had been freed.
    const int64_t longest = std::min(frames, kStep + kept);
    const size_t room = (size_t) std::max({longest * frame, blocks_room(kHeadBlocks, rates_.size(), longest * head_rows_), longest * output.out});
    Pages<float> a = allocate_pages<float>(room), b = allocate_pages<float>(room);
    std::vector<float> shared;  // the head's output for a window's last frames, which the next window reads too
    // A window ends margin_ frames past the last one it gives, at a multiple of kStep. The windows and the head's chunks
    // stand there whatever `last` is, as a residual unit takes its DFT's blocks from the start of what it is given: a
    // frame's last bits follow from where its chunk and its window start.
    int64_t done = start;
    for (int64_t step = (start + margin_) / kStep * kStep; done < frames; step += kStep) {
        const int64_t from = std::max<int64_t>(0, step - kept), to = std::min(frames, step + kStep);
        const int64_t end = to == frames ? frames : to - margin_;
        float * x = a.get(), * work = b.get();
        std::copy(shared.begin(), shared.end(), x);
        encode_head(padded, from + (int64_t) shared.size() / frame, to, x + shared.size());
        if (to < frames) shared.assign(x + (to - kept - from) * frame, x + (to - from) * frame);

        int64_t t = (to - from) * head_rows_, rows = t;
        x = run_blocks(kHeadBlocks, rates_.size(), x, work, t);
        work = x == a.get() ? b.get() : a.get();
        k_.snake(x, x, t, output.in, pre.alpha, pre.inv_alpha);
        k_.conv1d(x, t, output.w, output.bias.data(), 1, work);
        k_.conv1d(work, t, mean.w, mean.bias.data(), 1, x);
        std::copy(x + (done - from) * latent_dim_, x + (end - from) * latent_dim_, latent.begin() + (done - start) * latent_dim_);
        done = end;
        double macs = output.macs(t) + mean.macs(t);
        for (size_t i = kHeadBlocks; i < rates_.size(); i++) macs += block_macs(i, rows);
        count_macs(macs);
    }
    parallel_each([](int64_t) {
        for (auto & h : t_head) h.reset();
    });
    return latent;
}

}  // namespace irodori
