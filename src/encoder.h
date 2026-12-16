#pragma once

#include <map>
#include <string>
#include <vector>

#include "codec-conv.h"
#include "gguf.h"
#include "kernels.h"

namespace irodori {

// The encoder of Semantic-DACVAE-Japanese-32dim to its posterior mean, which the official runtime takes as a
// reference's latent: 48 kHz samples to 25 frames a second.
class CodecEncoder {
public:
    CodecEncoder(const Gguf & model, const Kernels & kernels);

    // The latent [frames, 32] of mono audio at sample_rate(): padded at the end by reflection to whole frames, as the
    // runtime pads it, and encoded in windows with enough frames around each that the result is that of the whole. With
    // `last`, only its last `last` frames, from the windows that hold them, the same values.
    std::vector<float> encode(const std::vector<float> & audio, int64_t last = -1) const;

    int sample_rate() const { return sample_rate_; }
    int hop() const { return hop_; }
    int latent_dim() const { return latent_dim_; }

private:
    void add_conv(const std::string & name, CodecConv::Use use = CodecConv::Use::Plain);
    void add_down(const std::string & name, int64_t stride);
    Snake snake(const std::string & name) const;
    // Blocks `from` to `to` of x[t, channels], with a second buffer like x: the one that holds their output, its rows in t.
    float * run_blocks(size_t from, size_t to, float * x, float * work, int64_t & t) const;
    // The values each of those two buffers holds at most.
    int64_t blocks_room(size_t from, size_t to, int64_t t) const;
    double block_macs(size_t b, int64_t & t) const;
    // The head's output for the frames `from` to `to` of the samples, head_rows_ rows a frame.
    void encode_head(const std::vector<float> & samples, int64_t from, int64_t to, float * rows) const;

    const Gguf & m_;
    const Kernels k_;  // in f32 at every precision
    int latent_dim_, hop_, sample_rate_;
    int64_t margin_;
    std::vector<int64_t> rates_;
    int64_t head_rows_, head_out_;  // the rows and channels of a frame of the head's output
    int64_t head_halo_;             // the samples a chunk of the head reads past each side, whole rows of its output
    std::map<std::string, CodecConv> convs_;
};

}  // namespace irodori
