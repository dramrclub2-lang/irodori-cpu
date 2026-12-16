#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "codec-conv.h"
#include "gguf.h"
#include "kernels.h"

namespace irodori {

/** The codec's own decoder among the names a request chooses one by (codec_decoder). */
inline constexpr char kOwnDecoder[] = "original";

/** The decoders the file holds: the codec's own, then the distilled ones, of which an older file holds none. */
std::vector<std::string> codec_decoders(const Gguf & model);

/**
 * A decoder of Semantic-DACVAE-Japanese-32dim: a latent of 25 frames a second to 48 kHz samples. The distilled ones
 * have the layers and the rates of the codec's own with fewer channels.
 */
class Codec {
public:
    Codec(const Gguf & model, const Kernels & kernels, const std::string & decoder = kOwnDecoder);
    Codec(const Codec & other);

    /** Called with each stage's output, [T, C] time-major, for checks. */
    using Stage = std::function<void(const std::string & name, const float * x, int64_t t, int64_t c)>;

    /** Called with the samples in order as they are decoded, on any of the threads; the pieces make up decode's result. */
    using Emit = std::function<void(const float * samples, int64_t n)>;

    /** The samples of latent[frames, 32], decoded at once: frames * hop of them. One call at a time, as it keeps buffers. */
    std::vector<float> decode(const std::vector<float> & latent, const Stage & stage = nullptr, const Emit & emit = nullptr,
                              const std::function<bool()> & cancelled = nullptr) const;

    /** Frees the decoder's persistent buffers and per-thread chunk/kernel scratch. */
    void release_buffers();

    /** The latent frames on either side of a frame that its samples depend on. */
    int reach() const { return reach_; }

    int latent_dim() const { return latent_dim_; }
    int hop() const { return hop_; }
    int sample_rate() const { return sample_rate_; }

private:
    struct SnakeParams {
        std::vector<float> alpha, inv_alpha;
    };

    void add_conv(const std::string & name, CodecConv::Use use = CodecConv::Use::Plain);
    void upsample(const CodecConv & up, const Snake & s, int64_t rate, const float * x, int64_t t, float * work, float * y) const;
    void add_snake(const std::string & name);
    const CodecConv & conv(const std::string & name) const;
    Snake snake(const std::string & name) const;

    const Gguf & m_;
    const Kernels & k_;
    std::string prefix_;  // of the decoder's tensors
    int latent_dim_, hop_, sample_rate_, reach_ = 0;
    std::vector<int64_t> rates_;
    size_t split_block_ = 0;
    std::vector<int64_t> halo_in_;  // halo needed in input frames of each block (and conv_out at rates_.size())
    // A copy shares the packed weights and keeps buffers of its own, so that copies decode beside each other
    // (--parallel).
    struct Weights {
        std::map<std::string, CodecConv> convs;
        std::map<std::string, SnakeParams> snakes;
    };
    std::shared_ptr<Weights> weights_ = std::make_shared<Weights>();
    mutable Pages<float> buffers_[2];  // decode's, [kept_] each
    mutable int64_t kept_ = 0;
};

}  // namespace irodori
