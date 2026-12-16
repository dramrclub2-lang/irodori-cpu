#pragma once

#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"

namespace irodori {

/** The decoder of Semantic-DACVAE-Japanese-32dim: a latent of 25 frames a second to 48 kHz samples. */
class Codec {
public:
    Codec(const Gguf & model, const Kernels & kernels);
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
    struct Conv {
        Packed w;  // its format and shape alone when the spectrum holds it
        std::vector<Packed> spectrum;
        std::vector<std::vector<float>> spectrum_values;  // the bins' values, where a set reads them in place
        std::vector<float> bias;
        int64_t in, out, k;
    };
    struct SnakeParams {
        std::vector<float> alpha, inv_alpha;
    };

    void add_conv(const std::string & name, bool residual = false);
    double conv1_macs(const Conv & c, int64_t t, int64_t dilation) const;
    void add_snake(const std::string & name);
    const Conv & conv(const std::string & name) const;
    Snake snake(const std::string & name) const;

    const Gguf & m_;
    const Kernels & k_;
    int latent_dim_, hop_, sample_rate_, reach_ = 0;
    std::vector<int64_t> rates_;
    size_t split_block_ = 0;
    std::vector<int64_t> halo_in_;  // halo needed in input frames of each block (and conv_out at rates_.size())
    // A copy shares the packed weights and keeps buffers of its own, so that copies decode beside each other
    // (--parallel).
    struct Weights {
        std::map<std::string, Conv> convs;
        std::map<std::string, SnakeParams> snakes;
    };
    std::shared_ptr<Weights> weights_ = std::make_shared<Weights>();
    mutable Pages<float> buffers_[2];  // decode's, [kept_] each
    mutable int64_t kept_ = 0;
};

}  // namespace irodori
