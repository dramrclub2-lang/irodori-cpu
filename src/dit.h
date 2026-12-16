#pragma once

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "linear.h"

namespace irodori {

enum class Flow { Rf, MeanFlow, Pdd };
Flow flow_of(const Gguf & model);

/**
 * What a sentence's DiT attends to besides the latent, rows of states: the text [T, 512]; v5's text without its tags,
 * for the guidance's branch that leaves them out; the speaker [R, 768] and the noise that takes its place in a branch of
 * the guidance in noise mode; the voice caption and the style [C, 512]; and a continuation's speech before it, the
 * prefix encoder's states [P, 768] of its patches of `prefix_patch` frames, whose last frame the latent's first follows
 * at `target_start`. A request without one has none of its rows.
 */
struct Conditions {
    std::vector<float> text, untagged, speaker, speaker_noise, caption, style, prefix;
    int64_t text_tokens = 0, untagged_tokens = 0, speaker_tokens = 0, caption_tokens = 0, style_tokens = 0, prefix_tokens = 0;
    int64_t prefix_patch = 0, target_start = 0;
};

/**
 * What one latent of the DiT's batch attends to besides itself. RF's guidance runs the latent again without the text,
 * with the text without its tags, without the speaker or with noise in its place, without the caption or without the
 * style; a branch leaves a condition out by not attending to its keys, as the runtime's masks make it.
 */
struct Branch {
    enum class Speaker { Kept, Left, Noise };
    bool text = true;
    bool tags = true;
    Speaker speaker = Speaker::Kept;
    bool caption = true;
    bool style = true;
};

/** The factor of the speaker's keys and values in the first `layers` blocks, as the runtime's speaker_kv_scale applies it. */
struct SpeakerScale {
    float factor = 1;
    int layers = 0;
};

/**
 * Irodori-TTS v5's DiT: the velocity of the latent at time t for each branch of a step's batch.
 */
class Dit {
public:
    Dit(const Gguf & model, const Kernels & kernels);

    bool meanflow() const { return flow_ == Flow::MeanFlow; }
    bool guided() const { return flow_ == Flow::Rf; }

    struct Step {
        float t, delta;  // Only MeanFlow conditions on the interval delta.
        int index = 0;   // Only PDD has an output head per step.
    };

    /**
     * A sentence's keys and values of each condition in every block, which no step changes, and the frame the latent
     * starts at. The first continuation loads the projections of the prefix.
     */
    struct Prepared {
        enum Section { Text, Untagged, Speaker, SpeakerNoise, Caption, Style, Prefix, Sections };
        struct Block {
            std::vector<float> k[Sections], v[Sections];  // [tokens, dim] each
        };
        int64_t tokens[Sections] = {};
        int64_t target_start = 0;
        std::vector<Block> blocks;
    };
    Prepared prepare(const Conditions & c);

    /** Called with each block's output [branches * S, dim], for checks. */
    using Block = std::function<void(int block, const std::vector<float> & x)>;

    /**
     * The velocity [branches * S, 32] of x[S, 32] for each of `branches`, with the speaker's keys and values, or the
     * noise's in their place, scaled by `scale`.
     */
    std::vector<float> velocity(const std::vector<float> & x, int64_t frames, Step step, const Prepared & p,
                                const std::vector<Branch> & branches, const SpeakerScale & scale = {}, const Block & block = nullptr);

    /** The time condition, [3 * dim], for checks. */
    std::vector<float> condition(float t, float delta) const;

    int64_t dim() const { return dim_; }

private:
    /** Per block, at one time: the attention's and the FFN's shift, scale and tanh'd gate, [dim] each. */
    struct Modulation {
        std::vector<float> attn_shift, attn_scale, attn_gate, ffn_shift, ffn_scale, ffn_gate;
    };

    const std::vector<Modulation> & modulation(float t, float delta);

    const Gguf & m_;
    const Kernels & k_;
    Flow flow_;
    int64_t dim_, heads_, layers_, timestep_dim_, latent_dim_;
    float eps_, theta_;
    Linears linears_;
    std::map<std::pair<float, float>, std::vector<Modulation>> modulations_;
    // A continuation's projections of the prefix, loaded by the first: a Linears of the Dit's own, since linears_ is
    // shared with the Dits of the syntheses beside it (--parallel), which read it while this one would add to it.
    std::optional<Linears> prefix_;
    int64_t rope_frames_ = 0, rope_start_ = 0;
    std::vector<float> rope_;  // cached interleaved [cos, sin] pairs for frames [rope_start_, rope_start_ + rope_frames_), head_dim
    // Step work buffers kept between steps and sentences to avoid faulting ~15 MB of pages per step.
    std::vector<float> buf_y_, buf_h_, buf_q_, buf_k_, buf_v_, buf_g_, buf_a_, buf_u_;
};

}  // namespace irodori
