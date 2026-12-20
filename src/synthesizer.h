#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "codec.h"
#include "dit.h"
#include "duration.h"
#include "encoder.h"
#include "gguf.h"
#include "fast-decoder.h"
#include "kernels.h"
#include "sampler.h"
#include "speaker.h"
#include "stages.h"
#include "text-encoder.h"

namespace irodori {

/** A voice: the speaker condition [tokens, dim] the model speaks in, or none for the runtime's no_ref. */
struct Voice {
    std::vector<float> speaker;
    int64_t tokens = 0;
};

/**
 * The official runtime's cut where a sampled latent goes flat (find_flattening_point()): the first frame from which
 * `window` frames, zeros past the end, have a standard deviation under `std_threshold` and a mean within
 * `mean_threshold` of zero. A request that keeps the tail is not cut.
 */
struct TailCut {
    bool keep = false;
    int window = 0;
    float std_threshold = 0, mean_threshold = 0;
};

/**
 * The speech a continuation follows: its mono samples at `sample_rate`, any rate, or, for the checks, the latent [frames,
 * 32] the codec's encoder gives of them.
 */
struct Preceding {
    std::vector<float> samples;
    int sample_rate = 0;
    std::vector<float> latent;
};

struct Request {
    std::string text;
    /** The words of the speech the request continues (original_text), which the model reads before the text. */
    std::string original_text;
    /** The speech the request continues, or none; it and original_text go together. */
    std::shared_ptr<const Preceding> preceding;
    /** The voice caption, which describes the voice of a request without a reference. */
    std::string caption;
    /** The style caption, the request's instructions: the way of speaking. */
    std::string style;
    uint64_t seed = 0;
    int steps = 0;  // 0 for the model's default
    LengthOptions length;
    std::optional<Guidance> guidance;  // none for the model's own; only RF takes guidance
    std::optional<TailCut> tail;       // none for the model's own
    bool native_rate = false;  // keep the fast decoder at 24 kHz where the output accepts it
    std::string decoder = kOwnDecoder;  // the codec's (codec_decoder), one of the synthesizer's decoders()
    /** The sampler's noise [frames, 32] and, in noise mode, the speaker's draw, instead of the seed's (for checks). */
    std::vector<float> noise, speaker_draw;
    /** May be called on any thread. Once true, stop the request and discard its remaining samples. */
    std::function<bool()> cancelled;
};

/** Configures glibc malloc arenas/trimming for low-memory mode; call before spawning worker threads. */
void configure_low_memory_allocator();

/**
 * Irodori-TTS v5-Small and its distillations from a text to its 48 kHz samples, in one pass: the text, caption and style
 * conditions, the predicted or fixed length, a continuation's preceding speech, the sampler, the tail cut and the codec,
 * which decodes only up to its reach past the cut.
 */
class Synthesizer {
public:
    /** `kernels` the set, run f32 by the encoders and the duration predictor; the DiT and the codec at `p`. */
    Synthesizer(const Gguf & model, const Kernels & kernels, const Precisions & p, bool low_memory = false, std::string fast_path = {});

    /**
     * A synthesizer that multiplies `base`'s packed weights and keeps its own buffers, caches and speaker encoder, so
     * that it synthesizes beside `base` and its other lanes, each on a thread of its own (--parallel). `base` must
     * outlive it; with low memory each builds its stages as it runs them, as `base` does.
     */
    Synthesizer(const Synthesizer & base);
    Synthesizer & operator=(const Synthesizer &) = delete;

    /** The voice of a voice file as `speech voice` writes it: a reference's latent, or a speaker condition itself. */
    Voice load_voice(const std::string & path) const;
    Voice voice_from_latent(const std::vector<float> & latent) const;
    /** Frees the speaker encoder once all voices are loaded; a later latent voice reloads it on demand. */
    void release_speaker_encoder();

    struct Result {
        std::vector<float> samples;
        int frames = 0;
        int64_t tokens = 0;
        double text_seconds = 0, sampling_seconds = 0, codec_seconds = 0;  // text_seconds through the DiT's prepare
        StageCounts stages;
    };

    /** Called with the speech's samples in order as the codec decodes them, on any of the threads. */
    using Audio = std::function<void(const float * samples, int64_t n)>;

    /**
     * The speech of `r` in `voice`; a request the runtime would refuse throws RequestError naming the option. `send`,
     * when given, has the samples as they are decoded, before synthesize returns them all.
     *
     * A continuation, as the official runtime's continuation_wav and original_text, reads the original text and the text
     * joined, and attends to the prefix encoder's states of the most recent preceding speech that fits the training clip
     * with the new; the codec decodes the new latent after the last second of that speech, which it leaves out of the
     * audio. The first continuation builds the codec's encoder, the prefix encoder and the DiT's projections of the
     * prefix, which are kept, or with low memory freed after the request; the first request of a distilled decoder
     * builds that decoder in the same way.
     */
    Result synthesize(const Request & r, const Voice & voice, const Audio & send = nullptr);

    /** Whether the model continues preceding speech (irodori-tts.prefix_condition). */
    bool continues() const { return continues_; }

    /** The decoders of the codec that a request chooses from, its own first (codec_decoders()). */
    const std::vector<std::string> & decoders() const { return decoders_; }
    bool supports_fast_decoder() const { return sample_rate_ == 48000 && codec_hop_ == 1920 && latent_dim_ == 32; }

    int output_rate(const Request & r) const { return r.native_rate && r.decoder == kFastDecoder ? 24000 : sample_rate_; }
    bool low_memory() const { return low_memory_; }
    int sample_rate() const { return sample_rate_; }
    bool guided() const { return sampler_config_.flow == Flow::Rf; }
    bool fixed_steps() const { return sampler_config_.flow == Flow::Pdd; }
    bool has_caption() const { return text_.has(Condition::Caption); }
    bool has_style() const { return text_.has(Condition::Style); }
    bool has_tags() const { return tags_; }
    const Guidance & default_guidance() const { return sampler_config_.guidance; }
    const TailCut & default_tail() const { return tail_; }
    int default_steps() const { return sampler_config_.default_steps; }

private:
    struct CachedCondition {
        std::vector<float> state;
        int64_t tokens = 0;
    };
    struct ConditionCache {
        std::map<std::string, CachedCondition> entries;
        std::deque<std::string> order;
        const CachedCondition * find(const std::string & key) const;
        void put(const std::string & key, CachedCondition value);
    };

    /**
     * The last `last` frames of the latent of a continuation's preceding speech, as the runtime's
     * load_continuation_latent() encodes the whole of it, and the frames of the whole.
     */
    std::vector<float> encode_history(const Preceding & preceding, const std::function<int64_t(int64_t total)> & last, int64_t & total);

    /** The decoder `name`, built where this synthesizer does not hold it yet. */
    Codec & codec(const std::string & name);

    const Gguf & m_;
    const Kernels & k_;
    const Kernels dit_k_, codec_k_;
    bool low_memory_ = false;
    TextEncoder text_;
    mutable std::optional<LatentEncoder> speaker_;
    std::optional<LatentEncoder> prefix_;
    std::optional<CodecEncoder> encoder_;
    std::optional<Duration> duration_;
    std::optional<Dit> dit_;
    std::optional<Sampler> sampler_;
    std::optional<Codec> codec_;
    std::vector<std::string> decoders_;
    std::map<std::string, Codec> distilled_;  // those asked for so far, each lane's its own
    std::string fast_path_;
    std::optional<FastDecoder> fast_;
    SamplerConfig sampler_config_;
    LengthLimits length_limits_;
    int sample_rate_ = 0, codec_hop_ = 0;
    ConditionCache caption_cache_, style_cache_;
    TailCut tail_;
    std::string caption_prefix_, style_prefix_;
    int64_t caption_max_tokens_ = 0, style_max_tokens_ = 0, speaker_dim_ = 0;
    int latent_dim_;
    bool tags_, continues_ = false;
    // The history a continuation keeps, the training clip it shares with the new speech, the frames of it the codec
    // decodes before the new, and its loudness.
    int64_t prefix_max_frames_ = 0, clip_frames_ = 0, decode_frames_ = 0;
    double prefix_lufs_ = 0;
};

}  // namespace irodori
