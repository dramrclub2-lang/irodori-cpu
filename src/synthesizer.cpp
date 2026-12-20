#include "synthesizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include "audio/pcm.h"
#include "error.h"
#include "loudness.h"
#include "parallel.h"
#include "resample.h"
#include "text-normalizer.h"

namespace irodori {

namespace {

constexpr size_t kMaxCaptionCache = 8;

void trim_memory() {
#if defined(__GLIBC__)
    malloc_trim(0);
#endif
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/** find_flattening_point(): the first frame from which the window is flat, or the number of frames when none is. */
int flattening_point(const TailCut & cut, const std::vector<float> & x, int frames, int latent_dim) {
    for (int i = 0; i < frames; i++) {
        double sum = 0, squares = 0;
        for (int f = i; f < i + cut.window; f++) {
            for (int d = 0; d < latent_dim; d++) {
                const double v = f < frames ? x[(size_t) f * latent_dim + d] : 0.0;
                sum += v;
                squares += v * v;
            }
        }
        const double count = (double) cut.window * latent_dim, mean = sum / count;
        const double deviation = std::sqrt(std::max(0.0, squares / count - mean * mean));
        if (deviation < cut.std_threshold && std::fabs(mean) < cut.mean_threshold) return i;
    }
    return frames;
}

}  // namespace

void configure_low_memory_allocator() {
#if defined(__GLIBC__)
    mallopt(M_ARENA_MAX, 1);
    mallopt(M_TRIM_THRESHOLD, 4096);
    mallopt(M_MMAP_THRESHOLD, 16384);
    mallopt(M_TOP_PAD, 0);
#endif
}

const Synthesizer::CachedCondition * Synthesizer::ConditionCache::find(const std::string & key) const {
    const auto it = entries.find(key);
    return it == entries.end() ? nullptr : &it->second;
}

void Synthesizer::ConditionCache::put(const std::string & key, CachedCondition value) {
    if (entries.count(key) == 0) {
        if (order.size() >= kMaxCaptionCache) {
            entries.erase(order.front());
            order.pop_front();
        }
        order.push_back(key);
    }
    entries[key] = std::move(value);
}

Synthesizer::Synthesizer(const Gguf & model, const Kernels & kernels, const Precisions & p, bool low_memory, std::string fast_path)
    : m_(model), k_(kernels), dit_k_(kernels_at(kernels, p.dit, p.attention)), codec_k_(kernels_at(kernels, p.codec)),
      low_memory_(low_memory), text_(model, kernels, low_memory), fast_path_(std::move(fast_path)) {
    decoders_ = codec_decoders(m_);
    sampler_config_ = read_sampler_config(m_);
    length_limits_ = read_length_limits(m_);
    sample_rate_ = (int) m_.u64("speech.sample_rate");
    codec_hop_ = (int) m_.u64("irodori-tts.codec.hop_length");
    latent_dim_ = (int) m_.u64("irodori-tts.latent_dim");
    if (std::find(decoders_.begin(), decoders_.end(), kFastDecoder) != decoders_.end())
        throw std::runtime_error("fast-24k is reserved for the separate LFM decoder");
    if (!fast_path_.empty() && sample_rate_ == 48000 && codec_hop_ == 1920 && latent_dim_ == 32) decoders_.push_back(kFastDecoder);
    speaker_dim_ = (int64_t) m_.u64("irodori-tts.speaker.dim");
    tail_.window = (int) m_.u64("irodori-tts.tail.window");
    tail_.std_threshold = (float) m_.f64("irodori-tts.tail.std_threshold");
    tail_.mean_threshold = (float) m_.f64("irodori-tts.tail.mean_threshold");
    tags_ = m_.boolean("irodori-tts.text.tags");
    if (has_caption()) {
        caption_prefix_ = m_.str("irodori-tts.caption.prefix");
        caption_max_tokens_ = (int64_t) m_.u64("irodori-tts.caption.max_tokens");
    }
    if (has_style()) {
        style_prefix_ = m_.str("irodori-tts.style.prefix");
        style_max_tokens_ = (int64_t) m_.u64("irodori-tts.style.max_tokens");
    }
    if (!m_.boolean("irodori-tts.duration.null_speaker")) throw std::runtime_error("the model has no null speaker, which the voice none speaks with");
    continues_ = m_.boolean("irodori-tts.prefix_condition");
    if (continues_) {
        prefix_max_frames_ = (int64_t) m_.u64("irodori-tts.prefix.max_frames");
        clip_frames_ = (int64_t) m_.u64("irodori-tts.prefix.clip_frames");
        decode_frames_ = (int64_t) m_.u64("irodori-tts.prefix.decode_frames");
        prefix_lufs_ = m_.f64("irodori-tts.prefix.lufs");
    }
    if (!low_memory_) {
        duration_.emplace(model, kernels);
        dit_.emplace(model, dit_k_);
        sampler_.emplace(*dit_, model);
        codec_.emplace(model, codec_k_);
    }
}

Synthesizer::Synthesizer(const Synthesizer & base)
    : m_(base.m_), k_(base.k_), dit_k_(base.dit_k_), codec_k_(base.codec_k_), low_memory_(base.low_memory_), text_(base.text_),
      duration_(base.duration_), dit_(base.dit_), codec_(base.codec_), decoders_(base.decoders_), fast_path_(base.fast_path_),
      sampler_config_(base.sampler_config_), length_limits_(base.length_limits_), sample_rate_(base.sample_rate_),
      codec_hop_(base.codec_hop_), tail_(base.tail_),
      caption_prefix_(base.caption_prefix_), style_prefix_(base.style_prefix_), caption_max_tokens_(base.caption_max_tokens_),
      style_max_tokens_(base.style_max_tokens_), speaker_dim_(base.speaker_dim_), latent_dim_(base.latent_dim_), tags_(base.tags_),
      continues_(base.continues_), prefix_max_frames_(base.prefix_max_frames_), clip_frames_(base.clip_frames_),
      decode_frames_(base.decode_frames_), prefix_lufs_(base.prefix_lufs_) {
    if (dit_) sampler_.emplace(*dit_, m_);
}

void Synthesizer::release_speaker_encoder() {
    speaker_.reset();
    if (low_memory_) {
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
}

Voice Synthesizer::voice_from_latent(const std::vector<float> & latent) const {
    if (!speaker_) speaker_.emplace(m_, k_, "speaker");
    Voice v;
    v.speaker = speaker_->encode(latent);
    v.tokens = (int64_t) v.speaker.size() / speaker_->dim();
    return v;
}

Voice Synthesizer::load_voice(const std::string & path) const {
    const Gguf file(path);
    if (file.str("irodori-tts-voice.codec_sha256") != m_.str("irodori-tts.codec.sha256")) {
        throw std::runtime_error(path + " was made with another codec than the model's");
    }
    if (file.str("irodori-tts-voice.source") == "embedding") {
        const Tensor & t = file.tensor("speaker");
        if (t.ne.size() != 2 || t.ne[0] != speaker_dim_) throw std::runtime_error(path + "'s speaker condition does not fit the model");
        Voice v;
        v.speaker.assign(t.f32(), t.f32() + t.elements());
        v.tokens = t.ne[1];
        return v;
    }
    const Tensor & t = file.tensor("latent");
    if (t.ne.size() != 2 || t.ne[0] != latent_dim_) throw std::runtime_error(path + "'s latent does not fit the model");
    return voice_from_latent(std::vector<float>(t.f32(), t.f32() + t.elements()));
}

Codec & Synthesizer::codec(const std::string & name) {
    if (name != kOwnDecoder) return distilled_.try_emplace(name, m_, codec_k_, name).first->second;
    if (!codec_) codec_.emplace(m_, codec_k_);
    return *codec_;
}

std::vector<float> Synthesizer::encode_history(const Preceding & p, const std::function<int64_t(int64_t)> & last, int64_t & total) {
    if (!p.latent.empty()) {
        total = (int64_t) p.latent.size() / latent_dim_;
        return std::vector<float>(p.latent.end() - (std::ptrdiff_t) (std::min(total, last(total)) * latent_dim_), p.latent.end());
    }
    // The runtime's codec.encode_waveform(): resampled to the codec's rate, brought to its loudness over the whole, and
    // encoded, of which only the frames the request reads are, at most the history the model keeps.
    const std::vector<float> audio = normalize_loudness(Resampler(p.sample_rate, sample_rate_)(p.samples), sample_rate_, prefix_lufs_);
    // The runtime pads the audio by reflection to whole frames, which needs more samples than the padding.
    if ((int64_t) audio.size() * 2 <= codec_hop_) {
        throw RequestError("invalid_argument", "the audio a continuation follows is " + std::to_string(audio.size()) + " samples at " +
                                                   std::to_string(sample_rate_) + " Hz, shorter than half a frame of the codec; give at least " +
                                                   std::to_string(codec_hop_ / 2 + 1),
                           "audio");
    }
    total = ((int64_t) audio.size() + codec_hop_ - 1) / codec_hop_;
    if (!encoder_) encoder_.emplace(m_, k_);
    return encoder_->encode(audio, last(total));
}

Synthesizer::Result Synthesizer::synthesize(const Request & r, const Voice & voice, const Audio & send) {
    if (r.cancelled && r.cancelled()) return {};
    // The request's settings, checked as speech.cpp's Synthesizer::check() checks them, before any work.
    const bool reference = voice.tokens > 0;
    if (r.guidance && !guided()) throw std::logic_error("a MeanFlow or PDD model takes no guidance");
    if (std::find(decoders_.begin(), decoders_.end(), r.decoder) == decoders_.end()) throw std::logic_error("the file holds no decoder " + r.decoder);
    const std::string caption = has_caption() ? caption_text(r.caption, caption_prefix_) : "";
    if (caption.empty() && !caption_text(r.caption, "").empty()) {
        throw RequestError("unsupported", "this model was not trained with voice captions; choose the voice with a reference, or leave out voice_caption",
                           "voice_caption");
    }
    if (!caption.empty() && reference) {
        throw RequestError("invalid_argument", "a voice caption describes the voice of a request without a reference; give voice none or leave out voice_caption",
                           "voice_caption");
    }
    const std::string style = has_style() ? caption_text(r.style, style_prefix_) : "";
    // A continuation takes its audio and the text of it together, as speech.cpp's request and Synthesizer::check()
    // take them.
    const bool continuation = r.preceding != nullptr;
    if (continuation && !continues_) throw RequestError("unsupported", "this model continues no speech; give it a text alone", "audio");
    if (!continuation && !r.original_text.empty()) {
        throw RequestError("invalid_argument",
                           "original_text is the text of the audio the speech continues; give that audio as well, or leave out original_text", "audio");
    }
    if (continuation) {
        if (r.preceding->samples.empty() && r.preceding->latent.empty()) throw RequestError("invalid_argument", "the audio has no samples; give at least one", "audio");
        if (r.preceding->latent.empty()) {
            try {
                Resampler(r.preceding->sample_rate, sample_rate_);
            } catch (const std::invalid_argument & e) {
                throw RequestError("invalid_argument", e.what(), "audio");
            }
        }
        if (r.original_text.empty()) throw RequestError("invalid_argument", "the speech continues the request's audio; give its text as original_text", "original_text");
        if (normalize_text(r.original_text).empty()) {
            throw RequestError("invalid_argument", "a continuation takes the text of the audio it follows; give original_text", "original_text");
        }
    }
    const TailCut tail = r.tail ? *r.tail : tail_;
    if (tail.keep) {
        const char * idle = tail.window != tail_.window                 ? "tail_window_size"
                            : tail.std_threshold != tail_.std_threshold   ? "tail_std_threshold"
                            : tail.mean_threshold != tail_.mean_threshold ? "tail_mean_threshold"
                                                                          : nullptr;
        if (idle) throw RequestError("invalid_argument", std::string("keep_tail leaves the tail uncut, so ") + idle + " has no effect; leave out one of them", idle);
    }
    const int steps = r.steps > 0 ? r.steps : sampler_config_.default_steps;
    check_length_options(length_limits_, r.length, continuation);
    const std::string normalized = normalize_text(r.text);
    if (normalized.empty()) throw RequestError("invalid_argument", "the text is empty after normalization; give a text to speak", "text");
    // A continuation's model reads the original text and the text joined, and the tags' branch that text without its tags.
    const std::string conditioned = continuation ? join_texts(r.original_text, r.text) : normalized;
    const std::optional<std::string> untagged = guided() && tags_ ? strip_tags(conditioned) : std::nullopt;
    const Guidance guidance = guided() ? Sampler::check(sampler_config_, r.guidance ? *r.guidance : sampler_config_.guidance, steps,
                                                       {reference, !caption.empty(), !style.empty(), untagged.has_value()})
                                       : Guidance{};

    Result out;
    auto t0 = std::chrono::steady_clock::now();
    std::optional<StageScope> scope(std::in_place, out.stages, Stage::Text);
    const std::vector<int32_t> own = text_.ids(normalized, text_.max_tokens(), "the text");
    out.tokens = (int64_t) own.size();
    const std::vector<int32_t> ids =
        continuation ? text_.ids(conditioned, text_.max_tokens(), "the original text and the text together", "original_text") : own;
    Conditions c;
    c.text = text_.encode(ids);
    if (r.cancelled && r.cancelled()) return {};
    c.text_tokens = (int64_t) ids.size();
    // The original text alone, whose frames a continuation's length leaves out, and the text alone, whose frames it
    // keeps at least.
    std::vector<int32_t> before;
    std::vector<float> before_state, own_state;
    if (continuation && !r.length.fixed()) {
        before = text_.ids(normalize_text(r.original_text), text_.max_tokens(), "the original text", "original_text");
        before_state = text_.encode(before);
        own_state = text_.encode(own);
    }
    if (untagged && Sampler::tags_guided(guidance)) {
        // The text without its tags, for the branch of the guidance that leaves them out.
        const std::vector<int32_t> u = text_.ids(*untagged, text_.max_tokens(), "the text without its tags");
        c.untagged = text_.encode(u);
        c.untagged_tokens = (int64_t) u.size();
    }
    // A caption is tokenized as it is written, after <s>, as the runtime's caption tokenizer takes it.
    if (!caption.empty()) {
        if (const CachedCondition * cached = low_memory_ ? caption_cache_.find(caption) : nullptr) {
            c.caption = cached->state;
            c.caption_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_c = text_.ids(caption, caption_max_tokens_, "the voice caption", "voice_caption");
            c.caption = text_.encode(ids_c, Condition::Caption);
            c.caption_tokens = (int64_t) ids_c.size();
            if (low_memory_) caption_cache_.put(caption, {c.caption, c.caption_tokens});
        }
    }
    if (!style.empty()) {
        if (const CachedCondition * cached = low_memory_ ? style_cache_.find(style) : nullptr) {
            c.style = cached->state;
            c.style_tokens = cached->tokens;
        } else {
            const std::vector<int32_t> ids_s = text_.ids(style, style_max_tokens_, "the style caption", "instructions");
            c.style = text_.encode(ids_s, Condition::Style);
            c.style_tokens = (int64_t) ids_s.size();
            if (low_memory_) style_cache_.put(style, {c.style, c.style_tokens});
        }
    }
    if (low_memory_) trim_memory();
    c.speaker = voice.speaker;
    c.speaker_tokens = voice.tokens;
    float predicted = 0;
    scope.emplace(out.stages, Stage::Duration);
    if (!duration_) duration_.emplace(m_, k_);
    if (!r.length.fixed()) {
        // The speaker's summary is its condition's first row, or the learned null speaker without a reference.
        const float * summary = reference ? voice.speaker.data() : nullptr;
        predicted = Duration::sum(duration_->token_frames(ids, c.text, summary, c.caption, c.style));
        // The runtime predicts a continuation's length from its text alone, which falls short of the speech the model
        // makes of it after the audio it follows: speech.cpp measured a paragraph's later sentences run past it and its
        // last go unspoken (CER 1.76% against 0.26%, v5-Small, 2026-12). Its length is the frames the predictor gives
        // the two texts joined, less those of the original text alone. That collapses where the two texts' speech nears
        // the predictor's 60 s: after 55 s of speech it gave 99 and 141 frames where the texts alone took 123 and 187,
        // and the CER rose to 53.9% from their 6.4% (v5-Small-MF, int8, 2026-12-16). The longer of the two is kept.
        if (continuation) {
            const float joined = predicted - Duration::sum(duration_->token_frames(before, before_state, summary, c.caption, c.style));
            predicted = std::max(joined, Duration::sum(duration_->token_frames(own, own_state, summary, c.caption, c.style)));
        }
    }
    const Length length = duration_->length(r.length, predicted, continuation);
    if (low_memory_) {
        duration_.reset();
        trim_memory();
    }
    out.frames = length.frames;
    if (r.cancelled && r.cancelled()) return {};

    // The most recent history the model keeps, and of it what fits the training clip with the new speech, as the
    // runtime's _load_history() and _crop_histories() keep them.
    // The latent's last frames that the prefix encoder and the codec read, the history.
    std::vector<float> history;
    int64_t context = 0;
    if (continuation) {
        scope.emplace(out.stages, Stage::History);
        int64_t kept = 0;
        const auto needed = [&](int64_t total) {
            const int64_t recent = std::min(total, prefix_max_frames_);
            kept = std::max<int64_t>(0, std::min(recent, clip_frames_ - length.frames));
            // The runtime decodes a continuation after the last second of its history, which the decoder's receptive
            // field reaches, and leaves that second out of the audio.
            context = std::min(recent, decode_frames_);
            return std::max(kept, context);
        };
        int64_t total = 0;
        history = encode_history(*r.preceding, needed, total);
        if (kept > 0) {
            if (!prefix_) prefix_.emplace(m_, k_, "prefix");
            c.prefix = prefix_->states(std::vector<float>(history.end() - (std::ptrdiff_t) (kept * latent_dim_), history.end()));
            c.prefix_tokens = (int64_t) c.prefix.size() / prefix_->dim();
            c.prefix_patch = prefix_->patch_size();
        }
        c.target_start = kept;
        if (low_memory_) {
            prefix_.reset();
            encoder_.reset();
            if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
            trim_memory();
        }
        if (r.cancelled && r.cancelled()) return {};
    }

    scope.emplace(out.stages, Stage::Prepare);
    const size_t n = (size_t) length.frames * latent_dim_, m = guidance.speaker_noise ? voice.speaker.size() : 0;
    std::vector<float> x = r.noise, draw = r.speaker_draw;
    if (x.empty()) {
        // The runtime draws the speaker's noise after the latent's from the same generator.
        x = gaussian_noise(r.seed, n + m);
        draw.assign(x.begin() + (std::ptrdiff_t) n, x.end());
        x.resize(n);
    }
    if (x.size() != n || draw.size() != m) throw std::runtime_error("the noise given does not have the length's frames, or its speaker noise the voice's size");
    if (guidance.speaker_noise) c.speaker_noise = speaker_noise(draw, voice.speaker);
    if (!dit_) {
        dit_.emplace(m_, dit_k_);
        sampler_.emplace(*dit_, m_);
    }
    const Dit::Prepared prepared = dit_->prepare(c);
    out.text_seconds = seconds_since(t0);

    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Sampling);
    x = sampler_->sample(prepared, std::move(x), length.frames, steps, guidance, c.untagged_tokens > 0, r.cancelled);
    if (low_memory_) {
        sampler_.reset();
        dit_.reset();
        if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
        trim_memory();
    }
    out.sampling_seconds = seconds_since(t0);
    if (r.cancelled && r.cancelled()) return {};

    int64_t samples = length.samples;
    if (!tail.keep) {
        const int flat = flattening_point(tail, x, length.frames, latent_dim_);
        if (flat > 0) samples = std::min(samples, (int64_t) flat * codec_hop_);
    }
    t0 = std::chrono::steady_clock::now();
    scope.emplace(out.stages, Stage::Codec);
    const bool fast = r.decoder == kFastDecoder;
    const int reach = fast ? FastDecoder::reach : codec(r.decoder).reach();
    // The samples before the cut depend on no frame beyond the decoder's reach past it.
    const int decoded = std::min(length.frames, (int) ((samples + codec_hop_ - 1) / codec_hop_) + reach);
    x.resize((size_t) decoded * latent_dim_);
    if (context > 0) x.insert(x.begin(), history.end() - (std::ptrdiff_t) (context * latent_dim_), history.end());
    if (fast) {
        if (!fast_) fast_.emplace(fast_path_, k_);
        out.samples = fast_->decode(x, r.cancelled);
        if (low_memory_) {
            fast_.reset();
            if (k_.release_scratch) parallel_each([&](int64_t) { k_.release_scratch(); });
            trim_memory();
        }
        if (r.cancelled && r.cancelled()) return {};
        out.samples.erase(out.samples.begin(), out.samples.begin() + context * FastDecoder::hop);
        out.samples.resize((size_t) ((samples + 1) / 2));
        if (!r.native_rate) out.samples = upsample_24k(out.samples, samples);
        if (send) send(out.samples.data(), (int64_t) out.samples.size());
        out.codec_seconds = seconds_since(t0);
        scope.reset();
        return out;
    }
    Codec & codec = this->codec(r.decoder);
    const int64_t skip = context * codec.hop();
    int64_t sent = 0, skipped = 0;
    Codec::Emit emit;
    if (send) {
        emit = [&](const float * p, int64_t n) {
            const int64_t drop = std::min(n, skip - skipped);
            skipped += drop;
            p += drop;
            n = std::min(n - drop, samples - sent);
            if (n > 0) send(p, n);
            sent += std::max<int64_t>(n, 0);
        };
    }
    out.samples = codec.decode(x, nullptr, emit, r.cancelled);
    if (skip > 0) out.samples.erase(out.samples.begin(), out.samples.begin() + (std::ptrdiff_t) std::min<int64_t>(skip, (int64_t) out.samples.size()));
    if (low_memory_) {
        codec.release_buffers();
        codec_.reset();
        distilled_.clear();
        trim_memory();
    }
    out.codec_seconds = seconds_since(t0);
    if (r.cancelled && r.cancelled()) return {};
    out.samples.resize((size_t) samples);
    scope.reset();
    return out;
}

}  // namespace irodori
