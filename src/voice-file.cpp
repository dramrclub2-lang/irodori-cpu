#include "voice-file.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "encoder.h"
#include "gguf-writer.h"
#include "loudness.h"
#include "resample.h"
#include "wav.h"

namespace irodori {

double model_lufs(const Gguf & model) {
    return model.f64("irodori-tts.reference.lufs");
}

void make_voice_file(const Gguf & model, const Kernels & kernels, const VoiceRecipe & recipe, const std::string & path) {
    if (recipe.references.empty()) throw std::runtime_error("a voice needs at least one recording");
    const CodecEncoder encoder(model, kernels);
    const double max_seconds = model.f64("irodori-tts.reference.max_seconds");
    std::vector<float> latent, seconds;
    std::vector<int32_t> rates;
    for (const std::string & reference : recipe.references) {
        const Wav wav = read_wav(reference);
        std::vector<float> mono = wav.mono();
        const double length = (double) mono.size() / wav.sample_rate;
        if (length > max_seconds) {
            throw std::runtime_error(reference + " is " + std::to_string(length) + " s long; a reference is at most " + std::to_string(max_seconds) + " s");
        }
        std::vector<float> audio = Resampler(wav.sample_rate, encoder.sample_rate())(std::move(mono));
        audio = recipe.lufs ? normalize_loudness(audio, encoder.sample_rate(), *recipe.lufs) : bound_peak(std::move(audio));
        const std::vector<float> part = encoder.encode(audio);
        latent.insert(latent.end(), part.begin(), part.end());
        seconds.push_back((float) length);
        rates.push_back(wav.sample_rate);
    }
    // The runtime cuts the joined latent at the frames that hold max_ref_seconds.
    const int64_t most = (int64_t) std::ceil(max_seconds * encoder.sample_rate() / encoder.hop());
    const int64_t frames = (int64_t) latent.size() / encoder.latent_dim();
    if (frames > most) {
        throw std::runtime_error("the recordings are " + std::to_string(frames) + " frames of the codec together, and a voice takes at most " +
                                 std::to_string(most) + "; give shorter recordings");
    }
    GgufWriter w;
    w.str("general.architecture", "irodori-tts-voice");
    w.u32("speech.layout", 2);
    w.str("speech.requires", "0.8.0");
    w.str("irodori-tts-voice.source", "references");
    w.str("irodori-tts-voice.codec_sha256", model.str("irodori-tts.codec.sha256"));
    w.array("irodori-tts-voice.references.seconds", GgufWriter::kF32, seconds);
    w.array("irodori-tts-voice.references.sample_rates", GgufWriter::kI32, rates);
    w.boolean("irodori-tts-voice.normalized", recipe.lufs.has_value());
    if (recipe.lufs) w.f32("irodori-tts-voice.lufs", (float) *recipe.lufs);
    w.str("irodori-tts-voice.device_kind", "cpu");
    w.tensor("latent", latent.data(), encoder.latent_dim(), frames);
    w.write(path);
}

}  // namespace irodori
