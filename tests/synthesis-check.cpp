// Checks the whole synthesis against the official implementation on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py: from the dump's text, request options, speaker condition (or none), length, noise
// and a continuation's original text and the latent of its preceding speech, the samples against the official audio,
// with the time of each stage. voice-check checks the speaker condition, the prefix states and the predicted length,
// encoder-check the latent of the preceding speech.
//
// usage: synthesis-check <model.gguf> <dump dir>...

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>

#include "bounds.h"
#include "meta.h"
#include "npy.h"
#include "options.h"
#include "synthesizer.h"

using namespace irodori;

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir>...\n", argv[0]);
        return 2;
    }
    try {
        const char * why = nullptr;
        const Kernels kernels = kernels_from_env(&why);
        std::printf("kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        const Gguf model(argv[1]);
        Synthesizer synth(model, kernels, precisions_from_env());
        const Options options(model, synth);
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Meta meta(dir);
            Values values = meta.options();
            for (const auto & [name, value] : meta.length()) values[name] = value;
            if (meta.has("pdd") && std::get<bool>(meta.scalar("pdd"))) {
                if (!synth.fixed_steps() || synth.default_steps() != meta.number("steps")) {
                    throw std::runtime_error("the dump and the model have different PDD steps");
                }
            } else {
                values["steps"] = meta.number("steps");
            }
            const Npy noise = read_npy(dir + "/noise.npy");
            if (!values.count("seconds")) {
                // The official length: the speaker condition's rounding may move the predicted one by a frame
                // (611 against 610 on mf-long), and the dump's noise has the official's frames. Half a sample keeps
                // the truncation of seconds to samples on the frame's last.
                values.erase("duration_scale");
                values.erase("speed");
                values["seconds"] = (noise.shape[0] * (double) model.u64("irodori-tts.codec.hop_length") + 0.5) / synth.sample_rate();
            }
            if (std::filesystem::exists(dir + "/continuation_latent.npy")) values["original_text"] = meta.text("original_text");
            Request r = options.request(meta.text("text"), values, 0);
            r.noise = noise.data;
            if (std::filesystem::exists(dir + "/continuation_latent.npy")) {
                auto preceding = std::make_shared<Preceding>();
                preceding->latent = read_npy(dir + "/continuation_latent.npy").data;
                r.preceding = preceding;
            }
            if (std::filesystem::exists(dir + "/speaker_noise.npy")) r.speaker_draw = read_npy(dir + "/speaker_noise.npy").data;
            // The official speaker condition: the encoder's weights in half precision put ours at 37 dB from it, and
            // strong guidance amplifies that to 9.8 dB on ref-tags and 8.5 dB on noise-kv, against 12.0 and 15.3 dB
            // from the official condition (AVX-512, 2026-12-11).
            Voice voice;
            if (std::filesystem::exists(dir + "/ref_latent.npy")) {
                const Npy speaker = read_npy(dir + "/speaker_state.npy");
                voice = {speaker.data, speaker.shape[0]};
            }
            const Synthesizer::Result result = synth.synthesize(r, voice);
            const std::vector<float> official = read_npy(dir + "/audio.npy").data;
            const double d = snr(result.samples.data(), official.data(), std::min(official.size(), result.samples.size()));
            const double seconds = (double) result.samples.size() / synth.sample_rate();
            std::printf("%s: %d frames, %zu samples (official %zu), SNR %.1f dB; text %.3f s, sampling %.3f s, codec %.3f s for %.2f s\n", dir.c_str(),
                        result.frames, result.samples.size(), official.size(), d, result.text_seconds, result.sampling_seconds, result.codec_seconds,
                        seconds);
            // speech.cpp's irodori-synthesis-check bounds the audio at 10 dB: a wrong stage gives a few.
            ok = ok && result.samples.size() == official.size() && d > bounds_for(kernels.precision, model).synthesis;
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
