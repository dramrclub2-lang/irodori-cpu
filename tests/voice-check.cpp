// Checks the speaker encoder, the prefix encoder and the duration predictor against the official implementation on dumps
// of speech.cpp's reference/irodori-tts-v5/dump.py: the speaker condition from the dump's reference latent; a
// continuation's prefix states from the history the official kept (prefix_latent); and each token's frames predicted
// from the dump's text state, that condition (or the null speaker) and the voice caption's and style's states, tags and
// spans included, against the official's and the length the official run sampled. The runtime predicts a
// continuation's length from its text alone, whose state the dump does not hold, so ours encodes it from the official
// ids; the length irodori-cpu gives a continuation, the joined texts' less the original's or that text's alone, the
// longer, is printed beside it.
//
// usage: voice-check <model.gguf> <dump dir>...

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>

#include "bounds.h"
#include "duration.h"
#include "meta.h"
#include "npy.h"
#include "speaker.h"
#include "text-encoder.h"
#include "text-normalizer.h"

using namespace irodori;

namespace {

std::vector<float> optional(const std::string & path) { return std::filesystem::exists(path) ? read_npy(path).data : std::vector<float>(); }

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir>...\n", argv[0]);
        return 2;
    }
    try {
        const Kernels kernels = kernels_from_env();
        const Gguf model(argv[1]);
        const LatentEncoder speaker(model, kernels, "speaker");
        const Duration duration(model, kernels);
        const TextEncoder text(model, kernels);
        std::optional<LatentEncoder> prefix;
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Meta meta(dir);
            std::printf("%s\n", dir.c_str());
            std::vector<float> state;
            if (std::filesystem::exists(dir + "/ref_latent.npy")) {
                state = speaker.encode(read_npy(dir + "/ref_latent.npy").data);
                const std::vector<float> official = read_npy(dir + "/speaker_state.npy").data;
                if (state.size() != official.size()) throw std::runtime_error("the speaker condition is not as large as the official");
                const double d = snr(state.data(), official.data(), state.size());
                std::printf("  speaker condition SNR %6.1f dB\n", d);
                ok = ok && d > latent_encoder_bound(model, "speaker");
            }
            const bool continuation = std::filesystem::exists(dir + "/prefix_latent.npy");
            if (continuation) {
                if (!prefix) prefix.emplace(model, kernels, "prefix");
                const Npy history = read_npy(dir + "/prefix_latent.npy");
                const std::vector<float> ours = prefix->states(history.data), official = read_npy(dir + "/prefix_state.npy").data;
                if (ours.size() != official.size()) throw std::runtime_error("the prefix states are not as many as the official");
                const double d = snr(ours.data(), official.data(), ours.size());
                std::printf("  prefix states of %lld frames: SNR %6.1f dB\n", (long long) history.shape[0], d);
                ok = ok && d > latent_encoder_bound(model, "prefix");
            }
            if (!std::filesystem::exists(dir + "/duration_token_frames.npy")) continue;
            const std::vector<int32_t> ids = read_ids(dir + "/duration_ids.npy");
            const float * summary = state.empty() ? nullptr : state.data();
            const std::vector<float> caption = optional(dir + "/caption_state.npy"), style = optional(dir + "/style_state.npy");
            const std::vector<float> frames =
                duration.token_frames(ids, continuation ? text.encode(ids) : read_npy(dir + "/text_state.npy").data, summary, caption, style);
            const std::vector<float> official_frames = read_npy(dir + "/duration_token_frames.npy").data;
            if (frames.size() != official_frames.size()) throw std::runtime_error("the tokens' frames are not as many as the official");
            double worst = 0;
            for (size_t i = 0; i < frames.size(); i++) worst = std::max(worst, (double) std::fabs(frames[i] - official_frames[i]));
            const float sum = Duration::sum(frames), official_sum = Duration::sum(official_frames);
            LengthOptions o;
            const Values length = meta.length();
            if (length.count("duration_scale")) o.duration_scale = std::get<double>(length.at("duration_scale"));
            if (length.count("speed")) o.speed = std::get<double>(length.at("speed"));
            const int ours = duration.length(o, sum, continuation).frames;
            const long official = (long) meta.number("latent_frames");
            const double d = snr(frames.data(), official_frames.data(), frames.size());
            std::printf("  duration: %zu tokens' frames SNR %.1f dB, each within %.4f; sum %.4f (official %.4f), %d frames; the official sampled %ld\n",
                        frames.size(), d, worst, sum, official_sum, ours, official);
            if (continuation) {
                const std::vector<int32_t> joined = read_ids(dir + "/input_ids.npy");
                const std::vector<int32_t> before = text.tokens(meta.text("original_text"));
                const float context = Duration::sum(duration.token_frames(joined, read_npy(dir + "/text_state.npy").data, summary, caption, style)) -
                                      Duration::sum(duration.token_frames(before, text.encode(before), summary, caption, style));
                std::printf("  the joined texts' frames less the original text's: %.4f, %d frames; irodori-cpu keeps %d\n", context,
                            duration.length(o, context, true).frames, duration.length(o, std::max(context, sum), true).frames);
            }
            // The speaker condition's rounding moves the sum by a tenth of a frame, which may cross a rounding; a wrong
            // rate of a scope or frames of a span move a token's frames by far more.
            ok = ok && std::abs(ours - official) <= 1 && d > 30;
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
