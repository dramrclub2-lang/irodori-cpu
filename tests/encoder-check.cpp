// Checks how a voice is made from a reference against the official runtime on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py with one reference at the codec's rate: the loudness brought to -16 LUFS against
// ref_wav_normalized, and the codec encoder's latent of the official normalized samples against ref_latent. On a
// continuation's dump, whose audio is at the codec's rate, the latent of its audio brought to irodori-tts.prefix.lufs,
// as the synthesizer encodes it, against continuation_latent.
//
// usage: encoder-check <model.gguf> <dump dir>...

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>

#include "encoder.h"
#include "loudness.h"
#include "npy.h"

using namespace irodori;

namespace {

double snr(const std::vector<float> & got, const std::vector<float> & ref) {
    double signal = 0, noise = 0;
    for (size_t i = 0; i < ref.size(); i++) {
        signal += (double) ref[i] * ref[i];
        noise += ((double) got[i] - ref[i]) * ((double) got[i] - ref[i]);
    }
    return 10 * std::log10(signal / noise);
}

// Measured 99.3 dB on mf-hai with the plain kernels on an Apple M5 (2026-12-12); the bound leaves room for another
// summation order, which a strided convolution of 1024 channels amplifies.
constexpr double kLatentBound = 80;
constexpr double kLoudnessBound = 100;

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir>...\n", argv[0]);
        return 2;
    }
    try {
        const Kernels kernels = kernels_from_env();
        const Gguf model(argv[1]);
        const CodecEncoder encoder(model, kernels);
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            if (std::filesystem::exists(dir + "/continuation_wav.npy")) {
                const std::vector<float> wav = read_npy(dir + "/continuation_wav.npy").data;
                const std::vector<float> latent = read_npy(dir + "/continuation_latent.npy").data;
                const std::vector<float> got = encoder.encode(normalize_loudness(wav, encoder.sample_rate(), model.f64("irodori-tts.prefix.lufs")));
                const bool fits = got.size() == latent.size();
                // The loudness is measured once over the whole audio, so its error scales every sample alike and
                // reaches the latent through the encoder; the reference's bound holds it.
                const double latent_snr = fits ? snr(got, latent) : -INFINITY;
                // A continuation encodes the last frames it reads alone, which must be the whole's to the bit.
                const int64_t frames = (int64_t) got.size() / encoder.latent_dim();
                bool tails = true;
                for (const int64_t last : {(int64_t) 1, (int64_t) 101, frames - 1}) {
                    const std::vector<float> tail = encoder.encode(normalize_loudness(wav, encoder.sample_rate(), model.f64("irodori-tts.prefix.lufs")), last);
                    tails = tails && std::equal(tail.begin(), tail.end(), got.end() - (std::ptrdiff_t) tail.size()) &&
                            (int64_t) tail.size() == last * encoder.latent_dim();
                }
                ok = ok && latent_snr >= kLatentBound && tails;
                std::printf("%s: continuation latent %zu frames (official %zu), SNR %.1f dB, its last frames encoded alone %s%s\n", dir.c_str(),
                            got.size() / encoder.latent_dim(), latent.size() / encoder.latent_dim(), latent_snr, tails ? "the same" : "DIFFER",
                            latent_snr >= kLatentBound ? "" : "  FAIL");
            }
            if (!std::filesystem::exists(dir + "/ref_wav_normalized.npy")) {
                std::printf("%s: no reference\n", dir.c_str());
                continue;
            }
            const std::vector<float> wav = read_npy(dir + "/ref_wav.npy").data;
            const std::vector<float> normalized = read_npy(dir + "/ref_wav_normalized.npy").data;
            const std::vector<float> latent = read_npy(dir + "/ref_latent.npy").data;
            const double loudness = snr(normalize_loudness(wav, encoder.sample_rate(), -16.0), normalized);
            const std::vector<float> got = encoder.encode(normalized);
            const bool fits = got.size() == latent.size();
            const double latent_snr = fits ? snr(got, latent) : -INFINITY;
            const bool pass = loudness >= kLoudnessBound && latent_snr >= kLatentBound;
            ok = ok && pass;
            std::printf("%s: loudness SNR %.1f dB, latent %zu frames (official %zu), SNR %.1f dB%s\n", dir.c_str(), loudness,
                        got.size() / encoder.latent_dim(), latent.size() / encoder.latent_dim(), latent_snr, pass ? "" : "  FAIL");
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
