// Checks the codec decoder against the official implementation on dumps of speech.cpp's
// reference/irodori-tts-v5/dump.py: the final latent (dit_x's last step) in, or for a continuation what the official
// decoded (decode_latent: the last second of its history, then the latent), each stage whose dump is there and the
// samples out. So are the distilled decoders the file holds, on the same latent, against dump_decoders.py's
// decoder-<name>/ in the dump where it is there. Then it times a decode without the checks. IRODORI_KERNELS=plain runs
// the plain kernels, IRODORI_PRECISION=bf16 or int8 that precision.
//
// usage: codec-check <model.gguf> <dump dir>...

#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include "bounds.h"
#include "codec.h"
#include "npy.h"

using namespace irodori;

namespace {

struct Diff {
    double snr_db, max_abs;
};

// `ours` is [T, C] time-major and `official` [C, T], as the dumps hold the stages, or both are flat when c is 1.
Diff compare(const std::vector<float> & ours, const std::vector<float> & official, int64_t t, int64_t c) {
    if (ours.size() != official.size()) throw std::runtime_error("the sizes differ");
    double signal = 0, noise = 0, max_abs = 0;
    for (int64_t n = 0; n < t; n++) {
        for (int64_t i = 0; i < c; i++) {
            const double r = official[(size_t) (i * t + n)], e = ours[(size_t) (n * c + i)] - r;
            signal += r * r;
            noise += e * e;
            max_abs = std::max(max_abs, std::fabs(e));
        }
    }
    return {noise == 0 ? INFINITY : 10 * std::log10(signal / noise), max_abs};
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

/**
 * Decodes `latent` a layer at a time, in chunks, on other numbers of threads and passing the samples on, and compares
 * them with the dumps in `dir`, each stage whose dump is there and the samples; true when all are within `bound`.
 */
bool check(const Codec & codec, const std::vector<float> & latent, const std::string & dir, double bound) {
    const int64_t frames_in = (int64_t) latent.size() / codec.latent_dim();
    std::printf("%s: %lld frames\n", dir.c_str(), (long long) frames_in);
    const std::vector<float> samples = codec.decode(latent, [&](const std::string & name, const float * x, int64_t t, int64_t c) {
        const std::string path = dir + "/" + name + ".npy";
        if (!std::filesystem::exists(path)) return;
        const Diff d = compare(std::vector<float>(x, x + t * c), read_npy(path).data, t, c);
        std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", name.c_str(), d.snr_db, d.max_abs);
    });
    const Diff d = compare(samples, read_npy(dir + "/wav.npy").data, (int64_t) samples.size(), 1);
    std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", "samples", d.snr_db, d.max_abs);
    // speech.cpp's decoder on the CPU in F32 reached 119 dB against these dumps (its irodori-codec-check).
    bool ok = d.snr_db > bound;
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<float> chunked = codec.decode(latent);
    const double seconds = seconds_since(t0), audio = (double) samples.size() / codec.sample_rate();
    std::printf("  decoded %.2f s of audio in %.3f s: %.3f s per second of audio\n", audio, seconds, seconds / audio);
    // Without a stage to report, the decoder runs its last layers in time chunks, the first frames of a sentence
    // and its very short beginnings included. The residual units take each chunk's DFT blocks from its own
    // start, so the chunks and the whole layers are two roundings: at int8 each 31 to 33 dB from the official
    // samples and 27 to 28 dB from each other (2026-12-16). The chunks must come as close to the official
    // samples and to the whole layers as the codec's bound, and give the same samples on any number of threads.
    {
        const Diff dc = compare(chunked, read_npy(dir + "/wav.npy").data, (int64_t) chunked.size(), 1);
        std::printf("  %-16s SNR %6.1f dB, max |diff| %.2e\n", "chunked samples", dc.snr_db, dc.max_abs);
        ok = ok && dc.snr_db > bound;
    }
    const int threads_set = threads();
    for (const int64_t frames : {(int64_t) 1, (int64_t) 2, (int64_t) 7, frames_in}) {
        if (frames > frames_in) continue;
        const std::vector<float> part(latent.begin(), latent.begin() + frames * codec.latent_dim());
        const bool all = frames == frames_in;
        const std::vector<float> whole = all ? samples : codec.decode(part, [](const std::string &, const float *, int64_t, int64_t) {});
        const std::vector<float> pieces = all ? chunked : codec.decode(part);
        bool same = whole.size() == pieces.size();
        if (!same) {
            std::printf("  the chunked decoder gives %zu samples where the whole layers give %zu on %lld frames\n",
                        pieces.size(), whole.size(), (long long) frames);
        } else {
            const double near = compare(pieces, whole, (int64_t) whole.size(), 1).snr_db;
            same = near > bound;
            for (int n : {1, 3}) {
                set_threads(n);
                const std::vector<float> again = codec.decode(part);
                set_threads(threads_set);
                if (again != pieces) {
                    std::printf("  the chunked decoder on %d threads differs from it on %d on %lld frames\n", n,
                                threads_set, (long long) frames);
                    same = false;
                }
            }
            if (near <= bound) std::printf("  the chunked decoder is %.1f dB from the whole layers on %lld frames\n", near, (long long) frames);
        }
        // What it passes on as it decodes, in order, is what it returns.
        std::vector<float> emitted;
        codec.decode(part, nullptr, [&](const float * y, int64_t n) { emitted.insert(emitted.end(), y, y + n); });
        const bool passed = emitted.size() == pieces.size() && std::memcmp(emitted.data(), pieces.data(), emitted.size() * sizeof(float)) == 0;
        if (!passed) std::printf("  the samples passed on differ from those returned on %lld frames\n", (long long) frames);
        ok = ok && same && passed;
    }
    return ok;
}

}  // namespace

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
        const std::vector<std::string> decoders = codec_decoders(model);
        std::map<std::string, Codec> codecs;
        auto codec = [&](const std::string & name) -> const Codec & {
            const auto found = codecs.find(name);
            if (found != codecs.end()) return found->second;
            const auto t0 = std::chrono::steady_clock::now();
            const Codec & c = codecs.try_emplace(name, model, kernels, name).first->second;
            std::printf("loaded the codec's decoder %s in %.2f s, its reach %d frames\n", name.c_str(), seconds_since(t0), c.reach());
            return c;
        };
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            const Codec & own = codec(kOwnDecoder);
            const Npy xs = read_npy(dir + "/dit_x.npy");
            if (xs.shape.size() != 3 || xs.shape[2] != own.latent_dim()) throw std::runtime_error(dir + "/dit_x.npy is not [steps, S, latent]");
            const size_t n = (size_t) (xs.shape[1] * xs.shape[2]);
            const bool continuation = std::filesystem::exists(dir + "/continuation_latent.npy");
            const std::vector<float> latent =
                continuation ? read_npy(dir + "/decode_latent.npy").data : std::vector<float>(xs.data.end() - (ptrdiff_t) n, xs.data.end());
            const Bounds bounds = bounds_for(kernels.precision, model);
            ok = check(own, latent, dir, bounds.codec) && ok;
            for (const std::string & name : decoders) {
                const std::string official = dir + "/decoder-" + name;
                if (name != kOwnDecoder && std::filesystem::exists(official)) ok = check(codec(name), latent, official, bounds.distilled) && ok;
            }
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
