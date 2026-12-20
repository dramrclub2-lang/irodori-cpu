// Give each latent as a stem: STEM.npy is [T, 32], STEM-audio.npy the official decoder's mono samples.
#include <cmath>
#include <cstdio>

#include "fast-decoder.h"
#include "npy.h"

int main(int argc, char ** argv) {
    using namespace irodori;
    if (argc < 3) return 2;
    try {
        const auto kernels = kernels_from_env();
        const FastDecoder decoder(argv[1], kernels);
        for (int i = 2; i < argc; i++) {
            const std::string stem = argv[i];
            const auto latent = read_npy(stem + ".npy").data;
            const auto reference = read_npy(stem + "-audio.npy").data;
            auto samples = decoder.decode(latent);
            if (samples.size() != reference.size() || samples.size() != latent.size() / 32 * 960) return 1;
            double noise = 0, signal = 0;
            for (size_t j = 0; j < samples.size(); j++) {
                const double v = reference[j], e = samples[j] - v;
                signal += v * v;
                noise += e * e;
            }
            const double snr = 10 * std::log10(signal / noise);
            std::printf("%s %s: %zu samples, %.2f dB\n", kernels.name, argv[i], samples.size(), snr);
            if (!(snr >= 100)) return 1;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
