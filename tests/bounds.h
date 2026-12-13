#pragma once

#include "gguf.h"
#include "kernels.h"

namespace irodori {

/**
 * The SNRs the checks hold a run to, by the precision its DiT and codec multiply at; the encoders always run f32. f32's
 * are speech.cpp's, where a wrong operation gives a few dB. bf16 and int8 round every product's input. At bf16 the
 * codec's twenty convolutions come out 47 dB from the official (AVX-512, 2026-12-11), each guided branch of a step
 * 29 dB, and guidance, which multiplies the branches' differences by up to 5, takes a step's velocity to 18 dB. int8,
 * which rounds each row (a weight's output channel and tap, an input's frame) to one scale, gave on every dump of both
 * models a codec 23.2 to 33.6 dB from the official, each branch 21.0 dB and up and a velocity 9.2 dB and up
 * (2026-12-13; with a scale for each block of 32 values, as before, 27.7 to 37.0, 25.6 and 15.2, v5-Small's noise-kv
 * already below the 30 dB once set from v5-Small-MF's dumps alone). Over the steps the latent and the audio become
 * another take of the same speech, as a GPU's rounding makes them in speech.cpp, so neither is a measure of the kernels
 * there; bench/cer.py hears whether it is the same speech, and did at both. A Q8_0 file's weights do the same at f32:
 * its whole synthesis came 1.8 to 28.5 dB from the official.
 */
struct Bounds {
    double codec, branch, velocity, latent, synthesis;
};

inline Bounds bounds_for(Precision p, const Gguf & model) {
    switch (p) {
        case Precision::F32:
            if (model.tensor("dit.blk.0.attn_q").type == DType::Q8_0) return {100, 20, 20, 0, 0};
            return {100, 20, 20, 10, 10};
        case Precision::BF16: return {40, 20, 12, 0, 0};
        case Precision::Int8: return {20, 18, 8, 0, 0};
    }
    return {};
}

}  // namespace irodori
