#pragma once

#include <cmath>
#include <string>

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
 * already below the 30 dB once set from v5-Small-MF's dumps alone). bf16's codec came 39.6 dB from the official on
 * v5-Small's noise-kv and 46.0 to 48.7 dB on the other dumps (2026-12-15). Over the steps the latent and the audio
 * become another take of the same speech, as a GPU's rounding makes them in speech.cpp, so neither is a measure of the
 * kernels there: int8's whole synthesis came -4.8 dB from the official on noise-kv. They are held only to be numbers,
 * not NaN; bench/cer.py hears whether it is the same speech, and did at both. A Q8_0 file's weights do the same at
 * f32: its whole synthesis came 1.8 to 28.5 dB from the official.
 *
 * The DiT's attention in BF16 on top of int8 takes v5-Small's ref-tags, from the Q8_0 file, to a step-2 velocity of
 * 9.2 dB with the plain kernels and 7.9 with neon's, whose BF16 attention equals plain's to the bit; plain itself, the
 * dump's latents moved by one float32 rounding, gave 7.8 to 10.4 dB over 12 copies (Apple M5, 2026-12-16). Guidance
 * amplifies float32's last bit that far at that step, so the velocity is held to 6 dB there.
 */
struct Bounds {
    double codec, branch, velocity, latent, synthesis;
};

inline Bounds bounds_for(Precision p, const Gguf & model, Precision attention = Precision::F32) {
    const double any = -INFINITY;
    switch (p) {
        case Precision::F32:
            if (model.tensor("dit.blk.0.attn_q").type == DType::Q8_0) return {100, 20, 20, any, any};
            return {100, 20, 20, 10, 10};
        case Precision::BF16: return {35, 20, 12, any, any};
        case Precision::Int8: return {20, 18, attention == Precision::BF16 ? 6.0 : 8.0, any, any};
    }
    return {};
}

/**
 * The SNR the checks hold a latent encoder's states to, the speaker's and the prefix's, which run f32 at every
 * precision on the file's weights. The official speaker encoder itself, its weights rounded to half precision as the
 * file holds them, gave 35.3 dB on the dump mf-hai, one patch at 17 dB (2026-12-11), and Q8_0's weights put ours at
 * 26.9 dB; the prefix encoder, the same architecture with its own weights, came 72.8 to 74.3 dB from the official on
 * the continuation dumps of both models with the F16 files and the plain kernels (2026-12-16). A wrong operation falls
 * far below.
 */
inline double latent_encoder_bound(const Gguf & model, const std::string & name) {
    return model.tensor(name + ".blk.0.attn_q").type == DType::Q8_0 ? 20 : 30;
}

}  // namespace irodori
