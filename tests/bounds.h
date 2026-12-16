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
 * int8's velocity is held to 6 dB, under the 9.2 above. On v5-Small's guided steps of four and five branches, from the
 * Q8_0 file, float32's last bit moves it around 8 dB, while every set's int8 products equal plain's to the bit: a
 * continuation with a tag and two captions (cont-small-tags) gave step 2 at 8.5 dB with the plain kernels built by GCC
 * on x86, 8.3 by clang on an Apple M5, 8.4 on the ARM sets and 7.9 on the AVX-512 ones; ref-tags with the BF16
 * attention gave 9.2 on plain and 7.9 on neon, whose BF16 attention equals plain's to the bit, and plain itself, the
 * dump's latents moved by one float32 rounding, 7.8 to 10.4 over 12 copies (2026-12-16).
 *
 * The distilled decoders came 113.6, 40.9 and 27.8 dB and up from the official at f32, bf16 and int8 on five dumps, the
 * codec's own 113.7, 46.1 and 28.5 (the ARM and plain kernels, 2026-12-17). noise-kv has no official output of theirs;
 * against their own f32, which stands for it, bf16 put w384-48k at 35.3 dB there with the plain kernels and 33.9 with
 * sme, so bf16 holds them to 30, and int8 to the codec's 20 (w384-48k 21.8, the codec's own 22.7).
 */
struct Bounds {
    double codec, distilled, branch, velocity, latent, synthesis;
};

inline Bounds bounds_for(Precision p, const Gguf & model) {
    const double any = -INFINITY;
    switch (p) {
        case Precision::F32:
            if (model.tensor("dit.blk.0.attn_q").type == DType::Q8_0) return {100, 100, 20, 20, any, any};
            return {100, 100, 20, 20, 10, 10};
        case Precision::BF16: return {35, 30, 20, 12, any, any};
        case Precision::Int8: return {20, 20, 18, 6, any, any};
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
