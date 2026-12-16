#include "audio/aac-psycho.h"

namespace irodori::audio::aac {

PsychoResult PsychoModel::analyze(const float * pcm) {
    PsychoResult result;
    // Inspect the middle 1024 samples once across overlapping MDCT windows.
    float prev = 0;
    for (int w = 0; w < kNumShortWindows; ++w) {
        float level = 1e-9f;
        for (int j = 0; j < 2; ++j) {
            const float * x = pcm + 512 + w * 128 + j * 64;
            float energy = 0;
            for (int i = 0; i < 64; ++i) {
                const float hp = (x[i] + x[i - 2]) - 2 * x[i - 1];
                energy += hp * hp;
            }
            if (energy > 0.0005f && energy > 16 * previous_ && energy > 8 * average_) result.attack = true;
            previous_ = energy;
            average_ += 0.05f * (energy - average_);
            level += energy;
        }
        if (w && (level > 16 * prev || prev > 16 * level)) ++result.num_groups;
        else if (w) result.scale_factor_grouping |= 1 << (7 - w);
        ++result.group_len[result.num_groups - 1];
        prev = level;
    }
    return result;
}

}  // namespace irodori::audio::aac
