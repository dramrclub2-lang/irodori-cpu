#include "audio/mp3-psycho.h"

#include <algorithm>
#include <cmath>

#include "audio/mp3-quant.h"

namespace irodori::audio::mp3 {

bool AttackDetector::analyze(const float * queued) {
    bool attack = false;
    for (int start = kOffset; start < kOffset + kSamplesPerGranule; start += 64) {
        float energy = 0;
        for (int i = start; i < start + 64; ++i) {
            const float high = (queued[i] + queued[i - 2]) - 2 * queued[i - 1];
            energy += high * high;
        }
        if (energy > 0.0005f && energy > 16 * previous_ && energy > 8 * average_) attack = true;
        average_ += 0.05f * (energy - average_);
        previous_ = energy;
    }
    return attack;
}

void shape_noise(const float * xr, int sr_index, int bitrate_kbps, GranuleData & gr) {
    // In a switched block, keeping the resolution of the attack matters more
    // than bringing up the weak harmonics in the surrounding windows.
    if (gr.block_type != kBlockNormal) return;
    gr.scalefac_scale = 1;
    const int * bands = kSfbLong[sr_index];
    const float line_hz = kSampleRates[sr_index] / (2.0f * kSamplesPerGranule);
    constexpr int count = kSfbLongMax - 1;
    if (bitrate_kbps >= 96) {
        // Band 21 has no scalefactor. A large boost elsewhere raises global
        // gain and can erase the top of the wider passband at these rates.
        for (int s = 0; s < count && 0.5f * (bands[s] + bands[s + 1]) * line_hz < 900; ++s) {
            gr.scalefac_l[s] = 1;
        }
        return;
    }

    float levels[count];
    float peak = 0;
    for (int s = 0; s < count; ++s) {
        float energy = 0;
        for (int i = bands[s]; i < bands[s + 1]; ++i) energy += xr[i] * xr[i];
        levels[s] = std::sqrt(energy / (bands[s + 1] - bands[s]));
        peak = std::max(peak, levels[s]);
    }

    // With scalefac_scale set, each step halves the quantizer spacing. Partly
    // flatten the spectral envelope without spending all the bits on its valleys.
    constexpr float floor = 3e-6f;
    for (int s = 0; s < count; ++s) {
        const float hz = 0.5f * (bands[s] + bands[s + 1]) * line_hz;
        const float tilt = hz < 900 ? 0.55f : (hz < 7800 ? 0.15f : -0.00004f * (hz - 7200));
        const float steps = tilt + 0.36f * std::log2((peak + floor) / (levels[s] + floor));
        gr.scalefac_l[s] = std::clamp(static_cast<int>(std::round(steps)), 0, 7);
    }
}

}  // namespace irodori::audio::mp3
