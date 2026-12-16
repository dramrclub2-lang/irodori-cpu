#include "audio/aac-quant.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::aac {

namespace {

constexpr float kPcmScale = 32768.0f;

}  // namespace

void compute_aac_mdct(const float * pcm_2048,
                      int window_sequence,
                      int prev_shape,
                      int cur_shape,
                      const Mdct & mdct_long,
                      const Mdct & mdct_short,
                      float * spec) {
    const float * wl_prev = long_window(prev_shape);
    const float * wl_cur = long_window(cur_shape);
    const float * ws_prev = short_window(prev_shape);
    const float * ws_cur = short_window(cur_shape);

    if (window_sequence == kEightShort) {
        for (int w = 0; w < kNumShortWindows; w++) {
            const float * left = (w == 0) ? ws_prev : ws_cur;
            const float * src = pcm_2048 + 448 + 128 * w;
            float z[256];
            for (int i = 0; i < 128; i++) z[i] = src[i] * kPcmScale * left[i];
            for (int i = 128; i < 256; i++) z[i] = src[i] * kPcmScale * ws_cur[i];
            mdct_short.forward(z, spec + w * kShortSamples);
        }
        return;
    }

    float z[2048];
    if (window_sequence == kOnlyLong) {
        for (int i = 0; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale * wl_prev[i];
        for (int i = 1024; i < 2048; i++) z[i] = pcm_2048[i] * kPcmScale * wl_cur[i];
    } else if (window_sequence == kLongStart) {
        for (int i = 0; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale * wl_prev[i];
        for (int i = 1024; i < 1472; i++) z[i] = pcm_2048[i] * kPcmScale;
        for (int i = 1472; i < 1600; i++) z[i] = pcm_2048[i] * kPcmScale * ws_cur[i - 1344];
        for (int i = 1600; i < 2048; i++) z[i] = 0.0f;
    } else {
        for (int i = 0; i < 448; i++) z[i] = 0.0f;
        for (int i = 448; i < 576; i++) z[i] = pcm_2048[i] * kPcmScale * ws_prev[i - 448];
        for (int i = 576; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale;
        for (int i = 1024; i < 2048; i++) z[i] = pcm_2048[i] * kPcmScale * wl_cur[i];
    }
    mdct_long.forward(z, spec);
}

float interleave_aac_spectrum(const float * spec,
                              bool is_short,
                              int num_groups,
                              const int * group_len,
                              int cutoff_sfb,
                              const int * swb,
                              float * xr_abs,
                              float * xr34,
                              int * xr_sign) {
    float max_xr = 0.0f;
    int win_base = 0;
    int dst = 0;
    for (int g = 0; g < num_groups; g++) {
        const int gl = group_len[g];
        for (int s = 0; s < cutoff_sfb; s++) {
            for (int w = 0; w < gl; w++) {
                const float * wspec = spec + (win_base + w) * (is_short ? kShortSamples : kFrameSamples);
                for (int k = swb[s]; k < swb[s + 1]; k++) {
                    const float v = wspec[k];
                    xr_sign[dst] = v < 0.0f ? 1 : 0;
                    xr_abs[dst] = std::fabs(v);
                    max_xr = std::max(max_xr, xr_abs[dst]);
                    xr34[dst] = xr_abs[dst] > 0.0f ? std::pow(xr_abs[dst], 0.75f) : 0.0f;
                    dst++;
                }
            }
        }
        win_base += gl;
    }
    return max_xr;
}

}  // namespace irodori::audio::aac
