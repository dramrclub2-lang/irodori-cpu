#pragma once

#include "audio/aac-huffman.h"
#include "audio/aac-psycho.h"
#include "audio/aac-tables.h"
#include "audio/aac-tns.h"
#include "audio/fft.h"

namespace irodori::audio::aac {

struct FrameData {
    int window_sequence = kOnlyLong;
    int window_shape = kShapeKbd;
    int max_sfb = 0;
    int num_groups = 1;
    int group_len[kNumShortWindows]{};
    int scale_factor_grouping = 0;
    int global_gain = 0;
    int sf[kNumShortWindows][kMaxSfbLong]{};
    int q_grouped[kFrameSamples]{};
    SectionPlan sections;
    TnsInfo tns;
    int payload_bits = 0;
};

// Windowed MDCT (16-bit PCM scaled) and bitstream-order interleaving used by encode_aac_frame.
void compute_aac_mdct(const float * pcm_2048,
                      int window_sequence,
                      int prev_shape,
                      int cur_shape,
                      const Mdct & mdct_long,
                      const Mdct & mdct_short,
                      float * spec);

float interleave_aac_spectrum(const float * spec,
                              bool is_short,
                              int num_groups,
                              const int * group_len,
                              int cutoff_sfb,
                              const int * swb,
                              float * xr_abs,
                              float * xr34,
                              int * xr_sign);

// Apply windowing + MDCT, optional TNS, and rate-distortion quantization for one 1024-sample AAC frame.
void encode_aac_frame(const float * pcm_2048,
                      const PsychoResult & psy,
                      int window_sequence,
                      int prev_shape,
                      int cur_shape,
                      const RateConfig & cfg,
                      int bitrate_kbps,
                      int target_bits,
                      int max_bits,
                      const Mdct & mdct_long,
                      const Mdct & mdct_short,
                      FrameData & frame);

}  // namespace irodori::audio::aac
