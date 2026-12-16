#pragma once

#include <cstdint>

namespace irodori::audio::aac {

inline constexpr int kFrameSamples = 1024;
inline constexpr int kShortSamples = 128;
inline constexpr int kNumShortWindows = 8;
inline constexpr int kMaxSfbLong = 51;
inline constexpr int kMaxSfbShort = 15;
inline constexpr int kMaxQuant = 8191;

// ISO/IEC 13818-7 Table 44: window_sequence codes.
enum WindowSequence : int {
    kOnlyLong = 0,
    kLongStart = 1,
    kEightShort = 2,
    kLongStop = 3,
};

// ISO/IEC 13818-7 Section 15.3.2: window_shape codes.
enum WindowShape : int {
    kShapeSine = 0,
    kShapeKbd = 1,
};

struct RateConfig {
    int sample_rate;
    int fs_index;       // ADTS sampling_frequency_index
    int num_swb_long;
    int num_swb_short;
    int tns_max_long;   // Table 33: Low Complexity profile TNS_MAX_BANDS
    int tns_max_short;
    const int * swb_long;   // [num_swb_long + 1], ending at 1024
    const int * swb_short;  // [num_swb_short + 1], ending at 128
};

// Returns nullptr if sample_rate is unsupported. Supports 48000, 44100, 32000, 24000, 22050, 16000 Hz.
const RateConfig * rate_config(int sample_rate);

// Precomputed 2048-point long and 256-point short windows ([shape][n]).
const float * long_window(int shape);
const float * short_window(int shape);

// Precomputed pow(i, 4/3) for i in 0..8191.
float pow43(int q);

}  // namespace irodori::audio::aac
