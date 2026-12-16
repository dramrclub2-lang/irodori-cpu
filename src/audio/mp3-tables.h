#pragma once

#include <cstdint>

namespace irodori::audio::mp3 {

// MPEG-1 Layer III standard constants (ISO/IEC 11172-3).
inline constexpr int kSamplesPerGranule = 576;
inline constexpr int kSamplesPerFrame = 1152;
inline constexpr int kSubbands = 32;
inline constexpr int kSfbLongMax = 22;   // 21 scalefactored bands + band 21 (no scalefactor)
inline constexpr int kSfbShortMax = 13;  // 12 scalefactored bands + band 12 (no scalefactor)

enum BlockType : int {
    kBlockNormal = 0,
    kBlockStart = 1,
    kBlockShort = 2,
    kBlockStop = 3,
};

// MPEG-1 Layer III bitrates indexed by bitrate_index 0..14 (kbps).
inline constexpr int kBitrates[15] = {
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
};

// MPEG-1 sampling rates indexed by sampling_frequency 0..2 (Hz).
inline constexpr int kSampleRates[3] = {44100, 48000, 32000};

// Table 3-B.8: scalefactor band start indices [sr_index][band], ending at 576 / 192.
inline constexpr int kSfbLong[3][23] = {
    // 44100 Hz
    {0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 52, 62, 74, 90, 110, 134, 162, 196, 238, 288, 342, 418, 576},
    // 48000 Hz
    {0, 4, 8, 12, 16, 20, 24, 30, 36, 42, 50, 60, 72, 88, 106, 128, 156, 190, 230, 276, 330, 384, 576},
    // 32000 Hz
    {0, 4, 8, 12, 16, 20, 24, 30, 36, 44, 54, 66, 82, 102, 126, 156, 194, 240, 296, 364, 448, 550, 576},
};

inline constexpr int kSfbShort[3][14] = {
    // 44100 Hz
    {0, 4, 8, 12, 16, 22, 30, 40, 52, 66, 84, 106, 136, 192},
    // 48000 Hz
    {0, 4, 8, 12, 16, 22, 28, 38, 50, 64, 80, 100, 126, 192},
    // 32000 Hz
    {0, 4, 8, 12, 16, 22, 30, 42, 58, 78, 104, 138, 180, 192},
};

// Section 2.4.2.7: scalefac_compress -> bits per scalefactor for region 1 and 2.
inline constexpr int kSlen1[16] = {0, 0, 0, 0, 3, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4};
inline constexpr int kSlen2[16] = {0, 1, 2, 3, 0, 1, 2, 3, 1, 2, 3, 1, 2, 3, 2, 3};

// Table 3-B.6: Layer III pre-emphasis values for long scalefactor bands 0..21.
inline constexpr int kPretab[22] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3, 2, 0,
};

// Table 3-B.9: Layer III aliasing reduction coefficients ci -> cs[i] = 1/sqrt(1+ci^2), ca[i] = ci/sqrt(1+ci^2).
inline constexpr double kAliasCi[8] = {-0.6, -0.535, -0.33, -0.185, -0.095, -0.041, -0.0142, -0.0037};

// Table 3-C.1: 512-tap polyphase analysis window coefficients C[0..511].
extern const float kAnalysisWindow[512];

int bitrate_index(int bitrate_kbps);
int sample_rate_index(int sample_rate);

// Precomputed pow(i, 4/3) for i in 0..8206 (max quantized MP3 line is 8191 + 15 = 8206).
float pow43(int ix);

}  // namespace irodori::audio::mp3
