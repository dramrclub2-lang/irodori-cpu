#pragma once

#include <vector>

#include "audio/aac-tables.h"
#include "audio/fft.h"

namespace irodori::audio::aac {

struct PsychoResult {
    bool attack = false;                                       // True if sharp HF transient detected
    float pe = 0.0f;                                           // Perceptual entropy estimate (bits)
    int num_groups = 1;                                        // Window groups for EIGHT_SHORT (1..8)
    int group_len[kNumShortWindows]{};                         // Windows per group
    int scale_factor_grouping = 0;                             // 7-bit grouping mask
    float smr_long[kMaxSfbLong]{};                             // Linear SMR per long sfb
    float smr_short[kNumShortWindows][kMaxSfbShort]{};         // Linear SMR per short window and sfb
    float ath_long[kMaxSfbLong]{};                             // ATH floor in 16-bit MDCT energy units
    float ath_short[kMaxSfbShort]{};                           // ATH floor in 16-bit MDCT energy units
};

// Psychoacoustic analyzer for 1024-sample AAC frames (2048-pt long FFT + 8x256-pt short FFTs).
class PsychoModel {
public:
    explicit PsychoModel(const RateConfig & cfg);

    // pcm_2048 holds [prev_1024, cur_1024] in [-1, 1].
    PsychoResult analyze(const float * pcm_2048);

private:
    static constexpr int kLongFft = 2048;
    static constexpr int kShortFft = 256;
    static constexpr int kMaxPartitions = 64;

    struct Partition {
        int bin_start;
        int bin_end;
        float bark;
        float ath_lin;
        float norm;
    };

    const RateConfig & cfg_;
    float sample_rate_ = 48000.0f;
    Fft fft_long_;
    Fft fft_short_;
    float hann_long_[kLongFft]{};
    float hann_short_[kShortFft]{};

    std::vector<Partition> parts_;
    std::vector<float> spread_;
    int sfb_part_lo_[kMaxSfbLong]{};
    int sfb_part_hi_[kMaxSfbLong]{};

    float ath_long_mdct_[kMaxSfbLong]{};
    float ath_short_mdct_[kMaxSfbShort]{};

    float prev_mag_[2][kLongFft / 2 + 1]{};
    float prev_phase_[2][kLongFft / 2 + 1]{};
    int hist_slot_ = 0;
    float prev_nb_[kMaxPartitions]{};

    float prev_short_hf_ = 0.0f;
    float avg_short_hf_ = 0.0f;
    bool has_prev_ = false;
};

}  // namespace irodori::audio::aac
