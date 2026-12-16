#pragma once

#include <array>
#include <vector>

#include "audio/fft.h"
#include "audio/mp3-tables.h"

namespace irodori::audio::mp3 {

struct PsychoResult {
    bool attack = false;                     // True if this granule contains a sharp HF transient
    float pe = 0.0f;                         // Perceptual entropy estimate (bits)
    float smr_long[kSfbLongMax]{};           // Linear signal-to-mask ratio per long scalefactor band
    float smr_short[3][kSfbShortMax]{};      // Linear signal-to-mask ratio per short band and window
    float ath_long[kSfbLongMax]{};           // ATH floor in MDCT energy units per long band
    float ath_short[kSfbShortMax]{};         // ATH floor in MDCT energy units per short band
};

// ISO/IEC 11172-3 Model 2 style psychoacoustic analyzer (1024-pt long FFT + 3x256-pt short FFT).
class PsychoModel {
public:
    explicit PsychoModel(int sr_index);

    // Analyze one granule. pcm_window must point to 1024 samples centered on the granule's MDCT core
    // (i.e. aligned with the PQMF+MDCT delay).
    PsychoResult analyze(const float * pcm_window);

private:
    static constexpr int kLongFft = 1024;
    static constexpr int kShortFft = 256;
    static constexpr int kMaxPartitions = 64;

    struct Partition {
        int bin_start;
        int bin_end;
        float bark;
        float ath_lin;
        float norm;
    };

    int sr_index_ = 1;
    float sample_rate_ = 48000.0f;
    Fft fft_long_;
    Fft fft_short_;
    float hann_long_[kLongFft]{};
    float hann_short_[kShortFft]{};

    std::vector<Partition> parts_;
    std::vector<float> spread_;  // [n_parts * n_parts]
    std::vector<int> sfb_long_part_lo_;
    std::vector<int> sfb_long_part_hi_;

    float ath_long_mdct_[kSfbLongMax]{};
    float ath_short_mdct_[kSfbShortMax]{};

    // Unpredictability state (previous 2 granules' magnitude and phase for long FFT bins).
    float prev_mag_[2][kLongFft / 2 + 1]{};
    float prev_phase_[2][kLongFft / 2 + 1]{};
    int hist_slot_ = 0;

    float prev_nb_[kMaxPartitions]{};
    float prev_short_hf_ = 0.0f;
    float avg_short_hf_ = 0.0f;
    bool has_prev_ = false;
};

}  // namespace irodori::audio::mp3
