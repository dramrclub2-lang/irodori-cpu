#pragma once

#include "audio/aac-tables.h"

namespace irodori::audio {
class BitWriter;
}

namespace irodori::audio::aac {

struct TnsWindow {
    int n_filt = 0;         // 0 or 1
    int coef_res = 1;       // 1 = 4-bit resolution
    int length = 0;         // Scalefactor bands counted down from top
    int order = 0;          // Filter order (<= 12 long, <= 7 short)
    int direction = 0;      // 0 = upward
    int coef_compress = 0;  // 0 or 1
    int coef[12]{};         // Transmitted signed reflection indices
};

struct TnsInfo {
    bool present = false;
    int num_windows = 1;
    TnsWindow win[kNumShortWindows]{};
};

// Analyze and apply Temporal Noise Shaping in-place to per-window MDCT spectra (spec[w][0..win_len-1]).
// Only activates on windows with sufficient linear prediction gain across frequency.
TnsInfo apply_tns(float * spec,
                  bool is_short,
                  int max_sfb,
                  const RateConfig & cfg);

// Bit cost of tns_data() (excluding the 1-bit tns_data_present flag).
int tns_bits(const TnsInfo & tns, bool is_short);

// Write tns_data() to bw (only called when tns.present is true).
void write_tns_data(BitWriter & bw, const TnsInfo & tns, bool is_short);

}  // namespace irodori::audio::aac
