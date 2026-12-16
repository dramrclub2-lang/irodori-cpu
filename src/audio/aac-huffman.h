#pragma once

#include <cstdint>

#include "audio/aac-tables.h"

namespace irodori::audio {
class BitWriter;
}

namespace irodori::audio::aac {

struct Codebook {
    int dim;                // 4 for CB 1..4, 2 for CB 5..11
    int lav;                // Largest absolute value directly coded (16 for CB 11 escape)
    bool is_unsigned;       // True if sign bits follow codeword
    int size;               // Number of codewords
    const uint8_t * len;
    const uint16_t * cod;
};

// ISO/IEC 13818-7 Table A.1 (differential scalefactor -60..+60 indexed by diff + 60).
extern const uint8_t kSfHuffLen[121];
extern const uint32_t kSfHuffCod[121];

// ISO/IEC 13818-7 Tables A.2..A.12 (index 1..11; index 0 is ZERO_HCB).
extern const Codebook kCodebooks[12];

struct Section {
    int cb = 0;      // 0..11
    int start = 0;   // first sfb in section
    int end = 0;     // one past last sfb in section
};

struct SectionPlan {
    int num_groups = 1;
    int max_sfb = 0;
    int num_sec[kNumShortWindows]{};
    Section sec[kNumShortWindows][kMaxSfbLong]{};
    int sfb_cb[kNumShortWindows][kMaxSfbLong]{};
    int section_bits = 0;
    int spectral_bits = 0;
};

// Count exact spectral bits for a slice of quantized coefficients using codebook cb (0..11).
// Returns a large sentinel if any coefficient exceeds the codebook's range.
int spectral_band_bits(const int * q, int len, int cb);

// Compute optimal section_data() partitioning across all window groups via dynamic programming.
// q_grouped holds interleaved spectral coefficients in bitstream order (group -> sfb -> win -> bin).
SectionPlan plan_sections(const int * q_grouped,
                          bool is_short,
                          int num_groups,
                          const int * group_len,
                          int max_sfb,
                          const int * swb_offset);

// Count bits of scale_factor_data() for active bands (sfb_cb[g][sfb] != 0) given global_gain and sf[g][sfb].
// Returns -1 if any differential scalefactor exceeds [-60, +60].
int count_scalefactor_bits(const SectionPlan & plan,
                           int global_gain,
                           const int sf[kNumShortWindows][kMaxSfbLong]);

void write_section_data(BitWriter & bw, const SectionPlan & plan, bool is_short);
void write_scalefactor_data(BitWriter & bw,
                            const SectionPlan & plan,
                            int global_gain,
                            const int sf[kNumShortWindows][kMaxSfbLong]);
void write_spectral_data(BitWriter & bw,
                         const SectionPlan & plan,
                         const int * q_grouped,
                         const int * group_len,
                         const int * swb_offset);

}  // namespace irodori::audio::aac
