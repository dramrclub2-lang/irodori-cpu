#pragma once

#include "audio/mp3-huffman.h"
#include "audio/mp3-psycho.h"
#include "audio/mp3-tables.h"

namespace irodori::audio::mp3 {

struct GranuleData {
    int block_type = kBlockNormal;
    int global_gain = 0;
    int scalefac_compress = 0;
    int scalefac_scale = 0;
    int preflag = 0;
    int subblock_gain[3] = {0, 0, 0};
    int scalefac_l[kSfbLongMax]{};
    int scalefac_s[kSfbShortMax][3]{};
    int ix[kSamplesPerGranule]{};
    HuffChoice huff;
    int part2_bits = 0;
    int part2_3_length = 0;
};

// Quantize one granule using nested rate (inner) and noise-shaping (outer) loops.
// scfsi[0..3] may be set to 1 on granule 1 when sharing long-block scalefactors with granule 0.
void quantize_granule(const float * xr,
                      const PsychoResult & psy,
                      int block_type,
                      int sr_index,
                      int bitrate_kbps,
                      int target_bits,
                      int max_bits,
                      GranuleData & gr);

// Select minimal scalefac_compress and update gr.part2_bits.
int compute_part2_bits(GranuleData & gr);

// Try sharing matching long-block scalefactor groups from gr0 into gr1 via scfsi[0..3],
// updating gr1.scalefac_compress, gr1.part2_bits, and gr1.part2_3_length when it saves bits.
void optimize_scfsi(const GranuleData & gr0, GranuleData & gr1, int scfsi[4]);

// Write a granule's scalefactors (part2) to bw; returns bits written.
int write_scalefactors(BitWriter & bw, const GranuleData & gr, int gr_idx, const int scfsi[4]);

}  // namespace irodori::audio::mp3
