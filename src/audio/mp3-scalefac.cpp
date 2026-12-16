#include "audio/mp3-quant.h"

#include <algorithm>

#include "audio/bitwriter.h"

namespace irodori::audio::mp3 {

namespace {

int bits_needed(int max_val) {
    if (max_val <= 0) return 0;
    if (max_val <= 1) return 1;
    if (max_val <= 3) return 2;
    if (max_val <= 7) return 3;
    return 4;
}

int choose_sc_compress(int max1, int max2, int n1, int n2, int & out_bits) {
    const int need1 = bits_needed(max1);
    const int need2 = bits_needed(max2);
    int best_sc = 0;
    int best_bits = 10000;
    for (int sc = 0; sc < 16; sc++) {
        if (kSlen1[sc] < need1 || kSlen2[sc] < need2) continue;
        const int b = n1 * kSlen1[sc] + n2 * kSlen2[sc];
        if (b < best_bits) {
            best_bits = b;
            best_sc = sc;
        }
    }
    out_bits = best_bits;
    return best_sc;
}

}  // namespace

int compute_part2_bits(GranuleData & gr) {
    int bits = 0;
    if (gr.block_type == kBlockShort) {
        int max1 = 0, max2 = 0;
        for (int s = 0; s < 6; s++) {
            for (int w = 0; w < 3; w++) max1 = std::max(max1, gr.scalefac_s[s][w]);
        }
        for (int s = 6; s < 12; s++) {
            for (int w = 0; w < 3; w++) max2 = std::max(max2, gr.scalefac_s[s][w]);
        }
        gr.scalefac_compress = choose_sc_compress(max1, max2, 18, 18, bits);
    } else {
        int max1 = 0, max2 = 0;
        for (int s = 0; s < 11; s++) max1 = std::max(max1, gr.scalefac_l[s]);
        for (int s = 11; s < 21; s++) max2 = std::max(max2, gr.scalefac_l[s]);
        gr.scalefac_compress = choose_sc_compress(max1, max2, 11, 10, bits);
    }
    gr.part2_bits = bits;
    return bits;
}

void optimize_scfsi(const GranuleData & gr0, GranuleData & gr1, int scfsi[4]) {
    scfsi[0] = scfsi[1] = scfsi[2] = scfsi[3] = 0;
    if (gr0.block_type == kBlockShort || gr1.block_type == kBlockShort) return;
    static constexpr int kRanges[4][2] = {{0, 6}, {6, 11}, {11, 16}, {16, 21}};

    int cand[4] = {0, 0, 0, 0};
    for (int g = 0; g < 4; g++) {
        bool equal = true;
        for (int s = kRanges[g][0]; s < kRanges[g][1]; s++) {
            if (gr0.scalefac_l[s] != gr1.scalefac_l[s]) {
                equal = false;
                break;
            }
        }
        cand[g] = equal ? 1 : 0;
    }

    int max1 = 0, max2 = 0;
    int n1 = 0, n2 = 0;
    if (!cand[0]) {
        n1 += 6;
        for (int s = 0; s < 6; s++) max1 = std::max(max1, gr1.scalefac_l[s]);
    }
    if (!cand[1]) {
        n1 += 5;
        for (int s = 6; s < 11; s++) max1 = std::max(max1, gr1.scalefac_l[s]);
    }
    if (!cand[2]) {
        n2 += 5;
        for (int s = 11; s < 16; s++) max2 = std::max(max2, gr1.scalefac_l[s]);
    }
    if (!cand[3]) {
        n2 += 5;
        for (int s = 16; s < 21; s++) max2 = std::max(max2, gr1.scalefac_l[s]);
    }

    int new_bits = 0;
    const int new_sc = choose_sc_compress(max1, max2, n1, n2, new_bits);
    if (new_bits < gr1.part2_bits) {
        for (int g = 0; g < 4; g++) scfsi[g] = cand[g];
        gr1.scalefac_compress = new_sc;
        gr1.part2_bits = new_bits;
        gr1.part2_3_length = gr1.part2_bits + gr1.huff.bits;
    }
}

int write_scalefactors(BitWriter & bw, const GranuleData & gr, int gr_idx, const int scfsi[4]) {
    const size_t start = bw.bit_pos();
    const int slen1 = kSlen1[gr.scalefac_compress];
    const int slen2 = kSlen2[gr.scalefac_compress];

    if (gr.block_type == kBlockShort) {
        for (int s = 0; s < 6; s++) {
            for (int w = 0; w < 3; w++) bw.put(static_cast<uint32_t>(gr.scalefac_s[s][w]), slen1);
        }
        for (int s = 6; s < 12; s++) {
            for (int w = 0; w < 3; w++) bw.put(static_cast<uint32_t>(gr.scalefac_s[s][w]), slen2);
        }
    } else {
        if (gr_idx == 0 || !scfsi[0]) {
            for (int s = 0; s < 6; s++) bw.put(static_cast<uint32_t>(gr.scalefac_l[s]), slen1);
        }
        if (gr_idx == 0 || !scfsi[1]) {
            for (int s = 6; s < 11; s++) bw.put(static_cast<uint32_t>(gr.scalefac_l[s]), slen1);
        }
        if (gr_idx == 0 || !scfsi[2]) {
            for (int s = 11; s < 16; s++) bw.put(static_cast<uint32_t>(gr.scalefac_l[s]), slen2);
        }
        if (gr_idx == 0 || !scfsi[3]) {
            for (int s = 16; s < 21; s++) bw.put(static_cast<uint32_t>(gr.scalefac_l[s]), slen2);
        }
    }
    return static_cast<int>(bw.bit_pos() - start);
}

}  // namespace irodori::audio::mp3
