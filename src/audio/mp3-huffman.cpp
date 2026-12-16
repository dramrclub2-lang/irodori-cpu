#include "audio/mp3-huffman.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>

#include "audio/bitwriter.h"
#include "audio/mp3-tables.h"

namespace irodori::audio::mp3 {

namespace {

// Distinct non-empty base table IDs from ISO/IEC 11172-3 Table 3-B.7.
constexpr int kBaseIds[15] = {1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 24};

// Candidate table IDs for a given max_val (excluding escape tables when max_val > 15).
int min_linbits_table_16(int max_val) {
    for (int t = 16; t <= 23; t++) {
        if (15 + (1 << kHuffTables[t].linbits) - 1 >= max_val) return t;
    }
    return 23;
}

int min_linbits_table_24(int max_val) {
    for (int t = 24; t <= 31; t++) {
        if (15 + (1 << kHuffTables[t].linbits) - 1 >= max_val) return t;
    }
    return 31;
}

int count_region_direct(const int * ix, int start, int end, int table_id) {
    if (start >= end) return 0;
    if (table_id == 0) return 0;
    const HuffTable & tbl = kHuffTables[table_id];
    const int xlen = tbl.xlen;
    const int lb = tbl.linbits;
    int bits = 0;
    for (int i = start; i < end; i += 2) {
        const int ax = std::abs(ix[i]);
        const int ay = std::abs(ix[i + 1]);
        const int tx = ax >= 15 && lb > 0 ? 15 : ax;
        const int ty = ay >= 15 && lb > 0 ? 15 : ay;
        bits += tbl.hlen[tx * xlen + ty];
        if (ax != 0) bits += 1 + (tx == 15 ? lb : 0);
        if (ay != 0) bits += 1 + (ty == 15 ? lb : 0);
    }
    return bits;
}

void best_table_direct(const int * ix, int start, int end, int & best_t, int & best_bits) {
    if (start >= end) {
        best_t = 0;
        best_bits = 0;
        return;
    }
    int max_val = 0;
    for (int i = start; i < end; i++) max_val = std::max(max_val, std::abs(ix[i]));
    if (max_val == 0) {
        best_t = 0;
        best_bits = 0;
        return;
    }
    int candidates[4];
    int n_cand = 0;
    if (max_val == 1) {
        candidates[n_cand++] = 1;
    } else if (max_val == 2) {
        candidates[n_cand++] = 2;
        candidates[n_cand++] = 3;
    } else if (max_val == 3) {
        candidates[n_cand++] = 5;
        candidates[n_cand++] = 6;
    } else if (max_val <= 5) {
        candidates[n_cand++] = 7;
        candidates[n_cand++] = 8;
        candidates[n_cand++] = 9;
    } else if (max_val <= 7) {
        candidates[n_cand++] = 10;
        candidates[n_cand++] = 11;
        candidates[n_cand++] = 12;
    } else if (max_val <= 15) {
        candidates[n_cand++] = 13;
        candidates[n_cand++] = 15;
    } else {
        candidates[n_cand++] = min_linbits_table_16(max_val);
        candidates[n_cand++] = min_linbits_table_24(max_val);
    }
    best_t = candidates[0];
    best_bits = INT_MAX;
    for (int c = 0; c < n_cand; c++) {
        const int b = count_region_direct(ix, start, end, candidates[c]);
        if (b < best_bits) {
            best_bits = b;
            best_t = candidates[c];
        }
    }
}

void write_region(BitWriter & bw, const int * ix, int start, int end, int table_id) {
    if (start >= end || table_id == 0) return;
    const HuffTable & tbl = kHuffTables[table_id];
    const int xlen = tbl.xlen;
    const int lb = tbl.linbits;
    for (int i = start; i < end; i += 2) {
        const int x = ix[i];
        const int y = ix[i + 1];
        const int ax = std::abs(x);
        const int ay = std::abs(y);
        const int tx = ax >= 15 && lb > 0 ? 15 : ax;
        const int ty = ay >= 15 && lb > 0 ? 15 : ay;
        const int idx = tx * xlen + ty;
        bw.put(tbl.hcod[idx], tbl.hlen[idx]);
        if (lb > 0 && tx == 15) bw.put(static_cast<uint32_t>(ax - 15), lb);
        if (ax != 0) bw.put(x < 0 ? 1u : 0u, 1);
        if (lb > 0 && ty == 15) bw.put(static_cast<uint32_t>(ay - 15), lb);
        if (ay != 0) bw.put(y < 0 ? 1u : 0u, 1);
    }
}

}  // namespace

HuffChoice choose_huffman(const int * ix, int block_type, int sr_index) {
    HuffChoice out;

    // Locate end of non-zero lines rounded up to even.
    int rzero = kSamplesPerGranule;
    while (rzero >= 2 && ix[rzero - 1] == 0 && ix[rzero - 2] == 0) rzero -= 2;

    // Locate count1 region of quadruples with |x| <= 1 right below rzero.
    int c1_end = rzero;
    if ((c1_end & 2) != 0 && c1_end + 2 <= kSamplesPerGranule &&
        std::abs(ix[c1_end - 1]) <= 1 && std::abs(ix[c1_end - 2]) <= 1) {
        c1_end += 2;
    }
    int bv_end = c1_end;
    while (bv_end >= 4 && std::abs(ix[bv_end - 1]) <= 1 && std::abs(ix[bv_end - 2]) <= 1 &&
           std::abs(ix[bv_end - 3]) <= 1 && std::abs(ix[bv_end - 4]) <= 1) {
        bv_end -= 4;
    }

    // Count bits for count1 tables A and B.
    int bits_a = 0, bits_b = 0;
    for (int i = bv_end; i < c1_end; i += 4) {
        const int v = std::abs(ix[i]);
        const int w = std::abs(ix[i + 1]);
        const int x = std::abs(ix[i + 2]);
        const int y = std::abs(ix[i + 3]);
        const int signs = v + w + x + y;
        const int idx = (v << 3) | (w << 2) | (x << 1) | y;
        bits_a += kQuadLenA[idx] + signs;
        bits_b += 4 + signs;
    }
    const int count1_bits = std::min(bits_a, bits_b);
    out.count1_table = (bits_b < bits_a) ? 1 : 0;
    out.big_values = bv_end / 2;
    out.count1 = (c1_end - bv_end) / 4;

    if (bv_end == 0) {
        out.region0_count = (block_type == kBlockShort) ? 8 : (block_type != kBlockNormal ? 7 : 0);
        out.region1_count = 0;
        out.bits = count1_bits;
        return out;
    }

    if (block_type != kBlockNormal) {
        // Window-switching blocks have fixed region1_start = 36 and no region 2.
        const int r1 = std::min(36, bv_end);
        int t0 = 0, b0 = 0, t1 = 0, b1 = 0;
        best_table_direct(ix, 0, r1, t0, b0);
        best_table_direct(ix, r1, bv_end, t1, b1);
        out.table_select[0] = t0;
        out.table_select[1] = t1;
        out.table_select[2] = 0;
        out.region0_count = (block_type == kBlockShort) ? 8 : 7;
        out.region1_count = 0;
        out.bits = b0 + b1 + count1_bits;
        return out;
    }

    // Normal block: precompute per-band prefix sums for all 15 base tables to search all (r0, r1) in O(1).
    const int * sfb = kSfbLong[sr_index];
    int band_end[22];
    int band_max[22];
    int n_bands = 0;
    for (int b = 0; b < 22; b++) {
        if (sfb[b] >= bv_end) break;
        band_end[b] = std::min(sfb[b + 1], bv_end);
        int mv = 0;
        for (int i = sfb[b]; i < band_end[b]; i++) mv = std::max(mv, std::abs(ix[i]));
        band_max[b] = mv;
        n_bands = b + 1;
    }

    std::array<std::array<int, 23>, 15> pref_bits{};
    std::array<int, 23> pref_esc{};
    for (int b = 0; b < n_bands; b++) {
        int esc = 0;
        for (int i = sfb[b]; i < band_end[b]; i++) {
            if (std::abs(ix[i]) >= 15) esc++;
        }
        pref_esc[b + 1] = pref_esc[b] + esc;
        for (int bi = 0; bi < 15; bi++) {
            const int tid = kBaseIds[bi];
            const HuffTable & tbl = kHuffTables[tid];
            int bits = 0;
            if (band_max[b] < tbl.xlen || tid == 16 || tid == 24) {
                const bool is_esc = (tid == 16 || tid == 24);
                for (int i = sfb[b]; i < band_end[b]; i += 2) {
                    const int ax = std::abs(ix[i]);
                    const int ay = std::abs(ix[i + 1]);
                    const int tx = (is_esc && ax >= 15) ? 15 : ax;
                    const int ty = (is_esc && ay >= 15) ? 15 : ay;
                    bits += tbl.hlen[tx * tbl.xlen + ty] + (ax != 0 ? 1 : 0) + (ay != 0 ? 1 : 0);
                }
            }
            pref_bits[bi][b + 1] = pref_bits[bi][b] + bits;
        }
    }

    auto best_for_bands = [&](int b0, int b1, int & best_t, int & best_b) {
        if (b0 >= b1) {
            best_t = 0;
            best_b = 0;
            return;
        }
        int mv = 0;
        for (int b = b0; b < b1; b++) mv = std::max(mv, band_max[b]);
        if (mv == 0) {
            best_t = 0;
            best_b = 0;
            return;
        }
        auto eval_base = [&](int bi, int tid) {
            const int lb = kHuffTables[tid].linbits;
            return (pref_bits[bi][b1] - pref_bits[bi][b0]) + lb * (pref_esc[b1] - pref_esc[b0]);
        };
        best_b = INT_MAX;
        best_t = 0;
        auto try_one = [&](int bi, int tid) {
            const int b = eval_base(bi, tid);
            if (b < best_b) {
                best_b = b;
                best_t = tid;
            }
        };
        if (mv == 1) {
            try_one(0, 1);
        } else if (mv == 2) {
            try_one(1, 2);
            try_one(2, 3);
        } else if (mv == 3) {
            try_one(3, 5);
            try_one(4, 6);
        } else if (mv <= 5) {
            try_one(5, 7);
            try_one(6, 8);
            try_one(7, 9);
        } else if (mv <= 7) {
            try_one(8, 10);
            try_one(9, 11);
            try_one(10, 12);
        } else if (mv <= 15) {
            try_one(11, 13);
            try_one(12, 15);
        } else {
            try_one(13, min_linbits_table_16(mv));
            try_one(14, min_linbits_table_24(mv));
        }
    };

    int best_total = INT_MAX;
    const int max_r0 = std::min(15, n_bands - 1);
    for (int r0 = 0; r0 <= max_r0; r0++) {
        const int b1 = r0 + 1;  // end band of region 0
        int t0 = 0, bits0 = 0;
        best_for_bands(0, b1, t0, bits0);
        if (bits0 >= best_total) continue;
        const int max_r1 = std::min(7, std::max(0, n_bands - b1 - 1));
        for (int r1 = 0; r1 <= max_r1; r1++) {
            const int b2 = std::min(n_bands, b1 + r1 + 1);
            int t1 = 0, bits1 = 0, t2 = 0, bits2 = 0;
            best_for_bands(b1, b2, t1, bits1);
            best_for_bands(b2, n_bands, t2, bits2);
            const int total = bits0 + bits1 + bits2;
            if (total < best_total) {
                best_total = total;
                out.region0_count = r0;
                out.region1_count = r1;
                out.table_select[0] = t0;
                out.table_select[1] = t1;
                out.table_select[2] = t2;
            }
        }
    }
    out.bits = best_total + count1_bits;
    return out;
}

int write_huffman(BitWriter & bw, const int * ix, const HuffChoice & choice, int block_type, int sr_index) {
    const size_t start_pos = bw.bit_pos();
    const int bv_end = choice.big_values * 2;

    if (bv_end > 0) {
        if (block_type != kBlockNormal) {
            const int r1 = std::min(36, bv_end);
            write_region(bw, ix, 0, r1, choice.table_select[0]);
            write_region(bw, ix, r1, bv_end, choice.table_select[1]);
        } else {
            const int * sfb = kSfbLong[sr_index];
            const int r1 = std::min(sfb[choice.region0_count + 1], bv_end);
            const int r2_idx = std::min(22, choice.region0_count + choice.region1_count + 2);
            const int r2 = std::min(sfb[r2_idx], bv_end);
            write_region(bw, ix, 0, r1, choice.table_select[0]);
            write_region(bw, ix, r1, r2, choice.table_select[1]);
            write_region(bw, ix, r2, bv_end, choice.table_select[2]);
        }
    }

    const int c1_end = bv_end + choice.count1 * 4;
    for (int i = bv_end; i < c1_end; i += 4) {
        const int v = ix[i];
        const int w = ix[i + 1];
        const int x = ix[i + 2];
        const int y = ix[i + 3];
        const int idx = ((v != 0) << 3) | ((w != 0) << 2) | ((x != 0) << 1) | (y != 0);
        if (choice.count1_table == 0) {
            bw.put(kQuadCodA[idx], kQuadLenA[idx]);
        } else {
            bw.put(static_cast<uint32_t>((~idx) & 0xF), 4);
        }
        if (v != 0) bw.put(v < 0 ? 1u : 0u, 1);
        if (w != 0) bw.put(w < 0 ? 1u : 0u, 1);
        if (x != 0) bw.put(x < 0 ? 1u : 0u, 1);
        if (y != 0) bw.put(y < 0 ? 1u : 0u, 1);
    }

    return static_cast<int>(bw.bit_pos() - start_pos);
}

}  // namespace irodori::audio::mp3
