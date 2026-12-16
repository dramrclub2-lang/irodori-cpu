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

// Lane 15 counts escape values. The longest table and 288 pairs fit in 16 bits.
using Costs = std::array<uint16_t, 16>;

const auto kPairCosts = [] {
    std::array<Costs, 256> costs{};
    for (int x = 0; x <= 15; ++x) {
        for (int y = 0; y <= 15; ++y) {
            Costs & pair = costs[16 * x + y];
            for (int i = 0; i < 15; ++i) {
                const HuffTable & t = kHuffTables[kBaseIds[i]];
                if (x < t.xlen && y < t.xlen) pair[i] = t.hlen[x * t.xlen + y] + (x != 0) + (y != 0);
            }
            pair[15] = (x == 15) + (y == 15);
        }
    }
    return costs;
}();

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

// A table's cost is used only if the peak fits it. Larger pairs contributed zero.
int accumulate_pairs(const int * ix, int start, int end, Costs & sum) {
    int peak = 0;
    for (int i = start; i < end; i += 2) {
        const int x = std::abs(ix[i]);
        const int y = std::abs(ix[i + 1]);
        peak = std::max(peak, std::max(x, y));
        const Costs & pair = kPairCosts[16 * std::min(x, 15) + std::min(y, 15)];
        for (int k = 0; k < 16; ++k) sum[k] += pair[k];
    }
    return peak;
}

struct Region {
    int table;
    int bits;
};

Region best_region(const Costs & left, const Costs & right, int peak) {
    if (!peak) return {0, 0};
    if (peak > 15) {
        const int t = min_linbits_table_16(peak);
        const int u = min_linbits_table_24(peak);
        const int escapes = right[15] - left[15];
        const int a = right[13] - left[13] + escapes * kHuffTables[t].linbits;
        const int b = right[14] - left[14] + escapes * kHuffTables[u].linbits;
        return a <= b ? Region{t, a} : Region{u, b};
    }
    constexpr int first[] = {0, 0, 1, 3, 5, 5, 8, 8, 11, 11, 11, 11, 11, 11, 11, 11};
    const int start = first[peak];
    const int count = peak == 1 ? 1 : (peak >= 4 && peak <= 7 ? 3 : 2);
    Region best{kBaseIds[start], right[start] - left[start]};
    for (int i = start + 1; i < start + count; ++i) {
        const int bits = right[i] - left[i];
        if (bits < best.bits) best = {kBaseIds[i], bits};
    }
    return best;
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
        Costs left{}, right{};
        const int peak0 = accumulate_pairs(ix, 0, r1, left);
        const int peak1 = accumulate_pairs(ix, r1, bv_end, right);
        const auto first = best_region({}, left, peak0);
        const auto second = best_region({}, right, peak1);
        out.table_select[0] = first.table;
        out.table_select[1] = second.table;
        out.region0_count = (block_type == kBlockShort) ? 8 : 7;
        out.bits = first.bits + second.bits + count1_bits;
        return out;
    }

    const int * sfb = kSfbLong[sr_index];
    Costs prefix[kSfbLongMax + 1];
    prefix[0] = {};
    int maxima[kSfbLongMax];
    int n = 0;
    for (; sfb[n] < bv_end; ++n) {
        const int end = std::min(sfb[n + 1], bv_end);
        prefix[n + 1] = prefix[n];
        maxima[n] = accumulate_pairs(ix, sfb[n], end, prefix[n + 1]);
    }

    auto cost = [&](int begin, int end, int peak) {
        return best_region(prefix[begin], prefix[end], peak);
    };
    Region tail[kSfbLongMax + 1];
    tail[n] = {0, 0};
    int peak = 0;
    for (int i = n - 1; i >= 2; --i) {
        peak = std::max(peak, maxima[i]);
        tail[i] = cost(i, n, peak);
    }
    int best_total = INT_MAX;
    int first_peak = 0;
    for (int i = 1; i <= std::min(16, n); ++i) {
        first_peak = std::max(first_peak, maxima[i - 1]);
        const Region first = cost(0, i, first_peak);
        if (first.bits >= best_total) continue;
        int middle_peak = 0;
        for (int j = std::min(i + 1, n); j <= std::min(i + 8, n); ++j) {
            if (j > i) middle_peak = std::max(middle_peak, maxima[j - 1]);
            const Region middle = cost(i, j, middle_peak);
            const int total = first.bits + middle.bits + tail[j].bits;
            if (total < best_total) {
                best_total = total;
                out.region0_count = i - 1;
                out.region1_count = std::max(0, j - i - 1);
                out.table_select[0] = first.table;
                out.table_select[1] = middle.table;
                out.table_select[2] = tail[j].table;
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
