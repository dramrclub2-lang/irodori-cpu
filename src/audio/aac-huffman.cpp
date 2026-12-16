#include "audio/aac-huffman.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <stdexcept>

#include "audio/bitwriter.h"

namespace irodori::audio::aac {

namespace {

constexpr int kInfBits = 1 << 24;

int escape_bits(int v) {
    int n = 0;
    while ((1 << (n + 5)) <= v) n++;
    return 2 * n + 5;
}

void write_escape(BitWriter & bw, int v) {
    int n = 0;
    while ((1 << (n + 5)) <= v) n++;
    if (n > 0) bw.put((1u << n) - 1u, n);
    bw.put(0u, 1);
    bw.put(static_cast<uint32_t>(v - (1 << (n + 4))), n + 4);
}

int section_header_bits(int sect_len, bool is_short) {
    const int esc = is_short ? 7 : 31;
    const int len_bits = is_short ? 3 : 5;
    return 4 + (sect_len / esc + 1) * len_bits;
}

// Even an entire frame of 512 pairs at 64 bits each fits in 16-bit lanes.
struct PairBits {
    uint16_t bits[7]{};
};

const auto & pair_costs() {
    static const auto table = [] {
        std::array<PairBits, 33 * 33> t{};
        for (int x = -16; x <= 16; ++x) {
            for (int y = -16; y <= 16; ++y) {
                auto & pair = t[(x + 16) * 33 + y + 16];
                for (int cb = 5; cb <= 11; ++cb) {
                    const Codebook & book = kCodebooks[cb];
                    if (std::max(std::abs(x), std::abs(y)) > book.lav) continue;
                    if (book.is_unsigned) {
                        const int index = std::abs(x) * (book.lav + 1) + std::abs(y);
                        pair.bits[cb - 5] = book.len[index] + (x != 0) + (y != 0);
                    } else {
                        pair.bits[cb - 5] = book.len[(x + 4) * 9 + y + 4];
                    }
                }
            }
        }
        return t;
    }();
    return table;
}

void band_costs(const int * q, int width, int * costs) {
    const auto & table = pair_costs();
    PairBits sum;
    int peak = 0;
    int escapes = 0;
    for (int i = 0; i < width; i += 2) {
        const int x = q[i], y = q[i + 1];
        const int ax = std::abs(x), ay = std::abs(y);
        peak = std::max({peak, ax, ay});
        if (ax >= 16) escapes += escape_bits(ax);
        if (ay >= 16) escapes += escape_bits(ay);
        const auto & pair = table[(std::clamp(x, -16, 16) + 16) * 33 + std::clamp(y, -16, 16) + 16];
        for (int j = 0; j < 7; ++j) sum.bits[j] += pair.bits[j];
    }
    costs[0] = peak ? kInfBits : 0;
    std::fill(costs + 1, costs + 5, kInfBits);
    for (int cb = 5; cb <= 10; ++cb) costs[cb] = peak <= kCodebooks[cb].lav ? sum.bits[cb - 5] : kInfBits;
    costs[11] = sum.bits[6] + escapes;
    if (peak > 2) return;

    int a = 0, b = 0, c = 0, d = 0;
    for (int i = 0; i < width; i += 4) {
        const int w = q[i], x = q[i + 1], y = q[i + 2], z = q[i + 3];
        if (peak <= 1) {
            const int idx = 40 + w * 27 + x * 9 + y * 3 + z;
            a += kCodebooks[1].len[idx];
            b += kCodebooks[2].len[idx];
        }
        const int idx = std::abs(w) * 27 + std::abs(x) * 9 + std::abs(y) * 3 + std::abs(z);
        const int signs = (w != 0) + (x != 0) + (y != 0) + (z != 0);
        c += kCodebooks[3].len[idx] + signs;
        d += kCodebooks[4].len[idx] + signs;
    }
    if (peak <= 1) {
        costs[1] = a;
        costs[2] = b;
    }
    costs[3] = c;
    costs[4] = d;
    // A zero band inside a nonzero section also repeats the previous scalefactor.
    if (peak == 0) {
        for (int cb = 1; cb <= 11; ++cb) ++costs[cb];
    }
}

}  // namespace

SectionPlan plan_sections(const int * q_grouped,
                          bool is_short,
                          int num_groups,
                          const int * group_len,
                          int max_sfb,
                          const int * swb_offset,
                          const bool * noise) {
    SectionPlan plan;
    plan.num_groups = num_groups;
    plan.max_sfb = max_sfb;
    if (max_sfb == 0) return plan;

    int group_off = 0;
    for (int g = 0; g < num_groups; g++) {
        const int gl = group_len[g];
        int band_cost[kMaxSfbLong][kNoise + 1];
        int dp[kMaxSfbLong + 1]{};
        int prev_s[kMaxSfbLong + 1], prev_cb[kMaxSfbLong + 1];
        int cost[kNoise + 1], start[kNoise + 1]{};
        std::fill(cost, cost + kNoise + 1, kInfBits);
        const int header = section_header_bits(1, is_short);
        const int escape = is_short ? 7 : 31;
        for (int s = 1; s <= max_sfb; ++s) {
            const int width = (swb_offset[s] - swb_offset[s - 1]) * gl;
            auto & row = band_cost[s - 1];
            if (noise && noise[g * max_sfb + s - 1]) {
                std::fill(row, row + kNoise, kInfBits);
                row[kNoise] = 0;
            } else {
                band_costs(q_grouped + group_off, width, row);
                row[12] = row[kNoise] = kInfBits;  // Book 12 is reserved.
            }
            group_off += width;
            dp[s] = kInfBits;
            for (int cb = 0; cb <= kNoise; ++cb) {
                const int bits = band_cost[s - 1][cb];
                if (bits == kInfBits) {
                    cost[cb] = kInfBits;
                    continue;
                }
                // Extending all possible starts adds the same cost unless
                // the winner needs another section length field.
                const int fresh = dp[s - 1] + header;
                if (fresh <= cost[cb]) {
                    start[cb] = s - 1;
                    cost[cb] = fresh;
                } else if ((s - start[cb]) % escape == 0) {
                    int tail = 0;
                    cost[cb] = fresh;
                    start[cb] = s - 1;
                    for (int i = s - 2; i >= 0 && band_cost[i][cb] != kInfBits; --i) {
                        tail += band_cost[i][cb];
                        const int value = dp[i] + section_header_bits(s - i, is_short) + tail;
                        if (value < cost[cb]) {
                            cost[cb] = value;
                            start[cb] = i;
                        }
                    }
                }
                cost[cb] += bits;
                if (cost[cb] < dp[s]) {
                    dp[s] = cost[cb];
                    prev_s[s] = start[cb];
                    prev_cb[s] = cb;
                }
            }
        }

        // Reconstruct sections in ascending order.
        Section rev[kMaxSfbLong];
        int n_sec = 0;
        for (int cur = max_sfb; cur > 0; cur = prev_s[cur]) {
            rev[n_sec++] = {prev_cb[cur], prev_s[cur], cur};
        }
        plan.num_sec[g] = n_sec;
        for (int i = 0; i < n_sec; i++) {
            const Section & sec = rev[n_sec - 1 - i];
            plan.sec[g][i] = sec;
            plan.section_bits += section_header_bits(sec.end - sec.start, is_short);
            for (int s = sec.start; s < sec.end; s++) {
                plan.sfb_cb[g][s] = sec.cb;
                // Subtract the +1 zero-band scalefactor estimate back out of spectral_bits (counted in sf bits).
                int real_spec = band_cost[s][sec.cb];
                if (band_cost[s][0] == 0 && sec.cb != 0) real_spec -= 1;
                plan.spectral_bits += real_spec;
            }
        }
    }
    return plan;
}

namespace {

// Spectral and noise bands have separate DPCM histories. The first
// noise energy uses a 9-bit offset relative to global_gain - 90.
int scalefactors(BitWriter * bw, const SectionPlan & plan, int global_gain,
                 const int sf[kNumShortWindows][kMaxSfbLong]) {
    int spectral = global_gain;
    int noise = global_gain - 90;
    bool first_noise = true;
    int bits = 0;
    for (int g = 0; g < plan.num_groups; ++g) {
        for (int s = 0; s < plan.max_sfb; ++s) {
            const int cb = plan.sfb_cb[g][s];
            if (cb == 0) continue;
            int & prev = cb == kNoise ? noise : spectral;
            const int diff = sf[g][s] - prev;
            prev = sf[g][s];
            if (cb == kNoise && first_noise) {
                if (diff < -256 || diff > 255) throw std::logic_error("AAC noise energy out of range");
                if (bw) bw->put(diff + 256, 9);
                bits += 9;
                first_noise = false;
            } else {
                if (diff < -60 || diff > 60) throw std::logic_error("AAC scalefactor delta out of range");
                if (bw) bw->put(kSfHuffCod[diff + 60], kSfHuffLen[diff + 60]);
                bits += kSfHuffLen[diff + 60];
            }
        }
    }
    return bits;
}

}  // namespace

int count_scalefactor_bits(const SectionPlan & plan,
                           int global_gain,
                           const int sf[kNumShortWindows][kMaxSfbLong]) {
    return scalefactors(nullptr, plan, global_gain, sf);
}

void write_section_data(BitWriter & bw, const SectionPlan & plan, bool is_short) {
    const int esc = is_short ? 7 : 31;
    const int len_bits = is_short ? 3 : 5;
    for (int g = 0; g < plan.num_groups; g++) {
        for (int i = 0; i < plan.num_sec[g]; i++) {
            const Section & sec = plan.sec[g][i];
            bw.put(static_cast<uint32_t>(sec.cb), 4);
            int rem = sec.end - sec.start;
            while (rem >= esc) {
                bw.put(static_cast<uint32_t>(esc), len_bits);
                rem -= esc;
            }
            bw.put(static_cast<uint32_t>(rem), len_bits);
        }
    }
}

void write_scalefactor_data(BitWriter & bw,
                            const SectionPlan & plan,
                            int global_gain,
                            const int sf[kNumShortWindows][kMaxSfbLong]) {
    scalefactors(&bw, plan, global_gain, sf);
}

void write_spectral_data(BitWriter & bw,
                         const SectionPlan & plan,
                         const int * q_grouped,
                         const int * group_len,
                         const int * swb_offset) {
    int group_off = 0;
    for (int g = 0; g < plan.num_groups; g++) {
        const int gl = group_len[g];
        int sfb_off[kMaxSfbLong + 1];
        sfb_off[0] = group_off;
        for (int s = 0; s < plan.max_sfb; s++) {
            sfb_off[s + 1] = sfb_off[s] + (swb_offset[s + 1] - swb_offset[s]) * gl;
        }
        group_off = sfb_off[plan.max_sfb];

        for (int i = 0; i < plan.num_sec[g]; i++) {
            const Section & sec = plan.sec[g][i];
            if (sec.cb == 0 || sec.cb == kNoise) continue;
            const Codebook & book = kCodebooks[sec.cb];
            const int start = sfb_off[sec.start];
            const int end = sfb_off[sec.end];

            if (book.dim == 4) {
                if (!book.is_unsigned) {
                    for (int k = start; k < end; k += 4) {
                        const int idx = ((q_grouped[k] + 1) * 27) + ((q_grouped[k + 1] + 1) * 9) +
                                        ((q_grouped[k + 2] + 1) * 3) + (q_grouped[k + 3] + 1);
                        bw.put(book.cod[idx], book.len[idx]);
                    }
                } else {
                    for (int k = start; k < end; k += 4) {
                        const int aw = std::abs(q_grouped[k]), ax = std::abs(q_grouped[k + 1]);
                        const int ay = std::abs(q_grouped[k + 2]), az = std::abs(q_grouped[k + 3]);
                        const int idx = (aw * 27) + (ax * 9) + (ay * 3) + az;
                        bw.put(book.cod[idx], book.len[idx]);
                        if (aw != 0) bw.put(q_grouped[k] < 0 ? 1u : 0u, 1);
                        if (ax != 0) bw.put(q_grouped[k + 1] < 0 ? 1u : 0u, 1);
                        if (ay != 0) bw.put(q_grouped[k + 2] < 0 ? 1u : 0u, 1);
                        if (az != 0) bw.put(q_grouped[k + 3] < 0 ? 1u : 0u, 1);
                    }
                }
            } else if (!book.is_unsigned) {
                for (int k = start; k < end; k += 2) {
                    const int idx = (q_grouped[k] + 4) * 9 + (q_grouped[k + 1] + 4);
                    bw.put(book.cod[idx], book.len[idx]);
                }
            } else if (sec.cb < 11) {
                const int mod = book.lav + 1;
                for (int k = start; k < end; k += 2) {
                    const int ay = std::abs(q_grouped[k]), az = std::abs(q_grouped[k + 1]);
                    const int idx = ay * mod + az;
                    bw.put(book.cod[idx], book.len[idx]);
                    if (ay != 0) bw.put(q_grouped[k] < 0 ? 1u : 0u, 1);
                    if (az != 0) bw.put(q_grouped[k + 1] < 0 ? 1u : 0u, 1);
                }
            } else {
                // CB 11: codeword, then sign bits, then escape sequences (ISO/IEC 13818-7 Section 9.3).
                for (int k = start; k < end; k += 2) {
                    const int ay = std::abs(q_grouped[k]), az = std::abs(q_grouped[k + 1]);
                    const int ty = std::min(ay, 16);
                    const int tz = std::min(az, 16);
                    const int idx = ty * 17 + tz;
                    bw.put(book.cod[idx], book.len[idx]);
                    if (ay != 0) bw.put(q_grouped[k] < 0 ? 1u : 0u, 1);
                    if (az != 0) bw.put(q_grouped[k + 1] < 0 ? 1u : 0u, 1);
                    if (ay >= 16) write_escape(bw, ay);
                    if (az >= 16) write_escape(bw, az);
                }
            }
        }
    }
}

}  // namespace irodori::audio::aac
