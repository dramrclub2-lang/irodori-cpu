#include "audio/aac-huffman.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cstdlib>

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

}  // namespace

int spectral_band_bits(const int * q, int len, int cb) {
    if (cb == 0) {
        for (int i = 0; i < len; i++) {
            if (q[i] != 0) return kInfBits;
        }
        return 0;
    }
    const Codebook & book = kCodebooks[cb];
    int bits = 0;
    if (book.dim == 4) {
        if (!book.is_unsigned) {
            // CB 1, 2: signed quads in [-1, 1], mod = 3, off = 1.
            for (int i = 0; i < len; i += 4) {
                const int w = q[i], x = q[i + 1], y = q[i + 2], z = q[i + 3];
                if (std::abs(w) > 1 || std::abs(x) > 1 || std::abs(y) > 1 || std::abs(z) > 1) return kInfBits;
                const int idx = ((w + 1) * 27) + ((x + 1) * 9) + ((y + 1) * 3) + (z + 1);
                bits += book.len[idx];
            }
        } else {
            // CB 3, 4: unsigned quads in [0, 2], mod = 3, sign bits follow.
            for (int i = 0; i < len; i += 4) {
                const int aw = std::abs(q[i]), ax = std::abs(q[i + 1]);
                const int ay = std::abs(q[i + 2]), az = std::abs(q[i + 3]);
                if (aw > 2 || ax > 2 || ay > 2 || az > 2) return kInfBits;
                const int idx = (aw * 27) + (ax * 9) + (ay * 3) + az;
                bits += book.len[idx] + (aw != 0) + (ax != 0) + (ay != 0) + (az != 0);
            }
        }
    } else if (!book.is_unsigned) {
        // CB 5, 6: signed pairs in [-4, 4], mod = 9, off = 4.
        for (int i = 0; i < len; i += 2) {
            const int y = q[i], z = q[i + 1];
            if (std::abs(y) > 4 || std::abs(z) > 4) return kInfBits;
            const int idx = (y + 4) * 9 + (z + 4);
            bits += book.len[idx];
        }
    } else if (cb < 11) {
        // CB 7, 8 (lav=7, mod=8) and CB 9, 10 (lav=12, mod=13).
        const int lav = book.lav;
        const int mod = lav + 1;
        for (int i = 0; i < len; i += 2) {
            const int ay = std::abs(q[i]), az = std::abs(q[i + 1]);
            if (ay > lav || az > lav) return kInfBits;
            const int idx = ay * mod + az;
            bits += book.len[idx] + (ay != 0) + (az != 0);
        }
    } else {
        // CB 11: unsigned pairs with escape >= 16, mod = 17.
        for (int i = 0; i < len; i += 2) {
            const int ay = std::abs(q[i]), az = std::abs(q[i + 1]);
            const int ty = std::min(ay, 16);
            const int tz = std::min(az, 16);
            bits += book.len[ty * 17 + tz] + (ay != 0) + (az != 0);
            if (ay >= 16) bits += escape_bits(ay);
            if (az >= 16) bits += escape_bits(az);
        }
    }
    return bits;
}

SectionPlan plan_sections(const int * q_grouped,
                          bool is_short,
                          int num_groups,
                          const int * group_len,
                          int max_sfb,
                          const int * swb_offset) {
    SectionPlan plan;
    plan.num_groups = num_groups;
    plan.max_sfb = max_sfb;
    if (max_sfb == 0) return plan;

    int group_off = 0;
    for (int g = 0; g < num_groups; g++) {
        const int gl = group_len[g];
        // Precompute per-band costs for every codebook 0..11.
        int band_cost[kMaxSfbLong][12];
        int pref[12][kMaxSfbLong + 1]{};
        bool band_is_zero[kMaxSfbLong]{};

        int off = group_off;
        for (int s = 0; s < max_sfb; s++) {
            const int width = (swb_offset[s + 1] - swb_offset[s]) * gl;
            const int * qs = q_grouped + off;
            off += width;

            bool all_zero = true;
            for (int i = 0; i < width; i++) {
                if (qs[i] != 0) {
                    all_zero = false;
                    break;
                }
            }
            band_is_zero[s] = all_zero;
            for (int cb = 0; cb < 12; cb++) {
                int c = spectral_band_bits(qs, width, cb);
                // Account for the 1-bit dpcm=0 scalefactor cost if an all-zero band merges into a non-zero section.
                if (all_zero && cb != 0 && c < kInfBits) c += 1;
                band_cost[s][cb] = c;
                pref[cb][s + 1] = std::min(kInfBits, pref[cb][s] + c);
            }
        }
        group_off = off;

        // DP over sections: dp[s] = min (section header + spectral) bits for bands [0..s).
        int dp[kMaxSfbLong + 1];
        int prev_s[kMaxSfbLong + 1];
        int prev_cb[kMaxSfbLong + 1];
        std::fill(dp, dp + max_sfb + 1, kInfBits);
        dp[0] = 0;
        prev_s[0] = -1;
        prev_cb[0] = -1;

        for (int s = 1; s <= max_sfb; s++) {
            for (int cb = 0; cb < 12; cb++) {
                if (band_cost[s - 1][cb] >= kInfBits) continue;
                for (int k = s - 1; k >= 0; k--) {
                    if (band_cost[k][cb] >= kInfBits) break;
                    if (dp[k] >= kInfBits) continue;
                    const int spec_b = pref[cb][s] - pref[cb][k];
                    const int cand = dp[k] + section_header_bits(s - k, is_short) + spec_b;
                    if (cand < dp[s]) {
                        dp[s] = cand;
                        prev_s[s] = k;
                        prev_cb[s] = cb;
                    }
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
                if (band_is_zero[s] && sec.cb != 0) real_spec -= 1;
                plan.spectral_bits += real_spec;
            }
        }
    }
    return plan;
}

int count_scalefactor_bits(const SectionPlan & plan,
                           int global_gain,
                           const int sf[kNumShortWindows][kMaxSfbLong]) {
    int prev = global_gain;
    int bits = 0;
    for (int g = 0; g < plan.num_groups; g++) {
        for (int s = 0; s < plan.max_sfb; s++) {
            if (plan.sfb_cb[g][s] == 0) continue;
            const int diff = sf[g][s] - prev;
            if (diff < -60 || diff > 60) return -1;
            bits += kSfHuffLen[diff + 60];
            prev = sf[g][s];
        }
    }
    return bits;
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
    int prev = global_gain;
    for (int g = 0; g < plan.num_groups; g++) {
        for (int s = 0; s < plan.max_sfb; s++) {
            if (plan.sfb_cb[g][s] == 0) continue;
            const int diff = std::clamp(sf[g][s] - prev, -60, 60);
            bw.put(kSfHuffCod[diff + 60], kSfHuffLen[diff + 60]);
            prev += diff;
        }
    }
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
            if (sec.cb == 0) continue;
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
