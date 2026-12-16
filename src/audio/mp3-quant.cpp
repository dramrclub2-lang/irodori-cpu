#include "audio/mp3-quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "audio/bitwriter.h"

namespace irodori::audio::mp3 {

namespace {

constexpr int kMaxQuant = 8191;
constexpr int kMaxPart23Bits = 4095;  // 12-bit part2_3_length field limit
constexpr float kQuantOffset = 0.4054f;

// 2^(step * -3/16) for step in [-256..+255], and 2^(step * 1/4) for dequantization.
float quant_mult(int step_q) {
    static const auto tbl = [] {
        struct T { float v[512]; };
        T t{};
        for (int i = 0; i < 512; i++) t.v[i] = std::pow(2.0f, -0.1875f * static_cast<float>(i - 256));
        return t;
    }();
    if (step_q >= -256 && step_q < 256) return tbl.v[step_q + 256];
    return std::pow(2.0f, -0.1875f * static_cast<float>(step_q));
}

float dequant_mult(int step_q) {
    static const auto tbl = [] {
        struct T { float v[512]; };
        T t{};
        for (int i = 0; i < 512; i++) t.v[i] = std::pow(2.0f, 0.25f * static_cast<float>(i - 256));
        return t;
    }();
    if (step_q >= -256 && step_q < 256) return tbl.v[step_q + 256];
    return std::pow(2.0f, 0.25f * static_cast<float>(step_q));
}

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

int compute_part2(GranuleData & gr) {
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

int lowpass_line(int sample_rate, int bitrate_kbps, int total_lines) {
    float cutoff_hz = 20500.0f;
    if (bitrate_kbps <= 32) cutoff_hz = 9500.0f;
    else if (bitrate_kbps <= 40) cutoff_hz = 11000.0f;
    else if (bitrate_kbps <= 48) cutoff_hz = 12500.0f;
    else if (bitrate_kbps <= 56) cutoff_hz = 14000.0f;
    else if (bitrate_kbps <= 64) cutoff_hz = 15500.0f;
    else if (bitrate_kbps <= 80) cutoff_hz = 17000.0f;
    else if (bitrate_kbps <= 96) cutoff_hz = 18500.0f;
    else if (bitrate_kbps <= 112) cutoff_hz = 19500.0f;
    else if (bitrate_kbps <= 160) cutoff_hz = 20500.0f;
    else if (bitrate_kbps <= 192) cutoff_hz = 21500.0f;
    else cutoff_hz = 24000.0f;
    const float nyquist = 0.5f * static_cast<float>(sample_rate);
    const int line = static_cast<int>(std::floor(cutoff_hz / nyquist * static_cast<float>(total_lines)));
    return std::clamp(line, 16, total_lines);
}

// Compute per-line shift_q (amount subtracted from global_gain - 210) for current scalefactors.
void build_line_shifts(const GranuleData & gr, int sr_index, int shift_q[kSamplesPerGranule]) {
    const int sf_step = 2 * (1 + gr.scalefac_scale);
    if (gr.block_type == kBlockShort) {
        const int * sfb = kSfbShort[sr_index];
        int idx = 0;
        for (int s = 0; s < kSfbShortMax; s++) {
            const int w_len = sfb[s + 1] - sfb[s];
            for (int w = 0; w < 3; w++) {
                const int sf = (s < 12) ? gr.scalefac_s[s][w] : 0;
                const int sh = 8 * gr.subblock_gain[w] + sf_step * sf;
                for (int j = 0; j < w_len; j++) shift_q[idx++] = sh;
            }
        }
    } else {
        const int * sfb = kSfbLong[sr_index];
        for (int s = 0; s < kSfbLongMax; s++) {
            const int sf = (s < 21) ? (gr.scalefac_l[s] + (gr.preflag ? kPretab[s] : 0)) : 0;
            const int sh = sf_step * sf;
            for (int i = sfb[s]; i < sfb[s + 1]; i++) shift_q[i] = sh;
        }
    }
}

void quantize_lines(const float * xr_abs,
                    const float * xr34,
                    const int * xr_sign,
                    const int * shift_q,
                    int global_gain,
                    int * ix) {
    const int base = global_gain - 210;
    for (int i = 0; i < kSamplesPerGranule; i++) {
        if (xr_abs[i] == 0.0f) {
            ix[i] = 0;
            continue;
        }
        const int q = static_cast<int>(xr34[i] * quant_mult(base - shift_q[i]) + kQuantOffset);
        ix[i] = xr_sign[i] ? -q : q;
    }
}

int min_valid_global_gain(const float * xr34, const int * shift_q) {
    // Require xr34[i] * 2^(-3/16 * (g - 210 - shift_q[i])) + 0.4054 < kMaxQuant + 1.
    const float limit = static_cast<float>(kMaxQuant) + 0.5f - kQuantOffset;
    int min_g = 0;
    for (int i = 0; i < kSamplesPerGranule; i++) {
        if (xr34[i] <= 0.0f) continue;
        const float ratio = xr34[i] / limit;
        if (ratio > 0.0f) {
            const int need = static_cast<int>(std::ceil(std::log2(ratio) / 0.1875f)) + 210 + shift_q[i];
            if (need > min_g) min_g = need;
        }
    }
    return std::clamp(min_g, 0, 255);
}

// Find smallest global_gain in [min_g, 255] whose Huffman bits <= bit_limit.
bool inner_loop(const float * xr_abs,
                const float * xr34,
                const int * xr_sign,
                const int * shift_q,
                int block_type,
                int sr_index,
                int bit_limit,
                int & global_gain,
                int * ix,
                HuffChoice & huff) {
    const int min_g = min_valid_global_gain(xr34, shift_q);
    int lo = min_g;
    int hi = 255;

    // Fast path: check if min_g already fits.
    quantize_lines(xr_abs, xr34, xr_sign, shift_q, lo, ix);
    huff = choose_huffman(ix, block_type, sr_index);
    if (huff.bits <= bit_limit) {
        global_gain = lo;
        return true;
    }

    // Binary search for smallest g in [lo + 1, hi] that fits bit_limit.
    int best_g = -1;
    HuffChoice best_huff;
    int best_ix[kSamplesPerGranule];
    lo++;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        quantize_lines(xr_abs, xr34, xr_sign, shift_q, mid, ix);
        const HuffChoice cand = choose_huffman(ix, block_type, sr_index);
        if (cand.bits <= bit_limit) {
            best_g = mid;
            best_huff = cand;
            std::memcpy(best_ix, ix, sizeof(best_ix));
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    if (best_g < 0) return false;
    global_gain = best_g;
    huff = best_huff;
    std::memcpy(ix, best_ix, sizeof(best_ix));
    return true;
}

}  // namespace

void quantize_granule(const float * xr_in,
                      const PsychoResult & psy,
                      int block_type,
                      int sr_index,
                      int bitrate_kbps,
                      int target_bits,
                      int max_bits,
                      GranuleData & gr) {
    gr = GranuleData{};
    gr.block_type = block_type;

    const int sr = kSampleRates[sr_index];
    float xr[kSamplesPerGranule];
    std::memcpy(xr, xr_in, sizeof(xr));

    // Apply gentle lowpass cutoff so low bitrates focus bits on speech bandwidth.
    if (block_type == kBlockShort) {
        const int cut = lowpass_line(sr, bitrate_kbps, 192);
        const int * sfb = kSfbShort[sr_index];
        int idx = 0;
        for (int s = 0; s < kSfbShortMax; s++) {
            for (int w = 0; w < 3; w++) {
                for (int j = sfb[s]; j < sfb[s + 1]; j++) {
                    if (j >= cut) xr[idx] = 0.0f;
                    idx++;
                }
            }
        }
    } else {
        const int cut = lowpass_line(sr, bitrate_kbps, kSamplesPerGranule);
        for (int i = cut; i < kSamplesPerGranule; i++) xr[i] = 0.0f;
    }

    float xr_abs[kSamplesPerGranule];
    float xr34[kSamplesPerGranule];
    int xr_sign[kSamplesPerGranule];
    float max_xr = 0.0f;
    for (int i = 0; i < kSamplesPerGranule; i++) {
        xr_sign[i] = xr[i] < 0.0f ? 1 : 0;
        xr_abs[i] = std::fabs(xr[i]);
        max_xr = std::max(max_xr, xr_abs[i]);
        xr34[i] = xr_abs[i] > 0.0f ? std::pow(xr_abs[i], 0.75f) : 0.0f;
    }

    if (max_xr < 1e-10f) {
        gr.huff = choose_huffman(gr.ix, block_type, sr_index);
        return;
    }

    const int hard_limit = std::min(max_bits, kMaxPart23Bits);
    const int budget = std::clamp(target_bits, 0, hard_limit);

    // Build per-band masking thresholds xmin in MDCT energy units.
    const int n_sfb = (block_type == kBlockShort) ? 36 : 21;  // 12*3 short or 21 long scalefactored bands
    float xmin[36]{};
    float band_energy[36]{};

    if (block_type == kBlockShort) {
        const int * sfb = kSfbShort[sr_index];
        for (int s = 0; s < 12; s++) {
            const int w_len = sfb[s + 1] - sfb[s];
            for (int w = 0; w < 3; w++) {
                const int base = 3 * sfb[s] + w * w_len;
                float e = 0.0f;
                for (int j = 0; j < w_len; j++) e += xr_abs[base + j] * xr_abs[base + j];
                const int b = s * 3 + w;
                band_energy[b] = e;
                xmin[b] = std::max(psy.ath_short[s], e / psy.smr_short[w][s]);
            }
        }
    } else {
        const int * sfb = kSfbLong[sr_index];
        for (int s = 0; s < 21; s++) {
            float e = 0.0f;
            for (int i = sfb[s]; i < sfb[s + 1]; i++) e += xr_abs[i] * xr_abs[i];
            band_energy[s] = e;
            xmin[s] = std::max(psy.ath_long[s], e / psy.smr_long[s]);
        }
    }

    // Outer loop (noise shaping): iteratively boost scalefactors of bands exceeding xmin.
    GranuleData best;
    bool has_best = false;
    int best_over = 1000;
    double best_log_nmr = 1e30;
    double best_dist = 1e30;

    GranuleData cur = gr;
    int shift_q[kSamplesPerGranule];

    for (int iter = 0; iter < 32; iter++) {
        const int part2 = compute_part2(cur);
        const int huff_limit = budget - part2;
        if (huff_limit < 0) break;

        build_line_shifts(cur, sr_index, shift_q);
        if (!inner_loop(xr_abs, xr34, xr_sign, shift_q, block_type, sr_index, huff_limit,
                        cur.global_gain, cur.ix, cur.huff)) {
            break;
        }
        cur.part2_3_length = part2 + cur.huff.bits;

        // Evaluate distortion and noise-to-mask ratio per band.
        int over = 0;
        double sum_log_nmr = 0.0;
        double total_dist = 0.0;
        float nmr[36]{};
        const int base_g = cur.global_gain - 210;

        if (block_type == kBlockShort) {
            const int * sfb = kSfbShort[sr_index];
            for (int s = 0; s < 12; s++) {
                const int w_len = sfb[s + 1] - sfb[s];
                for (int w = 0; w < 3; w++) {
                    const int b = s * 3 + w;
                    if (band_energy[b] == 0.0f) continue;
                    const int base = 3 * sfb[s] + w * w_len;
                    const float scale = dequant_mult(base_g - shift_q[base]);
                    double d = 0.0;
                    for (int j = 0; j < w_len; j++) {
                        const double recon = static_cast<double>(pow43(std::abs(cur.ix[base + j]))) * scale;
                        const double err = static_cast<double>(xr_abs[base + j]) - recon;
                        d += err * err;
                    }
                    total_dist += d;
                    nmr[b] = static_cast<float>(d / static_cast<double>(xmin[b]));
                    if (nmr[b] > 1.0f) {
                        over++;
                        sum_log_nmr += std::log(static_cast<double>(nmr[b]));
                    }
                }
            }
        } else {
            const int * sfb = kSfbLong[sr_index];
            for (int s = 0; s < 21; s++) {
                if (band_energy[s] == 0.0f) continue;
                const float scale = dequant_mult(base_g - shift_q[sfb[s]]);
                double d = 0.0;
                for (int i = sfb[s]; i < sfb[s + 1]; i++) {
                    const double recon = static_cast<double>(pow43(std::abs(cur.ix[i]))) * scale;
                    const double err = static_cast<double>(xr_abs[i]) - recon;
                    d += err * err;
                }
                total_dist += d;
                nmr[s] = static_cast<float>(d / static_cast<double>(xmin[s]));
                if (nmr[s] > 1.0f) {
                    over++;
                    sum_log_nmr += std::log(static_cast<double>(nmr[s]));
                }
            }
            // Include band 21 distortion in tie-breaking total_dist.
            const float scale21 = dequant_mult(base_g);
            for (int i = sfb[21]; i < sfb[22]; i++) {
                const double recon = static_cast<double>(pow43(std::abs(cur.ix[i]))) * scale21;
                const double err = static_cast<double>(xr_abs[i]) - recon;
                total_dist += err * err;
            }
        }

        const bool better = !has_best ||
                            (over < best_over) ||
                            (over == best_over && over == 0 && total_dist < best_dist) ||
                            (over == best_over && over > 0 && sum_log_nmr < best_log_nmr);
        if (better) {
            best = cur;
            has_best = true;
            best_over = over;
            best_log_nmr = sum_log_nmr;
            best_dist = total_dist;
        }

        if (over == 0) break;

        // Long-block pre-emphasis check when upper bands consistently exceed masking threshold.
        if (block_type != kBlockShort && cur.preflag == 0) {
            int high_over = 0;
            for (int s = 11; s < 21; s++) {
                if (nmr[s] > 1.0f) high_over++;
            }
            if (high_over >= 6) {
                cur.preflag = 1;
                continue;
            }
        }

        // Amplify scalefactors on bands with distortion above masking threshold.
        bool hit_limit = false;
        if (block_type == kBlockShort) {
            for (int s = 0; s < 12; s++) {
                const int lim = (s < 6) ? 15 : 7;
                for (int w = 0; w < 3; w++) {
                    if (nmr[s * 3 + w] > 1.0f) {
                        if (cur.scalefac_s[s][w] >= lim) hit_limit = true;
                    }
                }
            }
        } else {
            for (int s = 0; s < 21; s++) {
                const int lim = (s < 11) ? 15 : 7;
                if (nmr[s] > 1.0f && cur.scalefac_l[s] >= lim) hit_limit = true;
            }
        }

        if (hit_limit) {
            if (cur.scalefac_scale == 0) {
                cur.scalefac_scale = 1;
                if (block_type == kBlockShort) {
                    for (int s = 0; s < 12; s++) {
                        for (int w = 0; w < 3; w++) cur.scalefac_s[s][w] = (cur.scalefac_s[s][w] + 1) / 2;
                    }
                } else {
                    for (int s = 0; s < 21; s++) cur.scalefac_l[s] = (cur.scalefac_l[s] + 1) / 2;
                }
                continue;
            }
            break;
        }

        if (block_type == kBlockShort) {
            for (int s = 0; s < 12; s++) {
                for (int w = 0; w < 3; w++) {
                    if (nmr[s * 3 + w] > 1.0f) cur.scalefac_s[s][w]++;
                }
            }
        } else {
            for (int s = 0; s < 21; s++) {
                if (nmr[s] > 1.0f) cur.scalefac_l[s]++;
            }
        }
        (void) n_sfb;
    }

    if (has_best) {
        gr = best;
    } else {
        // Fallback if even zero scalefactors exceeded budget (tiny target_bits): retry against hard_limit.
        cur = GranuleData{};
        cur.block_type = block_type;
        build_line_shifts(cur, sr_index, shift_q);
        inner_loop(xr_abs, xr34, xr_sign, shift_q, block_type, sr_index, hard_limit,
                   cur.global_gain, cur.ix, cur.huff);
        cur.part2_bits = 0;
        cur.part2_3_length = cur.huff.bits;
        gr = cur;
    }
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
