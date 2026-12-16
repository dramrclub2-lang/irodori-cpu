#include "audio/aac-quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace irodori::audio::aac {

namespace {

constexpr float kQuantOffset = 0.4054f;
constexpr float kPcmScale = 32768.0f;

float quant_mult(int sf) {
    static const auto tbl = [] {
        struct T { float v[256]; };
        T t{};
        for (int i = 0; i < 256; i++) t.v[i] = std::pow(2.0f, -0.1875f * static_cast<float>(i - 100));
        return t;
    }();
    return tbl.v[std::clamp(sf, 0, 255)];
}

float dequant_mult(int sf) {
    static const auto tbl = [] {
        struct T { float v[256]; };
        T t{};
        for (int i = 0; i < 256; i++) t.v[i] = std::pow(2.0f, 0.25f * static_cast<float>(i - 100));
        return t;
    }();
    return tbl.v[std::clamp(sf, 0, 255)];
}

int cutoff_sfb_for_bitrate(const RateConfig & cfg, bool is_short, int bitrate_kbps) {
    float cutoff_hz = 24000.0f;
    if (bitrate_kbps <= 32) cutoff_hz = 10500.0f;
    else if (bitrate_kbps <= 48) cutoff_hz = 13500.0f;
    else if (bitrate_kbps <= 64) cutoff_hz = 16500.0f;
    else if (bitrate_kbps <= 80) cutoff_hz = 18500.0f;
    else if (bitrate_kbps <= 96) cutoff_hz = 20000.0f;
    else if (bitrate_kbps <= 128) cutoff_hz = 21500.0f;

    const int num_swb = is_short ? cfg.num_swb_short : cfg.num_swb_long;
    const int * swb = is_short ? cfg.swb_short : cfg.swb_long;
    const int total_lines = is_short ? kShortSamples : kFrameSamples;
    const float nyquist = 0.5f * static_cast<float>(cfg.sample_rate);
    const int cut_line = static_cast<int>(std::ceil(cutoff_hz / nyquist * static_cast<float>(total_lines)));

    int sfb = 0;
    while (sfb < num_swb && swb[sfb] < cut_line) sfb++;
    return std::clamp(sfb, 4, num_swb);
}

void compute_mdct(const float * pcm_2048,
                  int window_sequence,
                  int prev_shape,
                  int cur_shape,
                  const Mdct & mdct_long,
                  const Mdct & mdct_short,
                  float * spec) {
    const float * wl_prev = long_window(prev_shape);
    const float * wl_cur = long_window(cur_shape);
    const float * ws_prev = short_window(prev_shape);
    const float * ws_cur = short_window(cur_shape);

    if (window_sequence == kEightShort) {
        for (int w = 0; w < kNumShortWindows; w++) {
            const float * left = (w == 0) ? ws_prev : ws_cur;
            const float * src = pcm_2048 + 448 + 128 * w;
            float z[256];
            for (int i = 0; i < 128; i++) z[i] = src[i] * kPcmScale * left[i];
            for (int i = 128; i < 256; i++) z[i] = src[i] * kPcmScale * ws_cur[i];
            mdct_short.forward(z, spec + w * kShortSamples);
        }
        return;
    }

    float z[2048];
    if (window_sequence == kOnlyLong) {
        for (int i = 0; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale * wl_prev[i];
        for (int i = 1024; i < 2048; i++) z[i] = pcm_2048[i] * kPcmScale * wl_cur[i];
    } else if (window_sequence == kLongStart) {
        for (int i = 0; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale * wl_prev[i];
        for (int i = 1024; i < 1472; i++) z[i] = pcm_2048[i] * kPcmScale;
        for (int i = 1472; i < 1600; i++) z[i] = pcm_2048[i] * kPcmScale * ws_cur[i - 1344];
        for (int i = 1600; i < 2048; i++) z[i] = 0.0f;
    } else {
        // kLongStop
        for (int i = 0; i < 448; i++) z[i] = 0.0f;
        for (int i = 448; i < 576; i++) z[i] = pcm_2048[i] * kPcmScale * ws_prev[i - 448];
        for (int i = 576; i < 1024; i++) z[i] = pcm_2048[i] * kPcmScale;
        for (int i = 1024; i < 2048; i++) z[i] = pcm_2048[i] * kPcmScale * wl_cur[i];
    }
    mdct_long.forward(z, spec);
}

// Enforce |sf[i] - sf[i-1]| <= 60 across active bands by only raising sf (never violating min_sf).
void enforce_dpcm_limit(int num_groups, int max_sfb, int sf[kNumShortWindows][kMaxSfbLong]) {
    const int total = num_groups * max_sfb;
    if (total <= 1) return;
    int flat[kNumShortWindows * kMaxSfbLong];
    for (int g = 0; g < num_groups; g++) {
        for (int s = 0; s < max_sfb; s++) flat[g * max_sfb + s] = sf[g][s];
    }
    for (int i = 1; i < total; i++) {
        if (flat[i] < flat[i - 1] - 60) flat[i] = flat[i - 1] - 60;
    }
    for (int i = total - 2; i >= 0; i--) {
        if (flat[i] < flat[i + 1] - 60) flat[i] = flat[i + 1] - 60;
    }
    for (int g = 0; g < num_groups; g++) {
        for (int s = 0; s < max_sfb; s++) sf[g][s] = std::min(255, flat[g * max_sfb + s]);
    }
}

struct EvalResult {
    int max_sfb = 0;
    int global_gain = 0;
    int sf[kNumShortWindows][kMaxSfbLong]{};
    int q_grouped[kFrameSamples]{};
    SectionPlan sections;
    int total_bits = 0;
};

EvalResult evaluate_gain(const float * xr_abs,
                         const float * xr34,
                         const int * xr_sign,
                         bool is_short,
                         int num_groups,
                         const int * group_len,
                         int cutoff_sfb,
                         const int * swb_offset,
                         const int min_sf[kNumShortWindows][kMaxSfbLong],
                         const int delta_sf[kNumShortWindows][kMaxSfbLong],
                         int base_gain,
                         int fixed_overhead_bits) {
    EvalResult res;
    for (int g = 0; g < num_groups; g++) {
        for (int s = 0; s < cutoff_sfb; s++) {
            res.sf[g][s] = std::clamp(base_gain + delta_sf[g][s], min_sf[g][s], 255);
        }
    }
    enforce_dpcm_limit(num_groups, cutoff_sfb, res.sf);

    int active_max_sfb = 0;
    int off = 0;
    for (int g = 0; g < num_groups; g++) {
        const int gl = group_len[g];
        for (int s = 0; s < cutoff_sfb; s++) {
            const int width = (swb_offset[s + 1] - swb_offset[s]) * gl;
            const float mult = quant_mult(res.sf[g][s]);
            bool any = false;
            for (int i = 0; i < width; i++) {
                const int idx = off + i;
                if (xr_abs[idx] == 0.0f) {
                    res.q_grouped[idx] = 0;
                    continue;
                }
                const int q = std::min(kMaxQuant, static_cast<int>(xr34[idx] * mult + kQuantOffset));
                res.q_grouped[idx] = xr_sign[idx] ? -q : q;
                if (q != 0) any = true;
            }
            if (any && s + 1 > active_max_sfb) active_max_sfb = s + 1;
            off += width;
        }
    }

    // Compact q_grouped when active_max_sfb < cutoff_sfb so bitstream layout matches max_sfb.
    res.max_sfb = active_max_sfb;
    if (active_max_sfb == 0) {
        res.global_gain = 0;
        res.sections = SectionPlan{};
        res.sections.num_groups = num_groups;
        res.total_bits = fixed_overhead_bits;
        return res;
    }

    if (active_max_sfb < cutoff_sfb && num_groups > 1) {
        int dst = 0, src = 0;
        for (int g = 0; g < num_groups; g++) {
            const int gl = group_len[g];
            const int keep = swb_offset[active_max_sfb] * gl;
            const int full = swb_offset[cutoff_sfb] * gl;
            if (dst != src) std::memmove(res.q_grouped + dst, res.q_grouped + src, static_cast<size_t>(keep) * sizeof(int));
            dst += keep;
            src += full;
        }
    }

    res.sections = plan_sections(res.q_grouped, is_short, num_groups, group_len, active_max_sfb, swb_offset);

    // Smooth scalefactors of any all-zero bands that DP merged into a non-zero section, and find global_gain.
    int first_sf = -1;
    int prev_sf = 100;
    int q_off = 0;
    for (int g = 0; g < num_groups; g++) {
        const int gl = group_len[g];
        for (int s = 0; s < active_max_sfb; s++) {
            const int width = (swb_offset[s + 1] - swb_offset[s]) * gl;
            bool all_zero = true;
            for (int i = 0; i < width; i++) {
                if (res.q_grouped[q_off + i] != 0) {
                    all_zero = false;
                    break;
                }
            }
            q_off += width;
            if (res.sections.sfb_cb[g][s] == 0) continue;
            if (all_zero && first_sf >= 0) {
                res.sf[g][s] = prev_sf;
            } else {
                if (first_sf < 0) first_sf = res.sf[g][s];
                prev_sf = res.sf[g][s];
            }
        }
    }
    res.global_gain = (first_sf >= 0) ? first_sf : 0;

    // Re-check dpcm limit across active bands only (sparse zero bands could widen a gap > 60).
    int prev_active = res.global_gain;
    for (int g = 0; g < num_groups; g++) {
        for (int s = 0; s < active_max_sfb; s++) {
            if (res.sections.sfb_cb[g][s] == 0) continue;
            const int diff = res.sf[g][s] - prev_active;
            if (diff < -60) res.sf[g][s] = prev_active - 60;
            else if (diff > 60) res.sf[g][s] = prev_active + 60;
            prev_active = res.sf[g][s];
        }
    }

    const int sf_bits = count_scalefactor_bits(res.sections, res.global_gain, res.sf);
    res.total_bits = fixed_overhead_bits + res.sections.section_bits + sf_bits + res.sections.spectral_bits;
    return res;
}

}  // namespace

void encode_aac_frame(const float * pcm_2048,
                      const PsychoResult & psy,
                      int window_sequence,
                      int prev_shape,
                      int cur_shape,
                      const RateConfig & cfg,
                      int bitrate_kbps,
                      int target_bits,
                      int max_bits,
                      const Mdct & mdct_long,
                      const Mdct & mdct_short,
                      FrameData & frame) {
    frame = FrameData{};
    frame.window_sequence = window_sequence;
    frame.window_shape = cur_shape;

    const bool is_short = (window_sequence == kEightShort);
    const int * swb = is_short ? cfg.swb_short : cfg.swb_long;
    const int cutoff_sfb = cutoff_sfb_for_bitrate(cfg, is_short, bitrate_kbps);

    if (is_short) {
        frame.num_groups = psy.num_groups;
        frame.scale_factor_grouping = psy.scale_factor_grouping;
        for (int g = 0; g < psy.num_groups; g++) frame.group_len[g] = psy.group_len[g];
    } else {
        frame.num_groups = 1;
        frame.group_len[0] = 1;
        frame.scale_factor_grouping = 0;
    }

    // 1. Windowed MDCT -> per-window spectrum spec[1024].
    float spec[kFrameSamples];
    compute_mdct(pcm_2048, window_sequence, prev_shape, cur_shape, mdct_long, mdct_short, spec);

    // 2. Apply Temporal Noise Shaping (TNS) on per-window spectra before grouping/interleaving.
    frame.tns = apply_tns(spec, is_short, cutoff_sfb, cfg);

    // 3. Interleave spectrum into bitstream order (group -> sfb -> win -> bin) up to cutoff_sfb.
    float xr_abs[kFrameSamples]{};
    float xr34[kFrameSamples]{};
    int xr_sign[kFrameSamples]{};
    float max_xr = 0.0f;

    int win_base = 0;
    int dst = 0;
    for (int g = 0; g < frame.num_groups; g++) {
        const int gl = frame.group_len[g];
        for (int s = 0; s < cutoff_sfb; s++) {
            for (int w = 0; w < gl; w++) {
                const float * wspec = spec + (win_base + w) * (is_short ? kShortSamples : kFrameSamples);
                for (int k = swb[s]; k < swb[s + 1]; k++) {
                    const float v = wspec[k];
                    xr_sign[dst] = v < 0.0f ? 1 : 0;
                    xr_abs[dst] = std::fabs(v);
                    max_xr = std::max(max_xr, xr_abs[dst]);
                    xr34[dst] = xr_abs[dst] > 0.0f ? std::pow(xr_abs[dst], 0.75f) : 0.0f;
                    dst++;
                }
            }
        }
        win_base += gl;
    }

    // Fixed payload overhead (bits): ID_SCE(3) + tag(4) + global_gain(8) + ics_info(15 short / 11 long)
    // + pulse(1) + tns_flag(1) + tns_data + gain_ctrl(1) + ID_END(3) + byte-align(<=7).
    const int ics_info_bits = is_short ? 15 : 11;
    const int fixed_no_tns = 3 + 4 + 8 + ics_info_bits + 1 + 1 + 1 + 3 + 7;

    if (max_xr < 1e-4f) {
        frame.tns = TnsInfo{};
        frame.max_sfb = 0;
        frame.global_gain = 0;
        frame.sections.num_groups = frame.num_groups;
        frame.payload_bits = fixed_no_tns;
        return;
    }

    const int fixed_bits = fixed_no_tns + tns_bits(frame.tns, is_short);
    const int budget = std::clamp(target_bits, fixed_bits + 16, max_bits);

    // 4. Compute per-band min_sf (so |q| <= 8191), band energy, and masking thresholds xmin[g][sfb].
    int min_sf[kNumShortWindows][kMaxSfbLong]{};
    float band_energy[kNumShortWindows][kMaxSfbLong]{};
    float xmin[kNumShortWindows][kMaxSfbLong]{};
    const float limit = static_cast<float>(kMaxQuant) + 0.5f - kQuantOffset;

    win_base = 0;
    int off = 0;
    int global_min_sf = 0;
    for (int g = 0; g < frame.num_groups; g++) {
        const int gl = frame.group_len[g];
        for (int s = 0; s < cutoff_sfb; s++) {
            const int width = (swb[s + 1] - swb[s]) * gl;
            float max34 = 0.0f;
            double e = 0.0;
            for (int i = 0; i < width; i++) {
                max34 = std::max(max34, xr34[off + i]);
                e += static_cast<double>(xr_abs[off + i]) * xr_abs[off + i];
            }
            off += width;
            band_energy[g][s] = static_cast<float>(e);

            if (max34 > 0.0f) {
                const int need = static_cast<int>(std::ceil(std::log2(max34 / limit) / 0.1875f)) + 100;
                min_sf[g][s] = std::clamp(need, 0, 255);
            } else {
                min_sf[g][s] = 0;
            }
            global_min_sf = std::max(global_min_sf, min_sf[g][s]);

            if (is_short) {
                float max_smr = 1e-4f;
                for (int w = 0; w < gl; w++) max_smr = std::max(max_smr, psy.smr_short[win_base + w][s]);
                const float ath = psy.ath_short[s] * static_cast<float>(gl);
                xmin[g][s] = std::max(ath, band_energy[g][s] / max_smr);
            } else {
                xmin[g][s] = std::max(psy.ath_long[s], band_energy[g][s] / psy.smr_long[s]);
            }
        }
        win_base += gl;
    }

    // 5. Outer noise-shaping loop + inner rate-control binary search.
    int delta_sf[kNumShortWindows][kMaxSfbLong]{};
    EvalResult best;
    bool has_best = false;
    int best_over = 10000;
    double best_log_nmr = 1e30;
    double best_dist = 1e30;

    int prev_base = std::clamp(global_min_sf + 20, 0, 255);

    for (int iter = 0; iter < 24; iter++) {
        // Find smallest base_gain in [0, 255] fitting budget via binary search.
        int lo = 0;
        int hi = 255;
        int best_g = -1;
        EvalResult cur;

        // First probe around prev_base to narrow bracket quickly.
        {
            EvalResult probe = evaluate_gain(xr_abs, xr34, xr_sign, is_short, frame.num_groups, frame.group_len,
                                             cutoff_sfb, swb, min_sf, delta_sf, prev_base, fixed_bits);
            if (probe.total_bits <= budget) {
                best_g = prev_base;
                cur = probe;
                hi = prev_base - 1;
            } else {
                lo = prev_base + 1;
            }
        }
        while (lo <= hi) {
            const int mid = (lo + hi) / 2;
            EvalResult cand = evaluate_gain(xr_abs, xr34, xr_sign, is_short, frame.num_groups, frame.group_len,
                                            cutoff_sfb, swb, min_sf, delta_sf, mid, fixed_bits);
            if (cand.total_bits <= budget) {
                best_g = mid;
                cur = cand;
                hi = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        if (best_g < 0) break;
        prev_base = best_g;

        // Measure per-band quantization distortion vs xmin.
        int over = 0;
        double sum_log_nmr = 0.0;
        double total_dist = 0.0;
        float nmr[kNumShortWindows][kMaxSfbLong]{};

        int q_off = 0;
        int x_off = 0;
        for (int g = 0; g < frame.num_groups; g++) {
            const int gl = frame.group_len[g];
            for (int s = 0; s < cutoff_sfb; s++) {
                const int width = (swb[s + 1] - swb[s]) * gl;
                if (band_energy[g][s] == 0.0f) {
                    x_off += width;
                    if (s < cur.max_sfb) q_off += width;
                    continue;
                }
                double d = 0.0;
                if (s < cur.max_sfb) {
                    const double scale = dequant_mult(cur.sf[g][s]);
                    for (int i = 0; i < width; i++) {
                        const double recon = static_cast<double>(pow43(std::abs(cur.q_grouped[q_off + i]))) * scale;
                        const double err = static_cast<double>(xr_abs[x_off + i]) - recon;
                        d += err * err;
                    }
                    q_off += width;
                } else {
                    d = band_energy[g][s];
                }
                x_off += width;
                total_dist += d;
                nmr[g][s] = static_cast<float>(d / static_cast<double>(xmin[g][s]));
                if (nmr[g][s] > 1.0f) {
                    over++;
                    sum_log_nmr += std::log(static_cast<double>(nmr[g][s]));
                }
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

        // Sharpen bands with distortion above masking threshold by decrementing delta_sf, capped to [-50, 0].
        int min_d = 0;
        bool changed = false;
        for (int g = 0; g < frame.num_groups; g++) {
            for (int s = 0; s < cutoff_sfb; s++) {
                if (nmr[g][s] > 1.0f && delta_sf[g][s] > -50) {
                    delta_sf[g][s]--;
                    changed = true;
                }
                min_d = std::min(min_d, delta_sf[g][s]);
            }
        }
        if (!changed || min_d <= -50) break;
    }

    if (!has_best) {
        int zero_delta[kNumShortWindows][kMaxSfbLong]{};
        best = evaluate_gain(xr_abs, xr34, xr_sign, is_short, frame.num_groups, frame.group_len,
                             cutoff_sfb, swb, min_sf, zero_delta, 255, fixed_bits);
    }

    // Drop TNS if quantization zeroed out all bands at and above TNS start_band.
    if (frame.tns.present) {
        const int num_swb = is_short ? cfg.num_swb_short : cfg.num_swb_long;
        bool any_active = false;
        for (int w = 0; w < frame.tns.num_windows; w++) {
            if (frame.tns.win[w].n_filt > 0) {
                const int start_band = num_swb - frame.tns.win[w].length;
                if (best.max_sfb > start_band) any_active = true;
            }
        }
        if (!any_active) frame.tns.present = false;
    }

    frame.max_sfb = best.max_sfb;
    frame.global_gain = best.global_gain;
    std::memcpy(frame.sf, best.sf, sizeof(frame.sf));
    std::memcpy(frame.q_grouped, best.q_grouped, sizeof(frame.q_grouped));
    frame.sections = best.sections;
    frame.payload_bits = best.total_bits;
}

}  // namespace irodori::audio::aac
