#include "audio/aac-psycho.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::aac {

namespace {

constexpr double kPi = 3.14159265358979323846;

float hz_to_bark(float f) {
    return 13.0f * std::atan(0.00076f * f) + 3.5f * std::atan((f / 7500.0f) * (f / 7500.0f));
}

float ath_db(float f) {
    const float fk = std::max(f, 20.0f) * 0.001f;
    const float a = 3.64f * std::pow(fk, -0.8f);
    const float b = -6.5f * std::exp(-0.6f * (fk - 3.3f) * (fk - 3.3f));
    const float c = 1e-3f * fk * fk * fk * fk;
    return std::min(a + b + c, 100.0f);
}

float spreading_fn(float dz) {
    const float tmpx = (dz >= 0.0f) ? 1.5f * dz : 3.0f * dz;
    const float x = 8.0f * std::min((tmpx - 0.5f) * (tmpx - 0.5f) - 2.0f * (tmpx - 0.5f), 0.0f);
    const float u = tmpx + 0.474f;
    const float tmp = 15.811389f + 7.5f * u - 17.5f * std::sqrt(1.0f + u * u);
    const float db = x + tmp;
    if (db < -100.0f) return 0.0f;
    return std::pow(10.0f, db * 0.1f);
}

}  // namespace

PsychoModel::PsychoModel(const RateConfig & cfg)
    : cfg_(cfg),
      sample_rate_(static_cast<float>(cfg.sample_rate)),
      fft_long_(kLongFft),
      fft_short_(kShortFft) {
    for (int i = 0; i < kLongFft; i++) {
        hann_long_[i] = 0.5f * (1.0f - static_cast<float>(std::cos(2.0 * kPi * i / kLongFft)));
    }
    for (int i = 0; i < kShortFft; i++) {
        hann_short_[i] = 0.5f * (1.0f - static_cast<float>(std::cos(2.0 * kPi * i / kShortFft)));
    }

    const int n_bins = kLongFft / 2 + 1;
    const float bin_hz = sample_rate_ / static_cast<float>(kLongFft);
    int b = 0;
    while (b < n_bins && static_cast<int>(parts_.size()) < kMaxPartitions) {
        const float b0 = hz_to_bark(b * bin_hz);
        int b_end = b + 1;
        while (b_end < n_bins) {
            if (hz_to_bark(b_end * bin_hz) - b0 >= 0.38f) break;
            b_end++;
        }
        if (static_cast<int>(parts_.size()) + 1 == kMaxPartitions) b_end = n_bins;
        float min_ath = 120.0f;
        for (int k = b; k < b_end; k++) min_ath = std::min(min_ath, ath_db(k * bin_hz));
        const float mid_f = 0.5f * (b + b_end - 1) * bin_hz;
        // Full-scale sine in 2048-pt Hann FFT has mag ~512 -> power ~262144 (~100 dB SPL).
        const float ath_fft = 262144.0f * std::pow(10.0f, (min_ath - 100.0f) * 0.1f);
        parts_.push_back({b, b_end, hz_to_bark(mid_f), ath_fft, 1.0f});
        b = b_end;
    }

    const int np = static_cast<int>(parts_.size());
    spread_.assign(static_cast<size_t>(np * np), 0.0f);
    for (int j = 0; j < np; j++) {
        float row_sum = 0.0f;
        for (int i = 0; i < np; i++) {
            const float s = spreading_fn(parts_[j].bark - parts_[i].bark);
            spread_[static_cast<size_t>(j * np + i)] = s;
            row_sum += s;
        }
        parts_[j].norm = row_sum > 0.0f ? (1.0f / row_sum) : 1.0f;
    }

    // Full-scale sine (amp 32768) MDCT energy is (N/2)^2 * 32768^2.
    const double full_long = 1024.0 * 1024.0 * 32768.0 * 32768.0;
    const double full_short = 128.0 * 128.0 * 32768.0 * 32768.0;

    for (int s = 0; s < cfg_.num_swb_long; s++) {
        const int k_lo = cfg_.swb_long[s];
        const int k_hi = cfg_.swb_long[s + 1];
        int p_lo = np - 1, p_hi = 0;
        for (int p = 0; p < np; p++) {
            if (parts_[p].bin_end > k_lo && parts_[p].bin_start < k_hi) {
                p_lo = std::min(p_lo, p);
                p_hi = std::max(p_hi, p + 1);
            }
        }
        if (p_hi <= p_lo) {
            p_lo = std::min(p_lo, np - 1);
            p_hi = p_lo + 1;
        }
        sfb_part_lo_[s] = p_lo;
        sfb_part_hi_[s] = p_hi;

        float min_ath = 120.0f;
        for (int line = k_lo; line < k_hi; line++) {
            min_ath = std::min(min_ath, ath_db((line + 0.5f) * bin_hz));
        }
        ath_long_mdct_[s] = static_cast<float>(full_long * std::pow(10.0, (min_ath - 100.0) * 0.1));
    }

    const float short_bin_hz = sample_rate_ / static_cast<float>(kShortFft);
    for (int s = 0; s < cfg_.num_swb_short; s++) {
        float min_ath = 120.0f;
        for (int line = cfg_.swb_short[s]; line < cfg_.swb_short[s + 1]; line++) {
            min_ath = std::min(min_ath, ath_db((line + 0.5f) * short_bin_hz));
        }
        ath_short_mdct_[s] = static_cast<float>(full_short * std::pow(10.0, (min_ath - 100.0) * 0.1));
    }
}

PsychoResult PsychoModel::analyze(const float * pcm_2048) {
    PsychoResult res;
    for (int s = 0; s < cfg_.num_swb_long; s++) res.ath_long[s] = ath_long_mdct_[s];
    for (int s = 0; s < cfg_.num_swb_short; s++) res.ath_short[s] = ath_short_mdct_[s];

    // 1. Long 2048-point Hann FFT.
    float windowed[kLongFft];
    for (int i = 0; i < kLongFft; i++) windowed[i] = pcm_2048[i] * hann_long_[i];

    constexpr int kBins = kLongFft / 2 + 1;
    float mag[kBins];
    float phase[kBins];
    fft_long_.real_spectrum(windowed, mag, phase);

    const int prev1 = hist_slot_;
    const int prev2 = 1 - hist_slot_;

    float unpred[kBins];
    for (int k = 0; k < kBins; k++) {
        if (!has_prev_) {
            unpred[k] = 0.5f;
        } else {
            const float r_pred = 2.0f * prev_mag_[prev1][k] - prev_mag_[prev2][k];
            const float p_pred = 2.0f * prev_phase_[prev1][k] - prev_phase_[prev2][k];
            const float dr = mag[k] * std::cos(phase[k]) - r_pred * std::cos(p_pred);
            const float di = mag[k] * std::sin(phase[k]) - r_pred * std::sin(p_pred);
            const float denom = mag[k] + std::fabs(r_pred);
            unpred[k] = denom > 1e-12f ? std::min(1.0f, std::hypot(dr, di) / denom) : 0.0f;
        }
    }
    const int next_slot = prev2;
    std::copy(mag, mag + kBins, prev_mag_[next_slot]);
    std::copy(phase, phase + kBins, prev_phase_[next_slot]);
    hist_slot_ = next_slot;

    // 2. Partition energy, spreading, tonality, and long SMR.
    const int np = static_cast<int>(parts_.size());
    float part_e[kMaxPartitions];
    float part_c[kMaxPartitions];
    for (int p = 0; p < np; p++) {
        float e = 0.0f, c = 0.0f;
        for (int k = parts_[p].bin_start; k < parts_[p].bin_end; k++) {
            const float ek = mag[k] * mag[k];
            e += ek;
            c += ek * unpred[k];
        }
        part_e[p] = e;
        part_c[p] = c;
    }

    float nb[kMaxPartitions];
    float pe = 0.0f;
    for (int j = 0; j < np; j++) {
        float eb = 0.0f, cb = 0.0f;
        const float * srow = spread_.data() + static_cast<size_t>(j * np);
        for (int i = 0; i < np; i++) {
            eb += part_e[i] * srow[i];
            cb += part_c[i] * srow[i];
        }
        const float cw = eb > 1e-18f ? std::clamp(cb / eb, 1e-6f, 1.0f) : 1.0f;
        const float tb = std::clamp(-0.299f - 0.43f * std::log(cw), 0.0f, 1.0f);
        const float snr_db = tb * 24.0f + (1.0f - tb) * 6.0f;
        float thr = eb * parts_[j].norm * std::pow(10.0f, -snr_db * 0.1f);
        if (has_prev_) thr = std::min(thr, 2.0f * prev_nb_[j]);
        thr = std::max(thr, parts_[j].ath_lin);
        nb[j] = thr;
        prev_nb_[j] = thr;

        if (part_e[j] > thr) {
            const int width = parts_[j].bin_end - parts_[j].bin_start;
            pe += static_cast<float>(width) * std::log2(part_e[j] / thr);
        }
    }
    res.pe = pe;

    for (int s = 0; s < cfg_.num_swb_long; s++) {
        float e_sum = 0.0f;
        float min_thr_per_bin = 1e30f;
        int total_bins = 0;
        for (int p = sfb_part_lo_[s]; p < sfb_part_hi_[s]; p++) {
            const int w = parts_[p].bin_end - parts_[p].bin_start;
            e_sum += part_e[p];
            min_thr_per_bin = std::min(min_thr_per_bin, nb[p] / static_cast<float>(w));
            total_bins += w;
        }
        const float band_thr = std::max(min_thr_per_bin * static_cast<float>(total_bins), 1e-18f);
        res.smr_long[s] = std::clamp(e_sum / band_thr, 1e-4f, 1e6f);
    }

    // 3. Eight 256-point short FFTs aligned directly with the 8 short MDCT windows at offsets 448 + 128*w.
    constexpr int kShortBins = kShortFft / 2 + 1;
    const float short_bin_hz = sample_rate_ / static_cast<float>(kShortFft);
    const int hf_start_bin = std::max(1, static_cast<int>(std::ceil(1500.0f / short_bin_hz)));

    float prev_hf = has_prev_ ? prev_short_hf_ : 0.0f;
    float win_total_e[kNumShortWindows];
    float win_hf_e[kNumShortWindows];
    bool attack = false;

    for (int w = 0; w < kNumShortWindows; w++) {
        const int start = 448 + 128 * w;
        float swin[kShortFft];
        for (int i = 0; i < kShortFft; i++) swin[i] = pcm_2048[start + i] * hann_short_[i];

        float smag[kShortBins];
        fft_short_.real_spectrum(swin, smag, nullptr);

        float tot_e = 0.0f, hf_e = 0.0f;
        for (int k = 0; k < kShortBins; k++) {
            const float ek = smag[k] * smag[k];
            tot_e += ek;
            if (k >= hf_start_bin) hf_e += ek;
        }
        win_total_e[w] = tot_e;
        win_hf_e[w] = hf_e;

        if (has_prev_ && hf_e > 1.0f && hf_e > 16.0f * prev_hf && hf_e > 8.0f * avg_short_hf_) {
            attack = true;
        }
        prev_hf = hf_e;
        avg_short_hf_ = has_prev_ ? (0.88f * avg_short_hf_ + 0.12f * hf_e) : hf_e;

        float sfb_e[kMaxSfbShort];
        for (int s = 0; s < cfg_.num_swb_short; s++) {
            float e = 0.0f;
            for (int k = cfg_.swb_short[s]; k < cfg_.swb_short[s + 1]; k++) e += smag[k] * smag[k];
            sfb_e[s] = e;
        }
        for (int s = 0; s < cfg_.num_swb_short; s++) {
            float masked = sfb_e[s];
            if (s > 0) masked += 0.25f * sfb_e[s - 1];
            if (s + 1 < cfg_.num_swb_short) masked += 0.05f * sfb_e[s + 1];
            const float thr = std::max(masked * 0.03f, 1e-12f);
            res.smr_short[w][s] = std::clamp(sfb_e[s] / thr, 1e-4f, 1e5f);
        }
    }

    // Group adjacent short windows with similar energy profiles to cut scalefactor and section overhead.
    res.num_groups = 1;
    res.group_len[0] = 1;
    res.scale_factor_grouping = 0;
    for (int w = 0; w < kNumShortWindows - 1; w++) {
        const float e0 = std::max(win_total_e[w], 1e-4f);
        const float e1 = std::max(win_total_e[w + 1], 1e-4f);
        const float hf0 = std::max(win_hf_e[w], 1e-4f);
        const float hf1 = std::max(win_hf_e[w + 1], 1e-4f);
        const bool similar = (e1 < 3.5f * e0 && e0 < 3.5f * e1 && hf1 < 4.0f * hf0 && hf0 < 4.0f * hf1);
        if (similar) {
            res.scale_factor_grouping |= (1 << (6 - w));
            res.group_len[res.num_groups - 1]++;
        } else {
            res.group_len[res.num_groups++] = 1;
        }
    }

    prev_short_hf_ = prev_hf;
    has_prev_ = true;
    res.attack = attack;
    return res;
}

}  // namespace irodori::audio::aac
