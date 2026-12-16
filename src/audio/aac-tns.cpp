#include "audio/aac-tns.h"

#include <algorithm>
#include <cmath>
#include <vector>

#include "audio/bitwriter.h"

namespace irodori::audio::aac {

namespace {

constexpr double kPi = 3.14159265358979323846;

// ISO/IEC 13818-7 Clause 14.3 exact TNS coefficient decoding to LPC polynomial a[0..order].
void decode_tns_lpc(int order, int coef_res_bits, const int * q_signed, float * lpc) {
    const double iqfac = ((1 << (coef_res_bits - 1)) - 0.5) / (kPi * 0.5);
    const double iqfac_m = ((1 << (coef_res_bits - 1)) + 0.5) / (kPi * 0.5);
    double rc[12];
    for (int i = 0; i < order; i++) {
        rc[i] = std::sin(static_cast<double>(q_signed[i]) / (q_signed[i] >= 0 ? iqfac : iqfac_m));
    }
    double a[13]{};
    double b[13]{};
    a[0] = 1.0;
    for (int m = 1; m <= order; m++) {
        for (int i = 1; i < m; i++) b[i] = a[i] + rc[m - 1] * a[m - i];
        for (int i = 1; i < m; i++) a[i] = b[i];
        a[m] = rc[m - 1];
    }
    for (int i = 0; i <= order; i++) lpc[i] = static_cast<float>(a[i]);
}

// Compute reflection coefficients via Levinson-Durbin on autocorrelation r[0..order]; returns prediction gain.
double levinson_durbin(const double * r, int order, double * rc_out) {
    if (r[0] <= 1e-18) return 1.0;
    double a[13]{};
    double b[13]{};
    a[0] = 1.0;
    double err = r[0];
    for (int m = 1; m <= order; m++) {
        double acc = r[m];
        for (int i = 1; i < m; i++) acc += a[i] * r[m - i];
        const double k = std::clamp(-acc / err, -0.75, 0.75);
        rc_out[m - 1] = k;
        for (int i = 1; i < m; i++) b[i] = a[i] + k * a[m - i];
        for (int i = 1; i < m; i++) a[i] = b[i];
        a[m] = k;
        err *= (1.0 - k * k);
        if (err <= 1e-18) {
            for (int j = m; j < order; j++) rc_out[j] = 0.0;
            break;
        }
    }
    return err > 1e-18 ? (r[0] / err) : 1.0;
}

}  // namespace

TnsInfo apply_tns(float * spec, bool is_short, int max_sfb, const RateConfig & cfg) {
    TnsInfo info;
    info.num_windows = is_short ? kNumShortWindows : 1;

    const int num_swb = is_short ? cfg.num_swb_short : cfg.num_swb_long;
    const int tns_max_bands = is_short ? cfg.tns_max_short : cfg.tns_max_long;
    const int * swb_offset = is_short ? cfg.swb_short : cfg.swb_long;
    const int win_len = is_short ? kShortSamples : kFrameSamples;
    const int max_order = is_short ? 5 : 8;

    // Filter upper bands above ~1.5 kHz, capped by min(max_sfb, tns_max_bands).
    const int top_band = std::min(max_sfb, tns_max_bands);
    int start_band = 0;
    const float target_line = 1500.0f / (0.5f * static_cast<float>(cfg.sample_rate)) * static_cast<float>(win_len);
    while (start_band < top_band && static_cast<float>(swb_offset[start_band]) < target_line) start_band++;

    if (top_band - start_band < 3) return info;

    const int start_line = swb_offset[start_band];
    const int end_line = swb_offset[top_band];
    const int size = end_line - start_line;
    if (size <= max_order + 8) return info;

    // In ISO/IEC 13818-7 Clause 14.3, decoder counts length down from bottom = num_swb, then clamps to
    // min(bottom/top, TNS_MAX_BANDS, max_sfb). So length = num_swb - start_band covers [start_band..top_band).
    const int max_len_field = is_short ? 15 : 63;
    const int length = num_swb - start_band;
    if (length <= 0 || length > max_len_field) return info;

    constexpr double kIqFacPos = 7.5 / (kPi * 0.5);
    constexpr double kIqFacNeg = 8.5 / (kPi * 0.5);

    for (int w = 0; w < info.num_windows; w++) {
        float * x = spec + w * win_len + start_line;

        // Only apply TNS when the target band has broadband energy; a narrowband tone produces
        // resonant LPC poles that amplify quantization noise in the decoder's all-pole filter.
        double total_e = 0.0;
        double max_band_e = 0.0;
        for (int b = start_band; b < top_band; b++) {
            double be = 0.0;
            for (int k = swb_offset[b]; k < swb_offset[b + 1]; k++) {
                const double v = spec[w * win_len + k];
                be += v * v;
            }
            total_e += be;
            if (be > max_band_e) max_band_e = be;
        }
        if (total_e <= 1e-6 || max_band_e > 0.45 * total_e) continue;

        // Autocorrelation with lag window to limit pole sharpness.
        double r[13]{};
        for (int lag = 0; lag <= max_order; lag++) {
            double s = 0.0;
            for (int i = 0; i < size - lag; i++) {
                s += static_cast<double>(x[i]) * static_cast<double>(x[i + lag]);
            }
            const double lag_w = std::exp(-0.5 * (0.08 * lag) * (0.08 * lag));
            r[lag] = s * lag_w;
        }
        if (r[0] <= 1e-6) continue;

        double rc[12]{};
        const double pg = levinson_durbin(r, max_order, rc);
        if (pg < 1.6) continue;

        // Quantize reflection coefficients to 4-bit signed [-8..7] and trim trailing near-zero terms.
        int q[12]{};
        int order = max_order;
        for (int i = 0; i < max_order; i++) {
            const double ang = std::asin(std::clamp(rc[i], -0.75, 0.75));
            const double scaled = ang * (ang >= 0.0 ? kIqFacPos : kIqFacNeg);
            q[i] = std::clamp(static_cast<int>(std::lround(scaled)), -8, 7);
        }
        while (order > 0 && q[order - 1] == 0) order--;
        if (order == 0) continue;

        // Verify the quantized FIR filter actually lowers spectral energy (positive prediction gain).
        float lpc[13]{};
        decode_tns_lpc(order, 4, q, lpc);

        std::vector<float> filtered(static_cast<size_t>(size));
        double e_in = 0.0, e_out = 0.0;
        for (int i = 0; i < size; i++) {
            double y = x[i];
            const int lim = std::min(i, order);
            for (int k = 1; k <= lim; k++) y += static_cast<double>(lpc[k]) * x[i - k];
            filtered[static_cast<size_t>(i)] = static_cast<float>(y);
            e_in += static_cast<double>(x[i]) * x[i];
            e_out += y * y;
        }
        if (e_out * 1.35 >= e_in) continue;

        // Apply in-place and record TNS side info.
        std::copy(filtered.begin(), filtered.end(), x);
        TnsWindow & tw = info.win[w];
        tw.n_filt = 1;
        tw.coef_res = 1;
        tw.length = length;
        tw.order = order;
        tw.direction = 0;
        tw.coef_compress = 1;
        for (int i = 0; i < order; i++) {
            tw.coef[i] = q[i];
            if (q[i] < -4 || q[i] > 3) tw.coef_compress = 0;
        }
        info.present = true;
    }

    return info;
}

int tns_bits(const TnsInfo & tns, bool is_short) {
    if (!tns.present) return 0;
    const int n_filt_bits = is_short ? 1 : 2;
    const int len_bits = is_short ? 4 : 6;
    const int ord_bits = is_short ? 3 : 5;
    int bits = 0;
    for (int w = 0; w < tns.num_windows; w++) {
        bits += n_filt_bits;
        const TnsWindow & tw = tns.win[w];
        if (tw.n_filt > 0) {
            bits += 1;  // coef_res
            bits += len_bits + ord_bits;
            if (tw.order > 0) {
                const int cbits = (tw.coef_res + 3) - tw.coef_compress;
                bits += 1 + 1 + tw.order * cbits;
            }
        }
    }
    return bits;
}

void write_tns_data(BitWriter & bw, const TnsInfo & tns, bool is_short) {
    const int n_filt_bits = is_short ? 1 : 2;
    const int len_bits = is_short ? 4 : 6;
    const int ord_bits = is_short ? 3 : 5;
    for (int w = 0; w < tns.num_windows; w++) {
        const TnsWindow & tw = tns.win[w];
        bw.put(static_cast<uint32_t>(tw.n_filt), n_filt_bits);
        if (tw.n_filt > 0) {
            bw.put(static_cast<uint32_t>(tw.coef_res), 1);
            bw.put(static_cast<uint32_t>(tw.length), len_bits);
            bw.put(static_cast<uint32_t>(tw.order), ord_bits);
            if (tw.order > 0) {
                bw.put(static_cast<uint32_t>(tw.direction), 1);
                bw.put(static_cast<uint32_t>(tw.coef_compress), 1);
                const int cbits = (tw.coef_res + 3) - tw.coef_compress;
                const uint32_t mask = (1u << cbits) - 1u;
                for (int i = 0; i < tw.order; i++) {
                    bw.put(static_cast<uint32_t>(tw.coef[i]) & mask, cbits);
                }
            }
        }
    }
}

}  // namespace irodori::audio::aac
