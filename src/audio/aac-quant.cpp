#include "audio/aac-quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace irodori::audio::aac {

namespace {

float quant_mult(int sf) {
    static const auto table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) t[i] = std::exp2((100 - i) * 0.1875f);
        return t;
    }();
    return table[sf];
}

struct Band {
    int off, width;
    float rms, shape;
    int min_sf;
    int noise_from = 256;
    int noise_sf = 0;
};

struct Spectrum {
    Band bands[kNumShortWindows * kMaxSfbShort];
    float power[kFrameSamples];
    int sign[kFrameSamples];
};

int cutoff(const RateConfig & cfg, bool short_block, int kbps) {
    const int count = short_block ? cfg.num_swb_short : cfg.num_swb_long;
    if (kbps > 48) return count;
    const int * swb = short_block ? cfg.swb_short : cfg.swb_long;
    const int hz = kbps <= 32 ? 10500 : 13500;
    const int n = short_block ? kShortSamples : kFrameSamples;
    int s = 0;
    while (s < count && swb[s] * cfg.sample_rate < 2 * n * hz) ++s;
    return s;
}

float tilt(float hz) {
    if (hz < 500) return -10;
    if (hz < 1200) return -6;
    if (hz < 4000) return -3;
    if (hz < 8000) return 0;
    return hz < 14000 ? 1 : 2;
}

void shape_spectrum(Spectrum & x, const float * amplitude, const FrameData & frame,
                    const int * swb, int limit, int sample_rate, bool allow_noise) {
    const bool short_block = frame.window_sequence == kEightShort;
    const float bin_hz = sample_rate / (short_block ? 256.0f : 2048.0f);
    float peak = 0;
    int min_gain = 0;
    int off = 0;
    for (int g = 0; g < frame.num_groups; ++g) {
        for (int s = 0; s < limit; ++s) {
            Band & b = x.bands[g * limit + s];
            b.off = off;
            b.width = frame.group_len[g] * (swb[s + 1] - swb[s]);
            float energy = 0, largest = 0;
            for (int i = off; i < off + b.width; ++i) {
                energy += amplitude[i] * amplitude[i];
                largest = std::max(largest, x.power[i]);
            }
            off += b.width;
            b.rms = std::sqrt(energy / b.width);
            peak = std::max(peak, b.rms);
            const float need = std::log2(std::max(1e-12f, largest) / kMaxQuant) / 0.1875f;
            b.min_sf = std::max(0, 100 + static_cast<int>(std::ceil(need)));
            min_gain = std::max(min_gain, b.min_sf);

            // Only substitute noise where the band is diffuse and its mean power
            // is below a fifth of the energy of the first nonzero quantizer level.
            const float hz = (swb[s] + swb[s + 1]) * 0.5f * bin_hz;
            if (!short_block && allow_noise && hz >= 9000 && energy >= 1 &&
                largest * largest < 6 * b.rms * std::sqrt(b.rms)) {
                b.noise_from = 101 + static_cast<int>(std::floor(2 * std::log2(5 * energy / b.width)));
                b.noise_sf = static_cast<int>(std::round(2 * std::log2(energy)));
            }
            b.shape = tilt(hz);
        }
    }

    // Follow half the log spectral envelope, less on attacks. Stop boosting
    // the sidelobes of a strong tone and smooth neighboring scalefactors.
    const float base = 100 + 4 * std::log2(peak);
    for (int g = 0; g < frame.num_groups; ++g) {
        Band * bands = x.bands + g * limit;
        for (int s = 0; s < limit; ++s) {
            Band & b = bands[s];
            b.shape += 2 * std::log2(std::max(b.rms / peak, 0.0002f));
            if (short_block) b.shape *= 0.5f;
            // All scalefactors span at most 56 steps before the energy
            // correction, so even a run of skipped bands leaves a legal delta.
            b.min_sf = std::max(b.min_sf, min_gain - 56);
        }
        float prev = bands[0].shape;
        for (int s = 0; s < limit; ++s) {
            const float cur = bands[s].shape;
            const float next = bands[std::min(s + 1, limit - 1)].shape;
            bands[s].shape = base + 0.25f * (prev + 2 * cur + next);
            prev = cur;
        }
    }
}

struct Quantization {
    int sf[kNumShortWindows][kMaxSfbLong]{};
    int q[kFrameSamples]{};
    SectionPlan plan;
    int global_gain = 0;
    int bits = 0;
};

int quantize_band(const Spectrum & x, const Band & b, int sf, int * q) {
    const float mult = quant_mult(sf);
    float energy = 0;
    for (int i = b.off; i < b.off + b.width; ++i) {
        const float v = x.power[i] * mult;
        // Approximate the midpoints after reconstruction. The first one
        // is 0.5 raised to the power 3/4, the others approach half integers.
        const int m = std::min(kMaxQuant, static_cast<int>(v + (v >= 1 ? 0.48f : 0.4054f)));
        q[i] = x.sign[i] ? -m : m;
        const float recon = pow43(m);
        energy += recon * recon;
    }
    if (energy == 0) return -1;
    const float match = 100 + 4 * std::log2(b.rms * std::sqrt(b.width / energy));
    return std::clamp(static_cast<int>(std::round(match)), std::max(0, sf - 2), std::min(255, sf + 2));
}

void quantize(const Spectrum & x, const int * swb, int limit, const FrameData & frame, float gain, Quantization & out) {
    const bool short_block = frame.window_sequence == kEightShort;
    bool noise[kMaxSfbLong]{};
    int prev_noise = -1;
    int last = 0;
    int prev = -1;
    for (int g = 0; g < frame.num_groups; ++g) {
        for (int s = 0; s < limit; ++s) {
            const Band & b = x.bands[g * limit + s];
            const int sf = std::clamp(static_cast<int>(b.shape + gain + 0.5f), b.min_sf, 255);
            if (sf >= b.noise_from && (prev_noise < 0 || std::abs(b.noise_sf - prev_noise) <= 60)) {
                noise[s] = true;
                prev_noise = b.noise_sf;
                out.sf[g][s] = prev_noise;
                last = std::max(last, s + 1);
                continue;
            }
            const int scale = quantize_band(x, b, sf, out.q);
            if (scale >= 0) {
                last = std::max(last, s + 1);
                if (prev < 0) out.global_gain = scale;
                prev = scale;
            }
            out.sf[g][s] = prev;
        }
    }
    if (prev < 0) out.global_gain = 100;

    int dst = 0;
    for (int g = 0; g < frame.num_groups; ++g) {
        for (int s = 0; s < last; ++s) {
            if (out.sf[g][s] < 0) out.sf[g][s] = out.global_gain;
        }
        const int width = swb[last] * frame.group_len[g];
        const int src = x.bands[g * limit].off;
        if (dst != src) std::memmove(out.q + dst, out.q + src, width * sizeof(int));
        dst += width;
    }
    out.plan = plan_sections(out.q, short_block, frame.num_groups, frame.group_len, last, swb,
                             short_block ? nullptr : noise);
    out.bits = out.plan.spectral_bits + out.plan.section_bits + count_scalefactor_bits(out.plan, out.global_gain, out.sf);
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
                      const Mdct & mdct_long,
                      const Mdct & mdct_short,
                      FrameData & frame) {
    frame.window_sequence = window_sequence;
    frame.window_shape = cur_shape;
    const bool short_block = window_sequence == kEightShort;
    const int * swb = short_block ? cfg.swb_short : cfg.swb_long;
    const int limit = cutoff(cfg, short_block, bitrate_kbps);
    if (short_block) {
        frame.num_groups = psy.num_groups;
        frame.scale_factor_grouping = psy.scale_factor_grouping;
        std::copy_n(psy.group_len, psy.num_groups, frame.group_len);
    } else {
        frame.group_len[0] = 1;
    }

    float spec[kFrameSamples];
    compute_aac_mdct(pcm_2048, window_sequence, prev_shape, cur_shape, mdct_long, mdct_short, spec);
    if (target_bits >= 512) frame.tns = apply_tns(spec, short_block, limit, cfg);

    // Single-channel element, ICS, flags, ID_END and up to seven padding bits.
    const int fixed = short_block ? 43 : 39;
    Spectrum x;
    float amplitude[kFrameSamples];
    const float peak = interleave_aac_spectrum(spec, short_block, frame.num_groups, frame.group_len,
                                              limit, swb, amplitude, x.power, x.sign);
    if (peak < 1e-4f) {
        frame.tns = TnsInfo{};
        frame.payload_bits = fixed;
        return;
    }
    const int overhead = fixed + tns_bits(frame.tns, short_block);
    const int budget = target_bits - overhead;
    shape_spectrum(x, amplitude, frame, swb, limit, cfg.sample_rate, budget >= 768);

    // Half steps let bands with different fractional offsets cross their
    // quantization boundaries separately. Only the best trial needs to survive.
    Quantization trials[2];
    int best = 0;
    int lo = -150, hi = 150;
    while (lo <= hi) {
        const int mid = (lo + hi) / 2;
        auto & candidate = trials[1 - best];
        quantize(x, swb, limit, frame, mid * 0.5f, candidate);
        if (candidate.bits <= budget) {
            best = 1 - best;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }

    const auto & q = trials[best];
    frame.max_sfb = q.plan.max_sfb;
    frame.global_gain = q.global_gain;
    std::memcpy(frame.sf, q.sf, sizeof(frame.sf));
    std::memcpy(frame.q_grouped, q.q, sizeof(frame.q_grouped));
    frame.sections = q.plan;
    frame.payload_bits = q.bits + overhead;
}

}  // namespace irodori::audio::aac
