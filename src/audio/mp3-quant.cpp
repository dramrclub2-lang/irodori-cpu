#include "audio/mp3-quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "audio/mp3-psycho.h"

namespace irodori::audio::mp3 {

namespace {

int lowpass_line(int sample_rate, int bitrate_kbps, int total_lines) {
    float cutoff_hz;
    if (bitrate_kbps <= 32) cutoff_hz = 9500.0f;
    else if (bitrate_kbps <= 40) cutoff_hz = 11000.0f;
    else if (bitrate_kbps <= 48) cutoff_hz = 12500.0f;
    else if (bitrate_kbps <= 56) cutoff_hz = 14000.0f;
    else if (bitrate_kbps <= 64) cutoff_hz = 16800.0f;
    else if (bitrate_kbps <= 80) cutoff_hz = 18500.0f;
    else if (bitrate_kbps <= 160) cutoff_hz = 20500.0f;
    else if (bitrate_kbps <= 192) cutoff_hz = 21500.0f;
    else cutoff_hz = 24000.0f;
    const float nyquist = 0.5f * static_cast<float>(sample_rate);
    const int line = static_cast<int>(std::floor(cutoff_hz / nyquist * static_cast<float>(total_lines)));
    return std::clamp(line, 16, total_lines);
}

void apply_lowpass(float * xr, int block_type, int sr_index, int bitrate_kbps) {
    const int rate = kSampleRates[sr_index];
    if (block_type != kBlockShort) {
        const int cut = lowpass_line(rate, bitrate_kbps, kSamplesPerGranule);
        std::fill(xr + cut, xr + kSamplesPerGranule, 0.0f);
        return;
    }

    const int cut = lowpass_line(rate, bitrate_kbps, kSamplesPerGranule / 3);
    const int * bands = kSfbShort[sr_index];
    for (int s = 0; s < kSfbShortMax; ++s) {
        const int width = bands[s + 1] - bands[s];
        const int keep = std::clamp(cut - bands[s], 0, width);
        for (int w = 0; w < 3; ++w) {
            float * window = xr + 3 * bands[s] + w * width;
            std::fill(window + keep, window + width, 0.0f);
        }
    }
}

float prepare(const float * xr, int sr_index, const GranuleData & gr, float * scaled) {
    for (int i = 0; i < kSamplesPerGranule; ++i) {
        const float x = std::fabs(xr[i]);
        scaled[i] = std::sqrt(x * std::sqrt(x));
    }

    if (gr.block_type == kBlockNormal) {
        const int * bands = kSfbLong[sr_index];
        for (int s = 0; s < kSfbLongMax - 1; ++s) {
            const int sf = gr.scalefac_l[s];
            if (sf == 0) continue;
            const float weight = std::exp2(0.375f * (1 + gr.scalefac_scale) * sf);
            for (int i = bands[s]; i < bands[s + 1]; ++i) scaled[i] *= weight;
        }
    }
    return *std::max_element(scaled, scaled + kSamplesPerGranule);
}

void fit_gain(const float * scaled, float peak, int sr_index, int limit, GranuleData & gr) {
    // Moving up 75 gain steps takes even a magnitude of 8191
    // below the first decision boundary (0.5 raised to the power 3/4).
    const int first = 210 + static_cast<int>(std::ceil(std::log2(peak / 8191.0f) * (16.0f / 3)));
    int lo = std::clamp(first, 0, 255);
    int hi = std::min(255, lo + 75);
    int ix[kSamplesPerGranule];
    while (lo <= hi) {
        const int gain = (lo + hi) / 2;
        const float mult = std::exp2((210 - gain) * 0.1875f);
        for (int i = 0; i < kSamplesPerGranule; ++i) {
            const float x = scaled[i] * mult;
            // Above the zero-to-one boundary, the midpoints in the
            // reconstructed (4/3 power) domain approach half integers.
            ix[i] = static_cast<int>(x + (x >= 1 ? 0.48f : 0.4054f));
        }
        const HuffChoice choice = choose_huffman(ix, gr.block_type, sr_index);
        if (choice.bits <= limit) {
            gr.global_gain = gain;
            gr.huff = choice;
            std::memcpy(gr.ix, ix, sizeof(ix));
            hi = gain - 1;
        } else {
            lo = gain + 1;
        }
    }
}

}  // namespace

void quantize_granule(const float * xr_in, int block_type, int sr_index, int bitrate_kbps, int budget, GranuleData & gr) {
    gr = GranuleData{};
    gr.block_type = block_type;
    float xr[kSamplesPerGranule];
    std::memcpy(xr, xr_in, sizeof(xr));
    apply_lowpass(xr, block_type, sr_index, bitrate_kbps);
    budget = std::clamp(budget, 0, 4095);
    shape_noise(xr, sr_index, bitrate_kbps, gr);
    if (compute_part2_bits(gr) > budget) {
        gr = GranuleData{};
        gr.block_type = block_type;
    }

    float scaled[kSamplesPerGranule];
    const float peak = prepare(xr, sr_index, gr, scaled);
    if (peak > 1e-10f) {
        fit_gain(scaled, peak, sr_index, budget - gr.part2_bits, gr);
        for (int i = 0; i < kSamplesPerGranule; ++i) {
            if (xr[i] < 0) gr.ix[i] = -gr.ix[i];
        }
    }
    gr.part2_3_length = gr.part2_bits + gr.huff.bits;
}

}  // namespace irodori::audio::mp3
