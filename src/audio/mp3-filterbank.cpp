#include "audio/mp3-filterbank.h"

#include <cmath>
#include <cstring>

namespace irodori::audio::mp3 {

namespace {

constexpr double kPi = 3.14159265358979323846;

}  // namespace

Filterbank::Filterbank() {
    for (int k = 0; k < 16; k++) {
        for (int d = 0; d < 16; d++) {
            dct_even_[d][k] = static_cast<float>(std::cos((2 * k + 1) * (2 * d) * kPi / 64.0));
            dct_odd_[d][k] = static_cast<float>(std::cos((2 * k + 1) * (2 * d + 1) * kPi / 64.0));
        }
    }

    // ISO/IEC 11172-3 MDCT windows (normal, start, stop, short).
    for (int i = 0; i < 36; i++) {
        win_[kBlockNormal][i] = static_cast<float>(std::sin(kPi / 36.0 * (i + 0.5)));
    }
    for (int i = 0; i < 18; i++) win_[kBlockStart][i] = win_[kBlockNormal][i];
    for (int i = 18; i < 24; i++) win_[kBlockStart][i] = 1.0f;
    for (int i = 24; i < 30; i++) win_[kBlockStart][i] = static_cast<float>(std::sin(kPi / 12.0 * (i - 18 + 0.5)));
    for (int i = 30; i < 36; i++) win_[kBlockStart][i] = 0.0f;

    for (int i = 0; i < 6; i++) win_[kBlockStop][i] = 0.0f;
    for (int i = 6; i < 12; i++) win_[kBlockStop][i] = static_cast<float>(std::sin(kPi / 12.0 * (i - 6 + 0.5)));
    for (int i = 12; i < 18; i++) win_[kBlockStop][i] = 1.0f;
    for (int i = 18; i < 36; i++) win_[kBlockStop][i] = win_[kBlockNormal][i];

    for (int i = 0; i < 12; i++) {
        win_short_[i] = static_cast<float>(std::sin(kPi / 12.0 * (i + 0.5)));
    }

    // Forward MDCT basis scaled by 4/N (1/9 for N=36, 1/3 for N=12) to match the unnormalized Layer III IMDCT.
    for (int k = 0; k < 18; k++) {
        for (int i = 0; i < 36; i++) {
            mdct36_[i][k] = static_cast<float>((1.0 / 9.0) * std::cos(kPi / 72.0 * (2 * i + 1 + 18) * (2 * k + 1)));
        }
    }
    for (int k = 0; k < 6; k++) {
        for (int i = 0; i < 12; i++) {
            mdct12_[k][i] = static_cast<float>((1.0 / 3.0) * std::cos(kPi / 24.0 * (2 * i + 1 + 6) * (2 * k + 1)));
        }
    }

    for (int i = 0; i < 8; i++) {
        const double c = kAliasCi[i];
        const double inv = 1.0 / std::sqrt(1.0 + c * c);
        alias_cs_[i] = static_cast<float>(inv);
        alias_ca_[i] = static_cast<float>(c * inv);
    }
}

void Filterbank::polyphase_step(const float * pcm32, float * sb32) {
    fifo_off_ = (fifo_off_ - 32) & 511;
    for (int j = 0; j < 32; j++) {
        fifo_[(fifo_off_ + 31 - j) & 511] = pcm32[j];
    }

    // fifo_off_ moves by 32, so a run of 32 never wraps.
    float y[64]{};
    for (int tap = 0; tap < 512; tap += 32) {
        const float * x = fifo_ + ((fifo_off_ + tap) & 511);
        for (int i = 0; i < 32; ++i) y[(tap & 32) + i] += kAnalysisWindow[tap + i] * x[i];
    }

    // Fold 64-point cos((2k+1)*(i-16)*pi/64) into 32-point DCT-III inputs u[0..31].
    float u[32];
    u[0] = y[16];
    for (int d = 1; d < 16; d++) u[d] = y[16 - d] + y[16 + d];
    u[16] = y[0] + y[32];
    for (int d = 17; d < 32; d++) u[d] = y[16 + d] - y[80 - d];

    float even[16]{}, odd[16]{};
    for (int d = 0; d < 16; ++d) {
        for (int k = 0; k < 16; ++k) {
            even[k] += dct_even_[d][k] * u[2 * d];
            odd[k] += dct_odd_[d][k] * u[2 * d + 1];
        }
    }
    for (int k = 0; k < 16; ++k) {
        sb32[k] = even[k] + odd[k];
        sb32[31 - k] = even[k] - odd[k];
    }
}

void Filterbank::analyze(const float * pcm, int block_type, int sr_index, float * xr) {
    float cur_sb[kSubbands][18];
    for (int t = 0; t < 18; t++) {
        float sb32[kSubbands];
        polyphase_step(pcm + t * kSubbands, sb32);
        for (int sb = 0; sb < kSubbands; sb++) {
            cur_sb[sb][t] = ((sb & 1) && (t & 1)) ? -sb32[sb] : sb32[sb];
        }
    }

    if (block_type == kBlockShort) {
        float raw[3][192];
        for (int sb = 0; sb < kSubbands; sb++) {
            float buf[36];
            std::memcpy(buf, prev_sb_[sb], 18 * sizeof(float));
            std::memcpy(buf + 18, cur_sb[sb], 18 * sizeof(float));
            std::memcpy(prev_sb_[sb], cur_sb[sb], 18 * sizeof(float));

            for (int w = 0; w < 3; w++) {
                float z[12];
                for (int i = 0; i < 12; i++) z[i] = buf[6 + 6 * w + i] * win_short_[i];
                for (int k = 0; k < 6; k++) {
                    float s = 0.0f;
                    for (int i = 0; i < 12; i++) s += mdct12_[k][i] * z[i];
                    raw[w][sb * 6 + k] = s;
                }
            }
        }
        // Reorder short block lines into ISO/IEC 11172-3 scalefactor band -> window -> line order.
        const int * sfb = kSfbShort[sr_index];
        int out_idx = 0;
        for (int b = 0; b < kSfbShortMax; b++) {
            for (int w = 0; w < 3; w++) {
                for (int j = sfb[b]; j < sfb[b + 1]; j++) {
                    xr[out_idx++] = raw[w][j];
                }
            }
        }
        return;
    }

    const float * w = win_[block_type];
    for (int sb = 0; sb < kSubbands; sb++) {
        float z[36];
        for (int i = 0; i < 18; i++) z[i] = prev_sb_[sb][i] * w[i];
        for (int i = 0; i < 18; i++) z[18 + i] = cur_sb[sb][i] * w[18 + i];
        std::memcpy(prev_sb_[sb], cur_sb[sb], 18 * sizeof(float));

        float sum[18]{};
        for (int i = 0; i < 36; ++i) {
            for (int k = 0; k < 18; ++k) sum[k] += mdct36_[i][k] * z[i];
        }
        std::memcpy(xr + sb * 18, sum, sizeof(sum));
    }

    // Encoder alias reduction cancels the PQMF overlap before quantization; the decoder inverts it.
    for (int sb = 0; sb < kSubbands - 1; sb++) {
        for (int i = 0; i < 8; i++) {
            const int idx_a = sb * 18 + 17 - i;
            const int idx_b = (sb + 1) * 18 + i;
            const float a = xr[idx_a];
            const float b = xr[idx_b];
            xr[idx_a] = a * alias_cs_[i] + b * alias_ca_[i];
            xr[idx_b] = b * alias_cs_[i] - a * alias_ca_[i];
        }
    }
}

}  // namespace irodori::audio::mp3
