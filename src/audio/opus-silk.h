#pragma once

#include "opus-range.h"

#include <array>
#include <cstdint>

// SILK's 20 ms frames of wide-band speech (RFC 6716, 4.2): the first 8 kHz of a hybrid packet. Samples are at 16 kHz on
// a scale of 32768.
namespace irodori::audio::silk {

using celt::Range;

constexpr int order = 16, subframes = 4, subframe = 80, frame = subframes * subframe;
constexpr int min_lag = 32, max_lag = 288;
constexpr int shape_order = 32;
constexpr int past = 2 * frame, ahead = 128;  // Samples the analysis sees before and after a frame.

// opus-silk-tables.cpp
extern const uint8_t frame_type[4], gain_high[2][8], gain_change[41];
extern const uint8_t envelope_index[2][32], residual_index[8][9], residual_more[7];
extern const uint8_t envelopes[32][16], residual_choice[32][16], prediction[2][15];
extern const uint16_t prediction_choice[32];
extern const int16_t spacing[17], cosine[129];
extern const uint8_t cosine_order[16], interpolation[5];
extern const uint8_t lag_high[32], contour_index[34];
extern const int8_t contours[34][4];
extern const uint8_t periodicity[3], taps_index[56];
extern const int8_t taps[56][5];
extern const uint8_t memory_scale[3];
extern const uint8_t rate_level[2][9], pulse_count[11][18], splits[4][16][17], negative[2][7];

// The periodicity's first filter in taps[], and how many it has.
constexpr int first_taps[] = {0, 8, 24}, count_taps[] = {8, 16, 32};

using Filter = std::array<float, order>;
// Line spectral frequencies over pi, in 32768ths.
using Lsf = std::array<int, order>;

struct Envelope {
    int index = 0;
    std::array<int, order> residual{};
    Lsf lsf{};
    float bits = 0;
};

// What a packet says of a frame.
struct Frame {
    bool voiced = false;
    std::array<int, subframes> gain{};  // In steps of 1.37 dB.
    Envelope envelope;
    int blend = 4;  // Quarters of the way from the last frame's envelope to this one's, for the first half.
    int lag = min_lag, contour = 0, periodicity = 0;
    std::array<int, subframes> taps{};
    int seed = 0;
    std::array<int, frame> pulses{};

    int lag_of(int k) const;
    const int8_t * taps_of(int k) const { return silk::taps[first_taps[periodicity] + taps[k]]; }
};

// Bits of a symbol by its probabilities.
float cost(const uint8_t * pdf, int index);

// opus-silk-code.cpp
float gain(int step);
int coded_gain(int step, int last, bool first);  // The step the decoder gets where this one is wanted.
void code(Range & range, const Frame & f);

// opus-silk-lsf.cpp
Filter to_filter(const Lsf & lsf);
bool to_lsf(const double * filter, Lsf & lsf);
Lsf blended(const Lsf & before, const Lsf & now, int quarters);
// The envelopes nearest to these frequencies, at most n.
int nearest(const Lsf & lsf, bool voiced, Envelope * out, int n);

// opus-silk-analysis.cpp. x points at a frame's first sample, with `past` before it and `ahead` after it.
// The noise a subframe may carry: the quantizer's error is level^2 / |1 - sum of filter z^-k|^2.
struct Shape {
    std::array<float, shape_order> filter{};
    float level = 1;
    std::array<float, order + 1> correlation{};  // Of noise with this spectrum.
};
// Each 1 of fineness halves the noise's level.
Shape find_shape(const float * center, float fineness);

struct Pitch {
    float strength = 0;  // The correlation with the last period, 0 to 1.
    int lag = min_lag, contour = 0;
};
Pitch find_pitch(const float * x);
// Filters over the last pitch period by the residual's correlations; returns the bits they save.
float find_taps(const float * x, Frame & f, const std::array<float, subframes> & noise);
void find_envelope(const float * x, const std::array<Shape, subframes> & shapes, const Lsf * before, Frame & f);

// opus-silk-quant.cpp. The decoder's output and the noise so far.
struct Memory {
    static constexpr int kept = max_lag + order + 4;
    std::array<float, kept> output{};
    std::array<float, shape_order> noise{};
};
// Fills f.pulses and f.seed.
void quantize(const float * x, Frame & f, const std::array<Filter, 2> & filters,
              const std::array<Shape, subframes> & shapes, Memory & memory);

class Encoder {
public:
    // Codes the frame that starts at x.
    void encode(Range & range, const float * x, float fineness);

private:
    // Whether the pitch filters let an error in the decoder's past die out.
    bool settles(const Frame & f);

    Memory memory_;
    std::array<float, 17> growth_{};  // Of such an error since the last unvoiced frame, in octaves, by frequency.
    Lsf lsf_{};
    int gain_ = 10;
    bool started_ = false;
};

}  // namespace irodori::audio::silk
