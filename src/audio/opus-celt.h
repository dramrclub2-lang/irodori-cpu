#pragma once

#include "opus-range.h"

#include <array>

// CELT's 20 ms mono frames (RFC 6716, 4.3): a whole frame, or the bands over 8 kHz of a hybrid one.
namespace irodori::audio::celt {

constexpr int frame = 960, overlap = 120, bands = 21, hybrid_band = 17;
constexpr int max_period = 1024, min_period = 15;
constexpr float preemphasis = 27853.0f / 32768;
// RFC 6716, Table 55. A 20 ms band contains eight times the bins at 2.5 ms.
constexpr int edge[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100};
constexpr int width(int i) { return edge[i + 1] - edge[i]; }
constexpr int log_width[] = {0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 21, 21, 24, 29, 34, 36};
// RFC 6716, Appendix A: the mean energies in sixteenths of an octave.
constexpr int mean_energy[] = {103, 100, 92, 85, 81, 77, 72, 70, 78, 75, 73, 71, 78, 74, 69, 72, 70, 74, 76, 71, 60};

using Spectrum = std::array<float, frame>;
using Energies = std::array<float, bands>;
using Bits = std::array<int, bands>;

// The pitch pre-filter of a frame. Its gain is in 3/32, 0 for none.
struct Pitch {
    int period = min_period, gain = 0;
};

struct Transient {
    bool strong = false;
    float excess = 0;  // 0 to 1, how far the energy varies within the frame.
};

// What the encoder chooses for a frame besides its values.
struct Choices {
    bool short_blocks = false;
    Bits tf{};  // The change of each band's resolution in octaves, over zero for finer frequencies.
    Bits tf_flag{};
    bool tf_select = false;
    Bits boost{};  // Eighths of a bit, whole quanta.
    int trim = 5;
};

struct Allocation {
    // Fine energies use whole raw bits. The shapes and balance use eighths.
    Bits fine{}, shape{}, priority{};
    int coded = bands, balance = 0;
    bool collapse_bit = false;  // Short blocks with room for it say whether the decoder fills collapsed bands.
};

double power(const float * x, int n);

// opus-mdct.cpp. A band of short blocks holds each bin's eight times together.
Spectrum mdct(const float * x, bool short_blocks);
Energies log_energy(const Spectrum & spectrum);
void normalize(Spectrum & spectrum);

// opus-pitch.cpp
class Prefilter {
public:
    // x: the overlap of the last frame and the new samples, which are filtered in place.
    Pitch run(float * x, bool enabled);

private:
    std::array<float, max_period + frame> history_{};
    Pitch last_;
};

// opus-analysis.cpp
Transient find_transient(const float * x);
bool energy_jump(const Energies & now, const Energies & last);
// How the bands stand out: what their boosts and their resolutions follow.
struct Prominence {
    Energies importance;
    Bits boost{};
    float depth;  // The loudest band over the floor, in 6 dB.
};
Prominence find_prominence(const Energies & energy, const Energies & steady, int start);
int choose_trim(const Energies & energy, float excess);
void choose_resolution(Choices & c, const Spectrum & shape, const Energies & importance, float excess, int bytes);

// opus-energy.cpp
void coarse(Range & range, int start, const Energies & target, Energies & history, bool force_intra);
void fine(Range & range, int start, const Allocation & allocation, const Energies & target, Energies & history);
void refine(Range & range, int start, const Allocation & allocation, const Energies & target, Energies & history);

// opus-allocation.cpp. A boost's step in eighths of a bit.
int quantum(int band);
void code_resolution(Range & range, int start, Choices & c);
void code_boosts(Range & range, int start, Choices & c);
Allocation allocate(Range & range, int start, const Choices & c);

// opus-pvq.cpp. Turns neighbours into their sums and differences, in each of `stride` interleaved series of n.
void haar(float * x, int n, int stride);
// The spectrum is used up.
void shapes(Range & range, int start, const Allocation & allocation, const Choices & c, Spectrum & spectrum,
            bool anti_collapse);

// A stream's frames, from the given band on: 0, or hybrid_band after SILK.
class Encoder {
public:
    Encoder(int start, bool boost_speech) : start_(start), boost_speech_(boost_speech) { energy_.fill(-28); }
    // 20 ms after pre-emphasis, coded after what the range holds in about this many more eighths of a bit.
    void encode(Range & range, const float * samples, int budget);

private:
    int start_, transients_ = 0;
    bool boost_speech_;
    std::array<float, overlap> tail_{};
    Energies energy_, error_{};
    float average_ = 0;
    bool restart_ = true;
    Prefilter prefilter_;
};

}  // namespace irodori::audio::celt
