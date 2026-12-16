#pragma once

#include "opus-range.h"

#include <array>

namespace irodori::audio::celt {

constexpr int frame = 960, overlap = 120, bands = 21;
constexpr float preemphasis = 27853.0f / 32768;
// RFC 6716, Table 55. A 20 ms band contains eight times the bins at 2.5 ms.
constexpr int edge[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100};
constexpr int width(int i) { return edge[i + 1] - edge[i]; }
constexpr int log_width[] = {0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 21, 21, 24, 29, 34, 36};

using Spectrum = std::array<float, frame>;
using Energies = std::array<float, bands>;
using Bits = std::array<int, bands>;

struct Allocation {
    // Fine energies use whole raw bits. The shapes and balance use eighths.
    Bits fine{}, shape{}, priority{};
    int coded = bands, balance = 0;
};

double power(const float * x, int n);
bool transient(const float * x);
Spectrum mdct(const float * x, bool short_blocks);
Energies log_energy(const Spectrum & spectrum);
void coarse(Range & range, const Energies & target, Energies & history, bool intra);
Allocation allocate(Range & range, bool short_blocks, const Spectrum & spectrum);
void fine(Range & range, const Allocation & allocation, const Energies & target, Energies & history);
void refine(Range & range, const Allocation & allocation, const Energies & target, Energies & history);
void shapes(Range & range, const Allocation & allocation, const Spectrum & spectrum, bool short_blocks);

}  // namespace irodori::audio::celt
