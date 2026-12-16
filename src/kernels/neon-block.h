#pragma once

// What a set's tiles are given: raw pointers alone. An ISA's own file includes nothing but this and the compiler's
// headers, since an inline function of the standard library compiled there could be the copy the linker keeps, and a CPU
// without the ISA would then run its instructions in code that has nothing to do with the kernels.

#include <cstdint>

namespace irodori::neon {

/**
 * A weight's panels: [tap][panel][ceil(in / group)][cols][group], `cols` output channels side by side, each with the
 * `group` inputs that one instruction sums. The rows of a tile, to which a run's rows are cut.
 */
struct Layout {
    int64_t rows, cols, group;
};

/** The most rows a Block holds, a multiple of every set's tile. */
constexpr int64_t kChunk = 96;
constexpr int kTerms = 8;

/**
 * y[r * y_stride + c] = bias[c] + the sum over terms of input row x[term][r] times the term's weight, for r < rows and
 * c < cols. int8 adds each term's integer sum times the weight's and the row's scale, term after term, as the plain
 * kernels do.
 */
struct Block {
    const void * const * x[kTerms];  // a row's values in the format's form, zeros for a row beyond the input
    const void * packed[kTerms];     // the same rows packed by the set's pack_*, where it has one
    const float * x_scales[kTerms];  // int8: a scale for each row
    const void * w[kTerms];          // the term's first panel
    const float * w_scales[kTerms];  // int8: a scale for each channel, whole panels
    int terms;
    int64_t rows, cols, in;
    const float * bias;  // whole panels
    float * y;
    int64_t y_stride;
};

/** One Q8_0 block of 32 inputs across a panel of 16 channels, so that adjacent channels load together. */
struct Q8Panel {
    uint16_t d[16];
    int8_t q[32][16];
};
static_assert(sizeof(Q8Panel) == 544, "a Q8Panel has no padding");

}  // namespace irodori::neon
