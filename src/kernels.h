#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gguf.h"
#include "pages.h"

namespace irodori {

/**
 * What a part's matrix products multiply. f32: the file's weights as they are (F16 kept half, F32 the codec's), every
 * product summed in float32. bf16: weights and each product's input rounded to BF16, their products summed in float32.
 * int8: weights and each product's input as int8 with a float32 scale for each row (an output channel of a tap, a frame
 * of the input), each row's products summed as integers and converted once; a Q8_0 file's blocks are read as values and
 * rounded so. The norms and activations stay float32.
 */
enum class Precision { F32, BF16, Int8 };

const char * precision_name(Precision p);
Precision parse_precision(const std::string & name);

/**
 * What each part of a run multiplies, chosen once (--precision): the DiT's and the codec's matrix products, and the
 * DiT's attention (f32, or bf16: q, k, v and the softmax's weights rounded to BF16 for vdpbf16ps). The text, caption
 * and speaker encoders and the duration predictor, a few percent of the time, run f32.
 */
struct Precisions {
    Precision dit = Precision::F32;
    Precision codec = Precision::F32;
    Precision attention = Precision::F32;
};

/**
 * `P[,PART=P]...`: P for the DiT's and the codec's products, then each part named set apart (dit, codec, attention).
 * A part a precision does not fit, or one named twice, is refused.
 */
Precisions parse_precisions(const std::string & text);

/** The text parse_precisions reads back: the DiT's precision, then each part that differs from it. */
std::string precisions_name(const Precisions & p);

// Q8_0 keeps once-per-sentence Q8_0 linear weights compact (transposed blocks on AVX-512, in-place on plain) and
// dequantizes d * q directly in float32 on the fly.
enum class Format { F32, F16, BF16, Int8, Q8_0 };

/** The format the weight of a file's `type` is packed in at precision `p`; f32 keeps a Q8_0 weight in half precision. */
Format format_for(Precision p, DType type, const std::string & name);

/**
 * A weight as the file holds it (F32, F16 or Q8_0), ne = [in, out, k], so that tap j is a row-major [out, in] matrix,
 * as a convolution's weight is stored; a linear layer's has k = 1.
 */
struct Source {
    DType type;
    const void * data;
    int64_t in, out, k;
};

struct Packed {
    Format format = Format::F32;
    int64_t in = 0, out = 0, k = 0;
    const void * values = nullptr;  // into `store`, or into the file when the set reads it as it is
    Pages<uint8_t> store;
    std::vector<float> scales;    // int8: a scale per output channel and tap
    std::vector<int32_t> sums;    // int8, AVX-512's layout: -128 times the sum of each such row's values
};

/** The snake activation, x + sin^2(alpha x) inv_alpha, alpha and inv_alpha per channel. */
struct Snake {
    const float * alpha;
    const float * inv_alpha;
};

/** The codec's residual unit: x += conv2(snake2(conv1(snake1(x)))), conv2 a linear layer back to x's channels. */
struct ResidualUnit {
    Snake snake1;
    const Packed * conv1;
    const float * bias1;
    int64_t dilation;
    Snake snake2;
    const Packed * conv2;
    const float * bias2;
    const Packed * spectrum = nullptr;  // conv1's spectral::kBins bins (kernels/spectral.h) when it runs through the DFT
};

/** One output of a group of linear layers sharing the same input rows. */
struct LinearOut {
    const Packed * w;
    const float * bias;
    float * y;
};

/** Per-row RMSNorm followed by AdaLN modulation: (x[r, i] * inv_rms(x[r])) * (scale[i] + 1) + shift[i]. */
struct RmsModulate {
    float eps;
    const float * shift;
    const float * scale;
};

/** One contiguous range of keys and values for attention, each entry scaled by `scale` (1.0f for unscaled). */
struct KvSegment {
    const float * k;
    const float * v;
    int64_t len;
    float scale;
};

/*
 * Activations are time-major: a [T, C] array holds frame t's C channels at x + t * C.
 */
struct Kernels {
    const char * name;
    Precision precision = Precision::F32;

    void (*pack)(const Source & w, Format format, Packed & p);

    /** y[T, out] = conv1d(x[T, in]) + bias, width k, dilation d, zero padding (k - 1) d / 2 on each side; k = 1 is a linear layer. */
    void (*conv1d)(const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);

    /** conv1d of width 7 from C channels to C, its taps' DFT packed in spectral::kBins bins (kernels/spectral.h). */
    void (*conv1d_spectral)(const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y);

    /**
     * y_i[T, out_i] = x[T, in] W_i^T + bias_i for i < n, sharing one input rounding pass and one parallel dispatch.
     * When `mod` is non-null, RMSNorm + modulation is applied first: in float32 into `work` [T, in] (if provided),
     * or fused into the input rounding pass at BF16/int8 (leaving `work` untouched).
     */
    void (*linear_group)(const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work);

    /** y[T * s, out] = the transposed convolution of x[T, in] of width 2s, stride s and padding s / 2, plus bias. */
    void (*conv_transpose)(const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y);

    /** y[T, C] = x + sin^2(alpha x) inv_alpha, alpha and inv_alpha per channel; y may be x. */
    void (*snake)(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);

    /**
     * conv1d and conv_transpose of the snake of x. Where a product multiplies float32, the snake is written to work
     * [T, in] first, which may be x itself; where it rounds its input, the snake is taken as it rounds, and work and x
     * are left as they are.
     */
    void (*snake_conv1d)(const float * x, int64_t t, const Snake & s, float * work, const Packed & w, const float * bias,
                         int64_t dilation, float * y);
    void (*snake_conv_transpose)(const float * x, int64_t t, const Snake & s, float * work, const Packed & w,
                                 const float * bias, int64_t stride, float * y);

    /**
     * snake_conv_transpose, or without `s` conv_transpose, by Toom-Cook's F(3, 2) (kernels/upsample.h): w the four
     * products its taps make, w->out = stride * out, and bias that of each of a stride's frames, [stride * out]. Null
     * where a set's products cost less than the sums they would spare.
     */
    void (*upsample)(const float * x, int64_t t, const Snake * s, const Packed * w, const float * bias, float * y);

    /**
     * n residual units on x[T, C], with the same values as their snake_conv1d's and sums, or with a spectrum their
     * snake's, conv1d_spectral's, snake_conv1d's and sums. The two buffers are distinct. Returns the one holding the
     * result, x or work.
     */
    float * (*residual_units)(float * x, int64_t t, const ResidualUnit * units, int n, float * work);

    /**
     * y[n_q, heads * head_dim] = softmax(scale q k^T) v for each head, over q[n_q, heads * head_dim] and the
     * concatenation of `n_segs` key/value segments (each scaled by its `scale`), with no mask.
     */
    void (*attention)(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads,
                      int64_t head_dim, float scale, float * y);

    void (*swiglu)(float * a, const float * b, int64_t n);

    void (*sigmoid_gate)(float * y, const float * g, int64_t n);

    /** x[i] = tanh(x[i]), for i < n. */
    void (*tanh)(float * x, int64_t n);

    /** y[r, i] = (x[r, i] * inv_rms(x[r])) * (scale[i] + 1) + shift[i], for r < rows, i < dim. */
    void (*rms_norm_modulate)(const float * x, int64_t rows, int64_t dim, float eps, const float * shift,
                              const float * scale, float * y);

    /**
     * Per-head RMSNorm, channel weight, and neighbouring-pair RoPE on the first `rope_heads` heads of q (and k if
     * non-null), with frame index r % frames and interleaved cos/sin pairs rope[(r % frames) * head_dim].
     */
    void (*qk_norm_rope)(float * q, float * k, int64_t rows, int64_t frames, int64_t heads, int64_t rope_heads,
                         int64_t head_dim, float eps, const float * q_weight, const float * k_weight,
                         const float * rope);

    /** x[r, i] += d[r, i] * gate[i], for r < rows, i < dim. */
    void (*add_gated)(float * x, const float * d, const float * gate, int64_t rows, int64_t dim);

    /** Frees the calling thread's scratch buffers; invoke on every active thread via parallel_each. */
    void (*release_scratch)() = nullptr;

    /** attention with q, k, v and the softmax's weights rounded to BF16 for vdpbf16ps. */
    void (*attention_bf16)(const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads,
                           int64_t head_dim, float scale, float * y) = nullptr;

    /** Which of attention and attention_bf16 the DiT runs (kernels_at()). */
    Precision attention_precision = Precision::F32;
};

const Kernels & plain_kernels();

/** Whether a CPU runs a set: every part, not its base instructions, or its base but not what a part needs. */
enum class Fit { Runs, LacksSet, LacksPart };

/** A set of kernels this build has, for one ISA's instructions. */
struct KernelSet {
    const char * name;
    /** How this CPU fits the set at `p`; `note` says what it has that the set uses, or what it lacks. */
    Fit (*fit)(const Precisions & p, std::string & note);
    const Kernels & (*kernels)();
};

/** Every set this build has, the fastest first; the plain one, which runs anywhere, last. */
const std::vector<KernelSet> & kernel_sets();

/**
 * The fastest set this CPU runs every part of `p` on, or the one IRODORI_KERNELS names; `why` says which and why. A CPU
 * that has a set's base instructions but not what a part needs (AVX512_BF16, AVX512_VNNI) runs the next set that has
 * it, and `why` names what the faster one lacks; it is refused rather than run on the plain kernels. Its products run
 * at the DiT's precision; kernels_at() gives each part its own.
 */
Kernels select_kernels(const Precisions & p, const char ** why = nullptr);

/** The set for one part: its products at `products`, and the DiT's attention at `attention`. */
Kernels kernels_at(const Kernels & set, Precision products, Precision attention = Precision::F32);

/** What IRODORI_PRECISION names, in the form --precision takes; f32 when unset. */
Precisions precisions_from_env();

/** The set the checks run, select_kernels()'s, at the DiT's precision and attention IRODORI_PRECISION names. */
Kernels kernels_from_env(const char ** why = nullptr);

void set_threads(int n);
int threads();

/** How threads() was set: --threads, or what default_threads() found (src/cores.h). */
std::string threads_reason();

}  // namespace irodori
