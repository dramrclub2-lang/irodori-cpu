#pragma once

// What the ARM sets' files share: a set's tiles (Isa), a product's terms, its input in the form the tiles read, the
// thread's scratch, and the kernels built on them, which take the set they run for.

#include <algorithm>
#include <memory>
#include <vector>

#include "neon-block.h"
#include "neon.h"
#include "parallel.h"

namespace irodori::neon {

/** A set's matrix products: how each format's weights lie, the form of its input, and the tiles. */
struct Isa {
    const char * name;
    Layout f32, bf16, int8;  // f32's also F16's; Q8_0's panels are the same for every set (Q8Panel)
    Form bf16_form;
    void (*run_f32)(const Block &);
    void (*run_f16)(const Block &);
    void (*run_bf16)(const Block &);
    void (*run_int8)(const Block &);
    void (*run_q8)(const Block &);
    // A Block's rows of one term, `in` inputs each, laid out as the tiles read them, or null where they read them as
    // they are: [tile][ceil(in / group)][rows][group].
    void (*pack_f32)(const void * const * x, int64_t rows, int64_t in, void * out);
    void (*pack_bf16)(const void * const * x, int64_t rows, int64_t in, void * out);
    void (*pack_int8)(const void * const * x, int64_t rows, int64_t in, void * out);
    /** Each of n rows' integer dot product with w, over a multiple of 32 values. */
    void (*dot_int8)(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);
};

inline const Layout & layout(const Isa & isa, Format f) { return f == Format::Int8 ? isa.int8 : f == Format::BF16 ? isa.bf16 : isa.f32; }
inline Form form(const Isa & isa, Format f) { return f == Format::Int8 ? Form::Int8 : f == Format::BF16 ? isa.bf16_form : Form::F32; }
inline int64_t element_bytes(Format f) { return f == Format::F32 ? 4 : f == Format::Int8 ? 1 : 2; }
inline int64_t panels(int64_t out, const Layout & l) { return (out + l.cols - 1) / l.cols; }
inline int64_t grouped(int64_t in, const Layout & l) { return (in + l.group - 1) / l.group * l.group; }
inline bool rounds_input(const Packed & w) { return w.format == Format::BF16 || w.format == Format::Int8; }
/** A single output channel lies as its own row of inputs, [tap][in], which run_dense() reads. */
inline bool dense(const Packed & w) { return w.out == 1; }

/** Q8_0's panels have 16 channels in every set; its rows are float32, packed where a set packs those. */
constexpr int64_t kQ8Cols = 16;
void run_neon_q8(const Block & b);

/** One input of a product: output row r reads input row r + offset when lo <= r < hi, and zeros otherwise. */
struct Term {
    const uint8_t * x;  // the input's rows in the format's form
    int64_t offset, lo, hi;
    int64_t tap;
};

/** y[r * y_stride + o] = bias[o] + sum over terms of x[r + offset] times the tap's weight, for r < rows. */
struct Product {
    float * y;
    int64_t y_stride, rows;
    const Packed * w;
    const float * bias;
    const float * x_scales;  // int8: each input row's scale
    Term terms[kTerms];
    int n_terms;
    int64_t y_from = 0;  // the row y begins at
};

/** Storage kept for the thread and grown as needed, left uninitialized. */
template <typename T> class Scratch {
public:
    T * get(int64_t n) {
        if (n > size_) {
            data_ = allocate_pages<T>((size_t) n);
            size_ = n;
        }
        return data_.get();
    }

private:
    Pages<T> data_;
    int64_t size_ = 0;
};

/**
 * The input of a product in the weight's form: float32 as given, or each row rounded; with `pre` of the snake of x, with
 * `mod` of its norm and modulation, taken a row at a time as it is rounded.
 */
struct Input {
    uint8_t * rows = nullptr;
    float * scales = nullptr;
    const uint8_t * x = nullptr;
    Form form = Form::F32;
    int64_t bytes = 0;  // a row's

    /** Room for t rows of a rounding product's input in the thread's scratch `set`, each filled by its row's rounding. */
    Input(const Isa & isa, const Packed & w, int64_t t, int set);
    Input(const Isa & isa, const Packed & w, const float * x_in, int64_t t, const Snake * pre = nullptr, const RmsModulate * mod = nullptr);

    void * row(int64_t r) const { return rows + r * bytes; }
    float * scale(int64_t r) const { return scales ? scales + r : nullptr; }
};

/** p's output columns of panels t_begin to t_end over rows r_begin to r_end. */
void run_rows(const Isa & isa, const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end);

/** A product with a single output channel, codec.dec.conv_out's (neon-codec.cpp). */
void run_dense(const Isa & isa, const Product & p, int64_t r_begin, int64_t r_end);

/** The products, shared out to the threads by rows and panels. */
void run(const Isa & isa, const std::vector<Product> & ps);

/** conv1d's product: output row r of tap j reads input row r + j d - (k - 1) d / 2, zero beyond the input. */
Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y);

void pack(const Isa & isa, const Source & w, Format format, Packed & p);
/** rows[o * stride + i] to panel[i * cols + o], units of 2, 4 or 8 bytes, for o < rows and i < n. */
void transpose_units(const void * src, int64_t stride, int64_t rows, int64_t n, int64_t cols, int64_t bytes, void * dst);
void conv1d(const Isa & isa, const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre);
void conv_transpose(const Isa & isa, const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y, const Snake * pre);
void linear_group(const Isa & isa, const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work);
float * residual_units(const Isa & isa, float * x, int64_t t, const ResidualUnit * us, int n, float * work);
void upsample(const Isa & isa, const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y);
/** A residual unit whose conv1 runs through the DFT, in place (neon-spectral.cpp). */
void spectral_unit(const Isa & isa, float * x, int64_t t, const ResidualUnit & u);
void conv1d_spectral(const Isa & isa, const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y);
/** The attention through the set's products, its keys and values as weights: f32, or bf16 with every operand rounded. */
void attention(const Isa & isa, Format format, const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads,
               int64_t head_dim, float scale, float * y);

void snake(const float * x, float * y, int64_t t, int64_t c, const float * alpha, const float * inv_alpha);
void swiglu(float * a, const float * b, int64_t n);
void sigmoid_gate(float * y, const float * g, int64_t n);
void tanh_op(float * x, int64_t n);
void rms_norm_modulate(const float * x, int64_t rows, int64_t dim, float eps, const float * shift, const float * scale, float * y);
void qk_norm_rope(float * q, float * k, int64_t rows, int64_t frames, int64_t heads, int64_t rope_heads, int64_t head_dim, float eps,
                  const float * q_weight, const float * k_weight, const float * rope);
void add_gated(float * x, const float * d, const float * gate, int64_t rows, int64_t dim);

void release_products_scratch();
void release_codec_scratch();
void release_upsample_scratch();
void release_spectral_scratch();
void release_attention_scratch();
void release_scratch();

/** The kernels of the set whose products are I's. */
template <const Isa & I> const Kernels & kernels_of() {
    static const Kernels k = [] {
        Kernels s{};
        s.name = I.name;
        s.pack = [](const Source & w, Format format, Packed & p) { pack(I, w, format, p); };
        s.conv1d = [](const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
            conv1d(I, x, t, w, bias, dilation, y, nullptr);
        };
        s.conv1d_spectral = [](const float * x, int64_t t, const Packed * bins, const float * bias, int64_t dilation, float * y) {
            conv1d_spectral(I, x, t, bins, bias, dilation, y);
        };
        s.linear_group = [](const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
            linear_group(I, x, t, outs, n, mod, work);
        };
        s.conv_transpose = [](const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y) {
            conv_transpose(I, x, t, w, bias, stride, y, nullptr);
        };
        s.snake = snake;
        s.snake_conv1d = [](const float * x, int64_t t, const Snake & a, float * work, const Packed & w, const float * bias,
                            int64_t dilation, float * y) {
            if (rounds_input(w)) return conv1d(I, x, t, w, bias, dilation, y, &a);
            snake(x, work, t, w.in, a.alpha, a.inv_alpha);
            conv1d(I, work, t, w, bias, dilation, y, nullptr);
        };
        s.snake_conv_transpose = [](const float * x, int64_t t, const Snake & a, float * work, const Packed & w, const float * bias,
                                    int64_t stride, float * y) {
            if (rounds_input(w)) return conv_transpose(I, x, t, w, bias, stride, y, &a);
            snake(x, work, t, w.in, a.alpha, a.inv_alpha);
            conv_transpose(I, work, t, w, bias, stride, y, nullptr);
        };
        s.upsample = [](const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y) {
            upsample(I, x, t, pre, w, bias, y);
        };
        s.residual_units = [](float * x, int64_t t, const ResidualUnit * us, int n, float * work) { return residual_units(I, x, t, us, n, work); };
        s.attention = [](const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim, float scale, float * y) {
            attention(I, Format::F32, q, n_q, segs, n_segs, heads, head_dim, scale, y);
        };
        s.attention_bf16 = [](const float * q, int64_t n_q, const KvSegment * segs, int n_segs, int64_t heads, int64_t head_dim,
                              float scale, float * y) { attention(I, Format::BF16, q, n_q, segs, n_segs, heads, head_dim, scale, y); };
        s.swiglu = swiglu;
        s.sigmoid_gate = sigmoid_gate;
        s.tanh = tanh_op;
        s.rms_norm_modulate = rms_norm_modulate;
        s.qk_norm_rope = qk_norm_rope;
        s.add_gated = add_gated;
        s.release_scratch = release_scratch;
        return s;
    }();
    return k;
}

}  // namespace irodori::neon
