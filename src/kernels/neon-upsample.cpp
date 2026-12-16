// The codec's upsampling by F(3, 2) (upsample.h) on the ARM sets' products.

#include "neon-products.h"
#include "upsample.h"

namespace irodori::neon {

namespace {

thread_local Scratch<float> t_up_rows, t_up_frames, t_up_sums;

struct Upsampler {
    using Products = Isa;

    Upsampler(const Isa & isa, const Packed & w, int64_t n)
        : isa_(isa), in_(w.in), n_(n), rounds_(rounds_input(w)),
          rows_(t_up_rows.get((rounds_ ? upsample::kProducts : upsample::kProducts * n) * w.in)),
          input_(rounds_ ? Input(isa, w, upsample::kProducts * n, 0) : Input(isa, w, rows_, 0)) {}

    static int64_t cols(const Isa & isa, const Packed & w) { return layout(isa, w.format).cols; }
    float * frames(int64_t n) { return t_up_frames.get(n); }
    float * sums(int64_t n) { return t_up_sums.get(n); }
    float * at(int m, int64_t i) { return rows_ + (rounds_ ? m : m * n_ + i) * in_; }
    void put(int m, int64_t i) {
        if (rounds_) round_row(input_.form, in_, at(m, i), input_.row(m * n_ + i), input_.scale(m * n_ + i));
    }
    void snake(const float * x, float * y, int64_t c, const Snake & s) { neon::snake(x, y, 1, c, s.alpha, s.inv_alpha); }
    void product(int m, const Packed & w, const float * bias, int64_t tile, float * y) {
        const int64_t stride = cols(isa_, w);
        const Product p{y - tile * stride, stride, n_, &w, bias, input_.scale(m * n_), {{input_.x + m * n_ * input_.bytes, 0, 0, n_, 0}}, 1};
        run_rows(isa_, p, 0, n_, tile, tile + 1);
    }

private:
    const Isa & isa_;
    const int64_t in_, n_;
    const bool rounds_;
    float * rows_;  // the products' input, or the four rows being rounded for it
    const Input input_;
};

}  // namespace

void upsample(const Isa & isa, const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y) {
    irodori::upsample::run<Upsampler>(x, t, pre, w, bias, y, isa);
}

void release_upsample_scratch() {
    t_up_rows = {};
    t_up_frames = {};
    t_up_sums = {};
}

}  // namespace irodori::neon
