// The codec's upsampling by F(3, 2) (upsample.h) on the AVX-512 sets' products.

#include "avx512-products.h"
#include "upsample.h"

namespace irodori {
namespace avx512 {

namespace {

thread_local Scratch<float> t_up_rows, t_up_frames, t_up_sums;

struct Upsampler {
    using Products = avx512::Products;

    Upsampler(const Products & products, const Packed & w, int64_t n)
        : products_(products), in_(w.in), n_(n), rounds_(rounds_input(w)), bytes_(row_bytes(w)),
          rows_(t_up_rows.get((rounds_ ? upsample::kProducts : upsample::kProducts * n) * w.in)),
          input_(rounds_ ? Input(w, upsample::kProducts * n, 0) : Input(w, rows_, 0)), w_(w), zeros_((size_t) bytes_, 0) {}

    static int64_t cols(const Products & products, const Packed & w) { return w.format == Format::Int8 ? products.int8_cols : kCols; }
    float * frames(int64_t n) { return t_up_frames.get(n); }
    float * sums(int64_t n) { return t_up_sums.get(n); }
    float * at(int m, int64_t i) { return rows_ + (rounds_ ? m : m * n_ + i) * in_; }
    void put(int m, int64_t i) {
        if (rounds_) input_.round(w_, m * n_ + i, at(m, i));
    }
    void snake(const float * x, float * y, int64_t c, const Snake & s) { avx512::snake(x, y, 1, c, s.alpha, s.inv_alpha); }
    void product(int m, const Packed & w, const float * bias, int64_t tile, float * y) {
        const void * x = static_cast<const uint8_t *>(input_.x) + m * n_ * bytes_;
        const int64_t stride = cols(products_, w);
        const Product p{y - tile * stride, stride, n_, &w, bias, input_.scales ? input_.scales + m * n_ : nullptr, {{x, 0, 0, n_, 0}}, 1};
        const float zero_scale = 0.0f;
        products_.run_rows(p, 0, n_, tile, tile + 1, zeros_.data(), &zero_scale);
    }

private:
    const Products & products_;
    const int64_t in_, n_;
    const bool rounds_;
    const int64_t bytes_;
    float * rows_;  // the products' input, or the four rows being rounded for it
    const Input input_;
    const Packed & w_;
    const std::vector<uint8_t> zeros_;
};

}  // namespace

void Products::upsample(const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y) const {
    upsample::run<Upsampler>(x, t, pre, w, bias, y, *this);
}

void release_upsample_scratch() {
    t_up_rows = {};
    t_up_frames = {};
    t_up_sums = {};
}

}  // namespace avx512
}  // namespace irodori
