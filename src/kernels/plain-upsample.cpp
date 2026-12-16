// The plain kernels' upsampling (upsample.h), each product a plain linear layer, the reference for the other sets'.

#include "upsample.h"

namespace irodori::upsample {

namespace {

struct Plain {
    using Products = Kernels;

    Plain(const Products & k, const Packed & w, int64_t n) : k_(k), in_(w.in), n_(n), rows_((size_t) (kProducts * n * w.in)) {}

    static int64_t cols(const Products &, const Packed & w) { return w.out; }
    float * frames(int64_t n) {
        frames_.resize((size_t) n);
        return frames_.data();
    }
    float * sums(int64_t n) {
        sums_.resize((size_t) n);
        return sums_.data();
    }
    float * at(int m, int64_t i) { return &rows_[(size_t) ((m * n_ + i) * in_)]; }
    void put(int, int64_t) {}
    void snake(const float * x, float * y, int64_t c, const Snake & s) { k_.snake(x, y, 1, c, s.alpha, s.inv_alpha); }
    void product(int m, const Packed & w, const float * bias, int64_t, float * y) { k_.conv1d(at(m, 0), n_, w, bias, 1, y); }

private:
    const Products & k_;
    int64_t in_, n_;
    std::vector<float> rows_, frames_, sums_;
};

}  // namespace

void plain(const float * x, int64_t t, const Snake * pre, const Packed * w, const float * bias, float * y) {
    run<Plain>(x, t, pre, w, bias, y, plain_kernels());
}

}  // namespace irodori::upsample
