// Each packed weight panel is already in AMX's order: 16 outputs of four bytes (or two BF16s) per tile row.
// The input has one row per frame. The weight has one row per four input bytes, 48 or 32 outputs apart.

#include "avx512-products.h"

#include <array>

namespace irodori::avx512 {
namespace {

struct alignas(64) Config {
    uint8_t palette = 1, start = 0, reserved[14] = {};
    uint16_t columns[16] = {};
    uint8_t rows[16] = {};

    constexpr Config() = default;
    constexpr Config(int m, int bytes) {
        for (int i = 0; i < 7; i++) {
            columns[i] = i == 3 ? bytes : 64;
            rows[i] = i < 4 ? m : bytes / 4;
        }
    }
};

static_assert(sizeof(Config) == 64);

// GCC 11's _tile_loadconfig sees only the first pointer-sized word as input. Keep the whole configuration
// in constant storage so that it cannot drop the stores to the row and column counts.
constexpr auto configs = [] {
    std::array<std::array<Config, 17>, 17> table{};
    for (int k = 1; k <= 16; k++) {
        for (int m = 1; m <= 16; m++) table[k][m] = Config(m, 4 * k);
    }
    return table;
}();

template <bool Int8>
void product(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end) {
    constexpr int64_t cols = Int8 ? kCols8 : kCols;
    const Packed & w = *p.w;
    const int64_t bytes = row_bytes(w), tiles = output_tiles(w);
    int64_t step = 64;
    while (bytes % step) step /= 2;
    const auto & shapes = configs[step / 4];
    int64_t configured = 0;
    alignas(64) std::conditional_t<Int8, int32_t, float> sums[16][cols];
    for (int64_t t = t_begin; t < t_end; t++) {
        const int64_t first = t * cols;
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            const int64_t begin = std::clamp(term.lo, r_begin, r_end);
            const int64_t end = std::clamp(term.hi, begin, r_end);
            if (!j) {
                const int64_t n = std::min(cols, w.out - first);
                for (int64_t r = r_begin; r < begin; r++) std::copy_n(p.bias + first, n, p.y + (r - p.y_from) * p.y_stride + first);
                for (int64_t r = end; r < r_end; r++) std::copy_n(p.bias + first, n, p.y + (r - p.y_from) * p.y_stride + first);
            }
            const int64_t at = (term.tap * tiles + t) * cols;
            const auto * panel = static_cast<const uint8_t *>(w.values) + at * bytes;
            for (int64_t r = begin; r < end; r += 16) {
                const int64_t m = std::min<int64_t>(16, end - r);
                if (m != configured) {
                    _tile_loadconfig(&shapes[m]);
                    configured = m;
                }
                const int64_t src = r + term.offset;
                const auto * input = static_cast<const uint8_t *>(term.x) + src * bytes;
                _tile_zero(0);
                _tile_zero(1);
                if constexpr (Int8) _tile_zero(2);
                for (int64_t k = 0; k < bytes; k += step) {
                    const auto * wk = panel + k * cols;
                    _tile_loadd(3, input + k, bytes);
                    _tile_loadd(4, wk, cols * 4);
                    _tile_loadd(5, wk + 64, cols * 4);
                    if constexpr (Int8) {
                        _tile_loadd(6, wk + 128, cols * 4);
                        _tile_dpbusd(0, 3, 4);
                        _tile_dpbusd(1, 3, 5);
                        _tile_dpbusd(2, 3, 6);
                    } else {
                        _tile_dpbf16ps(0, 3, 4);
                        _tile_dpbf16ps(1, 3, 5);
                    }
                }
                _tile_stored(0, &sums[0][0], cols * 4);
                _tile_stored(1, &sums[0][16], cols * 4);
                if constexpr (Int8) _tile_stored(2, &sums[0][32], cols * 4);
                for (int64_t i = 0; i < m; i++) {
                    float * y = p.y + (r + i - p.y_from) * p.y_stride + first;
                    const float * base = j ? y : p.bias + first;
                    for (int64_t c = 0; c < cols && first + c < w.out; c += 16) {
                        const __mmask16 mask = lanes(w.out - first - c);
                        const __m512 bias = _mm512_maskz_loadu_ps(mask, base + c);
                        __m512 v;
                        if constexpr (Int8) {
                            const __m512i s = _mm512_add_epi32(_mm512_load_si512(sums[i] + c), _mm512_loadu_si512(w.sums.data() + at + c));
                            const __m512 scale = _mm512_mul_ps(_mm512_loadu_ps(w.scales.data() + at + c), _mm512_set1_ps(p.x_scales[src + i]));
                            v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), scale, bias);
                        } else {
                            v = _mm512_add_ps(_mm512_load_ps(sums[i] + c), bias);
                        }
                        _mm512_mask_storeu_ps(y + c, mask, v);
                    }
                }
            }
        }
    }
    _tile_release();
}

}  // namespace

void run_amx(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
             const float * zero_scale) {
    const bool int8 = p.w->format == Format::Int8;
    // A single channel has no panel to share. Keep conv_out's dense AVX-512 reduction.
    if (p.w->out == 1 && p.y_stride == 1) {
        return (int8 ? run_vnni : run_bf16)(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
    }
    if (int8) product<true>(p, r_begin, r_end, t_begin, t_end);
    else product<false>(p, r_begin, r_end, t_begin, t_end);
}

}  // namespace irodori::avx512
