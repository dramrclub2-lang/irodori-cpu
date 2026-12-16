// Each packed weight panel is already in AMX's order: 16 outputs of four bytes (or two BF16s) per tile row.
// The input has one row per frame. The weight has one row per four input bytes, 32 outputs apart.

#include "avx512-products.h"

#include <array>
#include <system_error>
#include <type_traits>

namespace irodori {
int request_amx_tiles();
}

namespace irodori::avx512 {
namespace {

struct alignas(64) Config {
    uint8_t palette = 1, start = 0, reserved[14] = {};
    uint16_t columns[16] = {};
    uint8_t rows[16] = {};

    constexpr Config() = default;
    constexpr Config(int m, int bytes) {
        // 0..3 hold two by two sums, 4 and 5 the upper and lower inputs, 6 and 7 the left and right weights.
        for (int i : {0, 1, 2, 3, 6, 7}) columns[i] = 64;
        columns[4] = columns[5] = bytes;
        rows[0] = rows[1] = rows[4] = std::min(m, 16);
        rows[2] = rows[3] = rows[5] = m > 16 ? m - 16 : 16;
        rows[6] = rows[7] = bytes / 4;
    }
};

static_assert(sizeof(Config) == 64);

// GCC 11's _tile_loadconfig sees only the first pointer-sized word as input. Keep the whole configuration
// in constant storage so that it cannot drop the stores to the row and column counts.
constexpr auto configs = [] {
    std::array<std::array<Config, 33>, 5> table{};
    for (int i = 0; i < 5; i++) {
        for (int m = 1; m <= 32; m++) table[i][m] = Config(m, 64 >> i);
    }
    return table;
}();

template <bool Int8>
void product(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end) {
    constexpr int64_t cols = kCols;
    const Packed & w = *p.w;
    const int64_t bytes = row_bytes(w), ot = tiles(w.out);
    // A row always holds whole four-byte groups. A divisor of its width lets the last group
    // use the same configuration without reading past either panel.
    int shift = 0;
    while (bytes % (64 >> shift)) shift++;
    const int64_t step = 64 >> shift;
    const auto & shapes = configs[shift];
    int64_t configured = 0;
    alignas(64) std::conditional_t<Int8, int32_t, float> sums[32][cols];
    for (int64_t t = t_begin; t < t_end; t++) {
        const int64_t first = t * cols;
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            const int64_t begin = std::clamp(term.lo, r_begin, r_end);
            const int64_t end = std::clamp(term.hi, begin, r_end);
            if (j == 0) {
                const int64_t n = std::min(cols, w.out - first);
                for (int64_t r = r_begin; r < begin; r++) std::copy_n(p.bias + first, n, p.y + (r - p.y_from) * p.y_stride + first);
                for (int64_t r = end; r < r_end; r++) std::copy_n(p.bias + first, n, p.y + (r - p.y_from) * p.y_stride + first);
            }
            const int64_t at = (term.tap * ot + t) * cols;
            const auto * panel = static_cast<const uint8_t *>(w.values) + at * bytes;
            for (int64_t r = begin; r < end; r += 32) {
                const int64_t m = std::min<int64_t>(32, end - r);
                if (m != configured) {
                    _tile_loadconfig(&shapes[m]);
                    configured = m;
                }
                const int64_t src = r + term.offset;
                const auto * input = static_cast<const uint8_t *>(term.x) + src * bytes;
                _tile_zero(0);
                _tile_zero(1);
                if (m > 16) {
                    _tile_zero(2);
                    _tile_zero(3);
                }
                for (int64_t k = 0; k < bytes; k += step) {
                    const auto * wk = panel + k * cols;
                    _tile_loadd(4, input + k, bytes);
                    _tile_loadd(6, wk, cols * 4);
                    _tile_loadd(7, wk + 64, cols * 4);
                    if constexpr (Int8) {
                        _tile_dpbusd(0, 4, 6);
                        _tile_dpbusd(1, 4, 7);
                    } else {
                        _tile_dpbf16ps(0, 4, 6);
                        _tile_dpbf16ps(1, 4, 7);
                    }
                    if (m > 16) {
                        _tile_loadd(5, input + k + 16 * bytes, bytes);
                        if constexpr (Int8) {
                            _tile_dpbusd(2, 5, 6);
                            _tile_dpbusd(3, 5, 7);
                        } else {
                            _tile_dpbf16ps(2, 5, 6);
                            _tile_dpbf16ps(3, 5, 7);
                        }
                    }
                }
                _tile_stored(0, &sums[0][0], cols * 4);
                _tile_stored(1, &sums[0][16], cols * 4);
                if (m > 16) {
                    _tile_stored(2, &sums[16][0], cols * 4);
                    _tile_stored(3, &sums[16][16], cols * 4);
                }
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
    if (configured) _tile_release();
}

}  // namespace

void run_amx(const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end, const void * zeros,
             const float * zero_scale) {
    const bool int8 = p.w->format == Format::Int8;
    // A single channel has no panel to share. Keep conv_out's dense AVX-512 reduction.
    if (p.w->out == 1) {
        return (int8 ? run_vnni : run_bf16)(p, r_begin, r_end, t_begin, t_end, zeros, zero_scale);
    }
    // The pool can grow after selection, as it does in codec-check on a machine with fewer than three CPUs.
    if (int e = request_amx_tiles()) throw std::system_error(e, std::generic_category(), "ARCH_REQ_XCOMP_PERM for AMX tile data");
    if (int8) product<true>(p, r_begin, r_end, t_begin, t_end);
    else product<false>(p, r_begin, r_end, t_begin, t_end);
}

}  // namespace irodori::avx512
