#pragma once

// The codec's residual convolutions of width 7 through 32-point real DFTs, which every set shares: each phase of the
// dilation is cut into blocks of 32 frames that overlap by 6 and give 26 outputs, a block's DFT is multiplied by the
// taps' DFT, one product a bin, and transformed back. A block of 26 outputs of C channels then takes C^2 (2 + 15 * 4)
// multiply-adds where the taps take 26 * 7 C^2: 2.9 times fewer. One core of the development machine ran a convolution
// of 192 channels at int8 this way 1.9 to 2.0 times as fast, its error 0.5 dB above the direct one's (2026-12-16).
//
// The transforms are written once for a vector of lanes (Ops), so that the plain kernels compute what the AVX-512 ones
// do lane by lane, to the bit.

#include <cmath>
#include <cstdint>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "numeric.h"

#if defined(__clang__)
#define SPECTRAL_UNROLL _Pragma("unroll")
#else
#define SPECTRAL_UNROLL _Pragma("GCC unroll 16")
#endif
// Clang on ARM otherwise calls a transform's stages with every value in memory: 59 ns for four channels on an Apple M5
// where the whole inline takes 26 (2026-12-16). GCC on x86 decides for itself, as the AVX-512 set was measured.
#if defined(__aarch64__)
#define SPECTRAL_INLINE __attribute__((always_inline)) inline
#else
#define SPECTRAL_INLINE
#endif

namespace irodori::spectral {

constexpr int kSize = 32;
constexpr int kWidth = 7;
constexpr int kReach = (kWidth - 1) / 2;
constexpr int kStep = kSize - kWidth + 1;  // outputs a block
constexpr int kHalf = kSize / 2;
constexpr int kBins = kHalf + 1;  // 0 and kHalf real, the others complex

inline bool is_real(int bin) { return bin == 0 || bin == kHalf; }

/** Whether every set's transforms take C channels: whole vectors of 8, and one of AVX-512's 16 at least. */
inline bool takes(int64_t c) { return c >= 16 && c % 8 == 0; }

struct Twiddles {
    float wr[kHalf], wi[kHalf];  // e^{-2 pi i k / 32}
    float qr[kHalf], qi[kHalf];  // e^{-2 pi i k / 16}
};

inline const Twiddles & twiddles() {
    static const Twiddles t = [] {
        Twiddles w;
        for (int k = 0; k < kHalf; k++) {
            w.wr[k] = (float) std::cos(-2 * M_PI * k / kSize);
            w.wi[k] = (float) std::sin(-2 * M_PI * k / kSize);
            w.qr[k] = (float) std::cos(-2 * M_PI * k / kHalf);
            w.qi[k] = (float) std::sin(-2 * M_PI * k / kHalf);
        }
        return w;
    }();
    return t;
}

constexpr int bit_reversed(int k) { return ((k & 1) << 3) | ((k & 2) << 1) | ((k & 4) >> 1) | ((k & 8) >> 3); }

/**
 * The transforms on O::V, a value or a vector of lanes, with O's add, sub, mul, fmadd (a b + c, rounded once), fmsub
 * (a b - c) and neg (the sign flipped).
 */
template <class O> struct Fft {
    using V = typename O::V;

    template <int Len, bool Inverse> SPECTRAL_INLINE static void stages(V * re, V * im, const Twiddles & t) {
        if constexpr (Len <= kHalf) {
            SPECTRAL_UNROLL for (int i = 0; i < kHalf; i += Len) {
                SPECTRAL_UNROLL for (int j = 0; j < Len / 2; j++) {
                    const int k = j * (kHalf / Len);
                    const V br = re[i + j + Len / 2], bi = im[i + j + Len / 2];
                    V vr, vi;
                    if (k == 0) {
                        vr = br;
                        vi = bi;
                    } else if (k == kHalf / 4) {  // -i, or i backwards
                        vr = Inverse ? O::neg(bi) : bi;
                        vi = Inverse ? br : O::neg(br);
                    } else {
                        const V wr = O::set(t.qr[k]), wi = O::set(Inverse ? -t.qi[k] : t.qi[k]);
                        vr = O::fmsub(br, wr, O::mul(bi, wi));
                        vi = O::fmadd(br, wi, O::mul(bi, wr));
                    }
                    const V ar = re[i + j], ai = im[i + j];
                    re[i + j] = O::add(ar, vr);
                    im[i + j] = O::add(ai, vi);
                    re[i + j + Len / 2] = O::sub(ar, vr);
                    im[i + j + Len / 2] = O::sub(ai, vi);
                }
            }
            stages<Len * 2, Inverse>(re, im, t);
        }
    }

    // The 16-point complex DFT in place, unnormalized; backwards with Inverse.
    template <bool Inverse> SPECTRAL_INLINE static void complex16(V * re, V * im, const Twiddles & t) {
        SPECTRAL_UNROLL for (int k = 0; k < kHalf; k++) {
            const int r = bit_reversed(k);
            if (r > k) {
                const V a = re[k], b = im[k];
                re[k] = re[r];
                im[k] = im[r];
                re[r] = a;
                im[r] = b;
            }
        }
        stages<2, Inverse>(re, im, t);
    }

    /** u[0..32) to the DFT's bins 0..16 (ur, ui); bins 1 to 15 come out twice their value, ui[0] and ui[16] unset. */
    SPECTRAL_INLINE static void forward(const V * u, V * ur, V * ui) {
        const Twiddles & t = twiddles();
        V zr[kHalf], zi[kHalf];
        SPECTRAL_UNROLL for (int n = 0; n < kHalf; n++) {
            zr[n] = u[2 * n];
            zi[n] = u[2 * n + 1];
        }
        complex16<false>(zr, zi, t);
        ur[0] = O::add(zr[0], zi[0]);
        ur[kHalf] = O::sub(zr[0], zi[0]);
        SPECTRAL_UNROLL for (int k = 1; k <= kHalf / 2; k++) {
            // The DFTs of the even and odd samples, E and O, from Z and Z's mirror: 2E = Z + conj Z', 2O = -i (Z - conj Z').
            const V ar = zr[k], ai = zi[k], br = zr[kHalf - k], bi = zi[kHalf - k];
            const V er = O::add(ar, br), ei = O::sub(ai, bi);
            const V odr = O::add(ai, bi), odi = O::sub(br, ar);
            if (k == kHalf / 2) {  // e^{-2 pi i k / 32} = -i
                ur[k] = O::add(er, odi);
                ui[k] = O::sub(ei, odr);
            } else {
                const V wr = O::set(t.wr[k]), wi = O::set(t.wi[k]);
                // At kHalf - k, the twiddle is -conj(w) and E and O are conjugated. One rotation gives both bins.
                const V vr = O::fmsub(odr, wr, O::mul(odi, wi));
                const V vi = O::fmadd(odr, wi, O::mul(odi, wr));
                ur[k] = O::add(er, vr);
                ui[k] = O::add(ei, vi);
                ur[kHalf - k] = O::sub(er, vr);
                ui[kHalf - k] = O::sub(vi, ei);
            }
        }
    }

    /** Bins 0..16 of a real signal (yi[0] and yi[16] unread) to 32 times the signal, y[0..32). */
    SPECTRAL_INLINE static void inverse(const V * yr, const V * yi, V * y) {
        const Twiddles & t = twiddles();
        V zr[kHalf], zi[kHalf];
        zr[0] = O::add(yr[0], yr[kHalf]);
        zi[0] = O::sub(yr[0], yr[kHalf]);
        SPECTRAL_UNROLL for (int k = 1; k <= kHalf / 2; k++) {
            const V ar = yr[k], ai = yi[k], br = yr[kHalf - k], bi = yi[kHalf - k];
            const V er = O::add(ar, br), ei = O::sub(ai, bi);
            const V dr = O::sub(ar, br), di = O::add(ai, bi);
            V odr, odi;  // (Y - conj Y') e^{+2 pi i k / 32}
            if (k == kHalf / 2) {
                odr = O::neg(di);
                odi = dr;
            } else {
                const V wr = O::set(t.wr[k]), wi = O::set(-t.wi[k]);
                odr = O::fmsub(dr, wr, O::mul(di, wi));
                odi = O::fmadd(dr, wi, O::mul(di, wr));
                zr[kHalf - k] = O::add(er, odi);
                zi[kHalf - k] = O::sub(odr, ei);
            }
            zr[k] = O::sub(er, odi);
            zi[k] = O::add(ei, odr);
        }
        complex16<true>(zr, zi, t);
        SPECTRAL_UNROLL for (int n = 0; n < kHalf; n++) {
            y[2 * n] = zr[n];
            y[2 * n + 1] = zi[n];
        }
    }
};

/**
 * The bins' weights of a convolution of width 7 from C channels to C, [tap][out][in] in w, each bin a linear layer as
 * a Source takes it: bins 0 and 16 [C][C], Hr / 32; the others [C][2C], [Hr | Hi] / 64, where
 * H = sum over taps of W_tap e^{2 pi i tap bin / 32}. A complex bin's product takes two rows for each block, [Ur, -Ui]
 * and [Ui, Ur], which give Yr and Yi.
 */
inline std::vector<std::vector<float>> weights(const Source & w) {
    const int64_t c = w.in, n = kWidth * c * c;
    std::vector<float> taps((size_t) n);
    for (int64_t k = 0; k < n; k++) {
        if (w.type == DType::F32) {
            taps[(size_t) k] = static_cast<const float *>(w.data)[k];
        } else if (w.type == DType::F16) {
            taps[(size_t) k] = f16_to_f32(static_cast<const uint16_t *>(w.data)[k]);
        } else {
            const Q8Block & b = static_cast<const Q8Block *>(w.data)[k / kQ8Block];
            taps[(size_t) k] = f16_to_f32(b.d) * b.q[k % kQ8Block];
        }
    }
    std::vector<std::vector<float>> bins(kBins);
    for (int b = 0; b < kBins; b++) {
        const int64_t in = is_real(b) ? c : 2 * c;
        const double scale = is_real(b) ? 1.0 / kSize : 0.5 / kSize;
        float cr[kWidth], ci[kWidth];
        for (int tap = 0; tap < kWidth; tap++) {
            cr[tap] = (float) (std::cos(2 * M_PI * tap * b / kSize) * scale);
            ci[tap] = (float) (std::sin(2 * M_PI * tap * b / kSize) * scale);
        }
        std::vector<float> & m = bins[(size_t) b];
        m.assign((size_t) (c * in), 0.0f);
        for (int64_t o = 0; o < c; o++) {
            float * hr = &m[(size_t) (o * in)];
            float * hi = is_real(b) ? nullptr : hr + c;
            for (int tap = 0; tap < kWidth; tap++) {
                const float * wt = &taps[(size_t) ((tap * c + o) * c)];
                for (int64_t i = 0; i < c; i++) hr[i] += wt[i] * cr[tap];
                if (hi) {
                    for (int64_t i = 0; i < c; i++) hi[i] += wt[i] * ci[tap];
                }
            }
        }
    }
    return bins;
}

/** The blocks of a convolution over t frames with dilation d: phase p's frames p, p + d, ...; block b's outputs start at b * kStep. */
struct Blocks {
    int64_t t, d;
    int64_t frames(int64_t p) const { return (t - p + d - 1) / d; }
    int64_t count(int64_t p) const { return (frames(p) + kStep - 1) / kStep; }
};

}  // namespace irodori::spectral
