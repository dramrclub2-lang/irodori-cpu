// The sme set: every matrix product as outer products in streaming mode, the rest as the i8mm set does it.

#include "neon-products.h"

namespace irodori {

namespace neon {

void run_sme_f32(const Block & b);
void run_sme_f16(const Block & b);
void run_sme_bf16(const Block & b);
void run_sme_int8(const Block & b);
void run_sme_q8(const Block & b);
void pack_sme_f32(const void * const * x, int64_t rows, int64_t in, void * out);
void pack_sme_bf16(const void * const * x, int64_t rows, int64_t in, void * out);
void pack_sme_int8(const void * const * x, int64_t rows, int64_t in, void * out);
void dot_dotprod_int8(const int8_t * const * x, int n, const int8_t * w, int64_t in, int32_t * sums);

extern const Isa kSme;
const Isa kSme = {"sme", {32, 32, 1}, {32, 32, 2}, {32, 32, 4}, Form::BF16, run_sme_f32, run_sme_f16, run_sme_bf16, run_sme_int8,
                  run_sme_q8, pack_sme_f32, pack_sme_bf16, pack_sme_int8, dot_dotprod_int8};

}  // namespace neon

const Kernels & sme_kernels() {
    static const Kernels k = [] {
        Kernels s = neon::kernels_of<neon::kSme>();
        // On an Apple M5 at int8 (1 thread) the decoder's three upsamplings took 105 ms by F(3, 2) where the taps'
        // products took 64 (2026-12-16).
        s.upsample = nullptr;
        return s;
    }();
    return k;
}

}  // namespace irodori
