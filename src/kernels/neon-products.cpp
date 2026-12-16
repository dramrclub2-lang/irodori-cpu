// The matrix products of the ARM sets: a convolution, a transposed one or linear layers as products of input rows and
// packed panels, cut into blocks for the threads and handed to the set's tiles.

#include "neon-products.h"

#include <cstring>
#include <stdexcept>

namespace irodori::neon {

namespace {

// The rounded inputs, one product's at a time on each thread; two sets, so that a residual unit can round the next
// one's input while it reads its own. Kept for the run, as the AVX-512 set keeps them.
thread_local Scratch<uint8_t> t_rows[2];
thread_local Scratch<float> t_scales[2];
thread_local Scratch<float> t_pre_row;
thread_local Scratch<uint8_t> t_packed;
thread_local std::vector<uint8_t> t_zeros;
thread_local std::vector<float> t_bias;

}  // namespace

void release_products_scratch() {
    for (auto & a : t_rows) a = {};
    for (auto & a : t_scales) a = {};
    t_pre_row = {};
    t_packed = {};
    std::vector<uint8_t>().swap(t_zeros);
    std::vector<float>().swap(t_bias);
}

Input::Input(const Isa & isa, const Packed & w, int64_t t, int set) : form(neon::form(isa, w.format)), bytes(row_bytes(form, w.in)) {
    rows = t_rows[set].get(t * bytes);
    if (form == Form::Int8) scales = t_scales[set].get(t);
    x = rows;
}

Input::Input(const Isa & isa, const Packed & w, const float * x_in, int64_t t, const Snake * pre, const RmsModulate * mod) {
    if (!rounds_input(w)) {
        x = reinterpret_cast<const uint8_t *>(x_in);
        bytes = w.in * 4;
        return;
    }
    *this = Input(isa, w, t, 0);
    const int64_t in = w.in;
    // Rows in chunks of up to kChunk, at least four for each thread, so that a DiT of 54 to 240 frames keeps every
    // thread busy.
    const int64_t chunk = std::max<int64_t>(1, std::min<int64_t>(kChunk, (t + 4 * threads() - 1) / (4 * threads())));
    parallel_for((t + chunk - 1) / chunk, [&](int64_t c) {
        float * tmp = t_pre_row.get(in);
        for (int64_t r = c * chunk; r < std::min(t, (c + 1) * chunk); r++) {
            const float * xr = x_in + r * in;
            if (mod) modulate_round_row(form, in, xr, *mod, tmp, row(r), scale(r));
            else if (pre) snake_round_row(form, in, xr, *pre, tmp, row(r), scale(r));
            else round_row(form, in, xr, row(r), scale(r));
        }
    });
}

void run_rows(const Isa & isa, const Product & p, int64_t r_begin, int64_t r_end, int64_t t_begin, int64_t t_end) {
    const Packed & w = *p.w;
    if (dense(w)) return run_dense(isa, p, r_begin, r_end);
    const Format f = w.format;
    Layout l = layout(isa, f);
    if (f == Format::Q8_0) l = {1, kQ8Cols, 32};
    const int64_t in = grouped(w.in, l), ot = panels(w.out, l), bytes = row_bytes(form(isa, f), w.in);
    const int64_t panel_bytes = f == Format::Q8_0 ? w.in / kQ8Block * (int64_t) sizeof(Q8Panel) : in * l.cols * element_bytes(f);
    const auto run = f == Format::F32 ? isa.run_f32 : f == Format::F16 ? isa.run_f16 : f == Format::BF16 ? isa.run_bf16
                   : f == Format::Int8 ? isa.run_int8 : run_q8;
    const auto pack = f == Format::Q8_0 ? nullptr : f == Format::Int8 ? isa.pack_int8 : f == Format::BF16 ? isa.pack_bf16 : isa.pack_f32;
    if ((int64_t) t_zeros.size() < bytes) t_zeros.resize((size_t) bytes, 0);
    const float * bias = p.bias;
    if (w.out % l.cols != 0) {
        t_bias.assign(bias, bias + w.out);
        t_bias.resize((size_t) (ot * l.cols), 0.0f);
        bias = t_bias.data();
    }
    static const float zero_scale = 0.0f;
    const void * x[kTerms][kChunk];
    float scales[kTerms][kChunk];
    Block b{};
    b.terms = p.n_terms;
    b.cols = std::min(w.out, t_end * l.cols) - t_begin * l.cols;
    b.in = w.in;
    b.bias = bias + t_begin * l.cols;
    b.y_stride = p.y_stride;
    for (int j = 0; j < p.n_terms; j++) {
        const int64_t first = p.terms[j].tap * ot + t_begin;
        b.w[j] = static_cast<const uint8_t *>(w.values) + first * panel_bytes;
        if (f == Format::Int8) b.w_scales[j] = w.scales.data() + first * l.cols;
        b.x[j] = x[j];
        b.x_scales[j] = scales[j];
    }
    for (int64_t r0 = r_begin; r0 < r_end; r0 += kChunk) {
        b.rows = std::min(kChunk, r_end - r0);
        b.y = p.y + (r0 - p.y_from) * p.y_stride + t_begin * l.cols;
        const int64_t tiled = (b.rows + l.rows - 1) / l.rows * l.rows * in * (f == Format::Int8 ? 1 : f == Format::BF16 ? 2 : 4);
        uint8_t * packed = pack ? t_packed.get(tiled * p.n_terms) : nullptr;
        for (int j = 0; j < p.n_terms; j++) {
            const Term & term = p.terms[j];
            for (int64_t i = 0; i < b.rows; i++) {
                const int64_t r = r0 + i, from = r + term.offset;
                const bool there = r >= term.lo && r < term.hi;
                x[j][i] = there ? term.x + from * bytes : t_zeros.data();
                if (p.x_scales) scales[j][i] = there ? p.x_scales[from] : zero_scale;
            }
            if (pack) {
                pack(x[j], b.rows, w.in, packed + j * tiled);
                b.packed[j] = packed + j * tiled;
            }
        }
        run(b);
    }
}

void run(const Isa & isa, const std::vector<Product> & ps) {
    struct Job {
        const Product * p;
        int64_t r_begin, r_end, t_begin, t_end;
    };
    auto output_panels = [&](const Packed & w) {
        return dense(w) ? 1 : w.format == Format::Q8_0 ? (w.out + kQ8Cols - 1) / kQ8Cols : panels(w.out, layout(isa, w.format));
    };
    int64_t chunks = 0, total_ot = 0;
    bool all_linear_short = !ps.empty();
    for (const Product & p : ps) {
        chunks += (p.rows + kChunk - 1) / kChunk;
        total_ot += output_panels(*p.w);
        if (p.n_terms != 1 || p.rows > 512) all_linear_short = false;
    }
    // Enough jobs for every thread to take several, when the rows alone are too few.
    const int64_t want = 8 * (int64_t) threads();
    std::vector<Job> jobs;
    // Linear layers of moderate row counts are split by their output panels alone, so that each is read once.
    if (all_linear_short && total_ot >= 2 * (int64_t) threads()) {
        for (const Product & p : ps) {
            const int64_t ot = output_panels(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want * ot + total_ot - 1) / total_ot));
            for (int64_t g = 0; g < groups; g++) {
                const int64_t t0 = g * ot / groups, t1 = (g + 1) * ot / groups;
                if (t0 < t1) jobs.push_back({&p, 0, p.rows, t0, t1});
            }
        }
    } else {
        for (const Product & p : ps) {
            const int64_t ot = output_panels(*p.w);
            const int64_t groups = std::max<int64_t>(1, std::min<int64_t>(ot, (want + chunks - 1) / std::max<int64_t>(chunks, 1)));
            const int64_t per = (ot + groups - 1) / groups;
            for (int64_t r = 0; r < p.rows; r += kChunk) {
                for (int64_t t = 0; t < ot; t += per) jobs.push_back({&p, r, std::min(p.rows, r + kChunk), t, std::min(ot, t + per)});
            }
        }
    }
    parallel_for((int64_t) jobs.size(), [&](int64_t j) {
        const Job & job = jobs[(size_t) j];
        run_rows(isa, *job.p, job.r_begin, job.r_end, job.t_begin, job.t_end);
    });
}

Product convolution(const Input & in, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y) {
    if (w.k < 1 || w.k > kTerms) throw std::logic_error("a convolution takes 1 to 8 taps");
    Product p{y, w.out, t, &w, bias, in.scales, {}, (int) w.k};
    const int64_t pad = (w.k - 1) * dilation / 2;
    for (int64_t tap = 0; tap < w.k; tap++) {
        const int64_t offset = tap * dilation - pad;
        p.terms[tap] = {in.x, offset, std::max<int64_t>(0, -offset), std::min<int64_t>(t, t - offset), tap};
    }
    return p;
}

void conv1d(const Isa & isa, const float * x, int64_t t, const Packed & w, const float * bias, int64_t dilation, float * y, const Snake * pre) {
    const Input in(isa, w, x, t, pre);
    run(isa, {convolution(in, t, w, bias, dilation, y)});
}

void conv_transpose(const Isa & isa, const float * x, int64_t t, const Packed & w, const float * bias, int64_t stride, float * y, const Snake * pre) {
    // Output sample f * s + j of phase j is tap j + s/2 of input frame f, plus tap j + s/2 + s of frame f - 1 in the
    // first half of the phases or tap j - s/2 of frame f + 1 in the second: two terms per phase, the lower tap first,
    // as the plain kernels sum them.
    const Input in(isa, w, x, t, pre);
    const int64_t half = stride / 2;
    std::vector<Product> ps;
    for (int64_t j = 0; j < stride; j++) {
        Product p{y + j * w.out, stride * w.out, t, &w, bias, in.scales, {}, 2};
        p.terms[j < half ? 0 : 1] = {in.x, 0, 0, t, j + half};
        p.terms[j < half ? 1 : 0] = j < half ? Term{in.x, -1, 1, t, j + half + stride} : Term{in.x, 1, 0, t - 1, j - half};
        ps.push_back(p);
    }
    run(isa, ps);
}

void linear_group(const Isa & isa, const float * x, int64_t t, const LinearOut * outs, int n, const RmsModulate * mod, float * work) {
    if (n <= 0) return;
    const Packed & first = *outs[0].w;
    const float * src = x;
    const RmsModulate * fused = nullptr;
    std::vector<float> tmp;
    if (mod && rounds_input(first)) {
        fused = mod;
    } else if (mod) {
        if (!work) {
            tmp.resize((size_t) (t * first.in));
            work = tmp.data();
        }
        rms_norm_modulate(x, t, first.in, mod->eps, mod->shift, mod->scale, work);
        src = work;
    }
    const Input in(isa, first, src, t, nullptr, fused);
    std::vector<Product> ps;
    ps.reserve((size_t) n);
    for (int i = 0; i < n; i++) {
        const Packed & w = *outs[i].w;
        if (w.k != 1 || w.in != first.in || w.format != first.format) {
            throw std::logic_error("linear_group outputs must be linear layers of the same input width and format");
        }
        ps.push_back(convolution(in, t, w, outs[i].bias, 1, outs[i].y));
    }
    run(isa, ps);
}

}  // namespace irodori::neon
