#include "opus-silk.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

// Chooses the pulses of a frame, following the few best sequences side by side (the M-algorithm), as each pulse changes
// the prediction of the samples after it.
namespace irodori::audio::silk {

namespace {

constexpr int lead = 32;  // Samples a path keeps from before the frame.
constexpr int delay = 28;  // Under the shortest lag, so that the pitch filter only needs decided samples.
constexpr int most_paths = 4;  // 8 raised PESQ by 0.02 at 24 kbps and took twice the time (2026-12-16).
constexpr float shrink = 20 / 256.0f;  // The decoder pulls each pulse this far towards zero,
constexpr float offsets[] = {25 / 256.0f, 8 / 256.0f};  // and moves every value by this, unvoiced and voiced.
// The noise falls off under about 1 kHz, most of it at 0 Hz, where speech has little power for it to hide under.
constexpr float zero = 0.97f, pole = 0.6f;

uint32_t after(uint32_t seed) { return seed * 196314165u + 907633515u; }

struct Path {
    float score;
    uint32_t seed;
    int first_seed;
    // The noise before its low frequencies are cut.
    std::array<float, lead + frame> output, noise, residual;
    std::array<int, lead + frame> pulses;

    void follow(const Path & other, int at) {
        score = other.score;
        seed = other.seed;
        first_seed = other.first_seed;
        constexpr int n = delay + 4;
        std::copy_n(&other.output[at - n], n, &output[at - n]);
        std::copy_n(&other.noise[at - n], n, &noise[at - n]);
        std::copy_n(&other.residual[at - n], n, &residual[at - n]);
        std::copy_n(&other.pulses[at - n], n, &pulses[at - n]);
    }
};
static_assert(delay + 4 >= shape_order && lead >= delay + 4);

struct Candidate {
    float score, output, noise, residual;
    int path, pulse;
};

float before(const float * x, const float * filter, int n) {
    // x[-1] goes with filter[0].
    float sum[8] = {};
    for (int i = 0; i < n; i += 8) for (int j = 0; j < 8; ++j) sum[j] += x[-1 - i - j] * filter[i + j];
    return ((sum[0] + sum[1]) + (sum[2] + sum[3])) + ((sum[4] + sum[5]) + (sum[6] + sum[7]));
}

}  // namespace

void quantize(const float * x, Frame & f, const std::array<Filter, 2> & filters,
              const std::array<Shape, subframes> & shapes, Memory & memory) {
    // The decoder's output, and its short-term residual, which the pitch filter reads.
    std::array<float, Memory::kept + frame> outputs, decided{};
    std::copy(memory.output.begin(), memory.output.end(), outputs.begin());
    const auto whiten = [&](int until, const Filter & a, float scale) {
        std::array<float, Memory::kept + frame> heard;
        for (int i = 0; i < until; ++i) heard[i] = std::clamp(outputs[i], -32768.0f, 32767.0f);
        for (int i = order; i < until; ++i) decided[i] = scale * (heard[i] - before(&heard[i], a.data(), order));
    };
    if (f.voiced) whiten(Memory::kept, filters[0], 15565 / 16384.0f);

    std::array<Path, most_paths> storage[2];
    auto * now = &storage[0], * next = &storage[1];
    int alive = most_paths;
    for (int p = 0; p < alive; ++p) {
        Path & path = (*now)[p];
        path.score = 0;
        path.seed = path.first_seed = p;
        path.pulses.fill(0);
        path.residual.fill(0);
        std::copy_n(memory.output.end() - lead, lead, path.output.begin());
        std::copy(memory.noise.begin(), memory.noise.end(), path.noise.begin() + lead - shape_order);
    }
    const auto decide = [&](const Path & path, int i) {
        if (i < 0) return;
        outputs[Memory::kept + i] = path.output[lead + i];
        decided[Memory::kept + i] = path.residual[lead + i];
        f.pulses[i] = path.pulses[lead + i];
    };
    const float offset = offsets[f.voiced];
    for (int i = 0; i < frame; ++i) {
        const int k = i / subframe, at = lead + i;
        const Filter & a = filters[k / 2];
        const Shape & shape = shapes[k];
        const float step = gain(f.gain[k]), weight = step * step / (shape.level * shape.level);
        if (i == 2 * subframe && f.voiced && f.blend < 4) {
            // The decoder filters the past anew, so the paths must agree on it.
            for (int j = i - delay; j < i; ++j) decide((*now)[0], j);
            alive = 1;
            whiten(Memory::kept + i, filters[1], 1);
            std::copy_n(&decided[Memory::kept + i - delay], delay, &(*now)[0].residual[at - delay]);
        }
        float pitch = 0;
        if (f.voiced) {
            const int8_t * b = f.taps_of(k);
            const float * r = &decided[Memory::kept + i - f.lag_of(k) + 2];
            for (int j = 0; j < 5; ++j) pitch += b[j] * r[-j];
            pitch /= 128;
        }
        std::array<Candidate, 3 * most_paths> all;
        int n = 0;
        for (int p = 0; p < alive; ++p) {
            const Path & path = (*now)[p];
            const float predicted = before(&path.output[at], a.data(), order) + pitch;
            const float cut = pole * (path.output[at - 1] - x[i - 1]) - zero * path.noise[at - 1];
            const float shaped = before(&path.noise[at], shape.filter.data(), shape_order) + cut;
            const float sign = after(path.seed) >> 31 ? -1 : 1;
            const float ideal = sign * (x[i] + shaped - predicted) / step - offset;
            const int nearest = int(std::lround(ideal + (ideal > 0.5f ? shrink : ideal < -0.5f ? -shrink : 0)));
            const int tried[3] = {nearest, nearest + (ideal > nearest ? 1 : -1), 0};
            for (int t = 0; t < (tried[0] && tried[1] ? 3 : 2); ++t) {
                const int q = std::clamp(tried[t], -120, 120);
                const float level = q - (q > 0 ? shrink : q < 0 ? -shrink : 0), error = level - ideal;
                // Squared steps of noise, and a quarter for each bit: a sign, and 1.42 bits a unit, the cost where
                // pulses average 0.6 a sample.
                const float bits = q ? 1 + 1.42f * std::abs(q) : 0;
                const float residual = sign * (level + offset) * step + pitch, output = predicted - pitch + residual;
                // An error past a step, where the pulses hit their limit, must not come back through the shaping.
                const float noise = shaped - cut + sign * error * step;
                all[n++] = {path.score + weight * error * error + 0.25f * bits, output, noise, residual, p, q};
            }
        }
        const int keep = std::min(n, most_paths);
        std::partial_sort(all.begin(), all.begin() + keep, all.begin() + n,
                          [](const Candidate & p, const Candidate & q) { return p.score < q.score; });
        const Path & best = (*now)[all[0].path];
        decide(best, i - delay);
        // Paths that disagree with the best one's decision end here.
        int kept = 0;
        for (int c = 0; c < keep; ++c) {
            const Path & from = (*now)[all[c].path];
            const bool same = from.output[at - delay] == best.output[at - delay] && from.first_seed == best.first_seed;
            if (i >= delay && !same) continue;
            Path & to = (*next)[kept++];
            to.follow(from, at);
            to.score = all[c].score;
            to.output[at] = all[c].output;
            to.noise[at] = all[c].noise;
            to.residual[at] = all[c].residual;
            to.pulses[at] = all[c].pulse;
            to.seed = after(from.seed) + uint32_t(all[c].pulse);
        }
        alive = kept;
        std::swap(now, next);
    }
    const Path & best = (*now)[0];
    for (int i = frame - delay; i < frame; ++i) decide(best, i);
    f.seed = best.first_seed;
    std::copy(outputs.end() - Memory::kept, outputs.end(), memory.output.begin());
    std::copy(best.noise.end() - shape_order, best.noise.end(), memory.noise.begin());
}

}  // namespace irodori::audio::silk
