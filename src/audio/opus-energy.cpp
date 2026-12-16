#include "opus-celt.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace irodori::audio::celt {

namespace {

// RFC 6716, Appendix A. The two 20 ms Laplace models in 256ths.
struct Model {
    int zero, decay;
};
constexpr Model inter_model[] = {
    {42,121}, {96,66}, {108,43}, {111,40}, {117,44}, {123,32}, {120,36},
    {119,33}, {127,33}, {134,34}, {139,21}, {147,23}, {152,20}, {158,25},
    {154,26}, {166,21}, {173,16}, {184,13}, {184,10}, {150,13}, {139,15}
};
constexpr Model intra_model[] = {
    {22,178}, {63,114}, {74,82}, {84,83}, {92,82}, {103,62}, {96,72},
    {96,67}, {101,73}, {107,72}, {113,55}, {118,52}, {125,52}, {118,52},
    {117,55}, {135,49}, {137,39}, {157,32}, {145,29}, {97,33}, {77,40}
};

void laplace(Range & range, Model model, int error) {
    int start = model.zero * 128;
    if (!error) {
        range.symbol(0, start, 32768);
        return;
    }
    // The two signs share the tail equally. Each magnitude keeps one count per sign after decay.
    int mass = (32768 - start - 32) * (256 - model.decay) / 512;
    for (int k = 1; k < std::abs(error); ++k) {
        start += 2 * (mass + 1);
        mass = mass * model.decay / 256;
    }
    if (error > 0) start += mass + 1;
    range.symbol(start, mass + 1, 32768);
}

int laplace_index(Range & range, Model model, int q, int bits) {
    // With few bits left the decoder reads a smaller code, and with none it takes -1.
    if (bits >= 15) {
        laplace(range, model, q);
    } else if (bits >= 2) {
        q = std::clamp(q, -1, 1);
        if (q == 0) range.symbol(0, 2, 4);
        else range.symbol(q < 0 ? 2 : 3, 1, 4);
    } else if (bits == 1) {
        q = std::clamp(q, -1, 0);
        range.flag(q < 0, 1);
    } else {
        q = -1;
    }
    return q;
}

// Codes the energies in steps of 6 dB against a prediction from the last frame and the band below, and returns how far
// the budget kept them from their nearest steps.
int coarse_pass(Range & range, int start, const Energies & target, Energies & history, bool intra) {
    if (range.bits_left() >= 3) range.flag(intra, 3);
    const float beta = (intra ? 4915 : 6554) / 32768.0f;
    const float deepest = std::min(16.0f, range.capacity() / 64 * 0.125f);
    float frequency = 0;
    int misses = 0;
    for (int i = start; i < bands; ++i) {
        const float prediction = frequency + (intra ? 0 : 0.5f * std::max(history[i], -9.0f));
        int q = int(std::floor(target[i] - prediction + 0.5f));
        // Let a band fall only so fast: with a few bins its energy dips between two pitch pulses.
        const float lowest = std::max(history[i], -28.0f) - deepest;
        if (q < 0 && target[i] < lowest) q = std::min(0, q + int(lowest - target[i]));
        const int wanted = q = std::clamp(q, -16, 16);
        const int spare = range.bits_left() - 3 * (bands - i);
        if (i != start && spare < 24) q = std::min(q, 1);
        if (i != start && spare < 16) q = std::max(q, -1);
        q = laplace_index(range, intra ? intra_model[i] : inter_model[i], q, range.bits_left());
        misses += std::abs(q - wanted);
        history[i] = prediction + q;
        frequency += (1 - beta) * q;
    }
    return misses;
}

}  // namespace

void coarse(Range & range, int start, const Energies & target, Energies & history, bool force_intra) {
    Range other = range;
    Energies independent = history;
    const int misses = coarse_pass(other, start, target, independent, true);
    bool intra = force_intra;
    if (!intra) {
        Range trial = range;
        Energies predicted = history;
        const int with = coarse_pass(trial, start, target, predicted, false);
        intra = misses < with || (misses == with && other.used() < trial.used());
        if (!intra) {
            range = std::move(trial);
            history = predicted;
        }
    }
    if (intra) {
        range = std::move(other);
        history = independent;
    }
}

void fine(Range & range, int start, const Allocation & allocation, const Energies & target, Energies & history) {
    for (int i = start; i < bands; ++i) {
        const int bits = allocation.fine[i];
        if (!bits) continue;
        const int bins = 1 << bits;
        const int code = std::clamp(int(std::floor((target[i] - history[i] + 0.5f) * bins)), 0, bins - 1);
        range.raw(code, bits);
        history[i] += (code + 0.5f) / bins - 0.5f;
    }
}

void refine(Range & range, int start, const Allocation & allocation, const Energies & target, Energies & history) {
    int left = range.bits_left();
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = start; i < bands && left > 0; ++i) {
            const int bits = allocation.fine[i];
            if (bits == 8 || allocation.priority[i] != pass) continue;
            const bool up = target[i] >= history[i];
            range.raw(up, 1);
            history[i] += (up ? 0.25f : -0.25f) / (1 << bits);
            --left;
        }
    }
}

}  // namespace irodori::audio::celt
