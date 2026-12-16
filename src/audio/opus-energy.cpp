#include "opus-celt.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::celt {

namespace {

// RFC 6716, Appendix A. Means in sixteenths and the two 20 ms Laplace models in 256ths.
constexpr int mean[] = {103, 100, 92, 85, 81, 77, 72, 70, 78, 75, 73, 71, 78, 74, 69, 72, 70, 74, 76, 71, 60};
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

}  // namespace

Energies log_energy(const Spectrum & spectrum) {
    Energies result;
    for (int i = 0; i < bands; ++i) {
        const double sum = power(spectrum.data() + 8 * edge[i], 8 * width(i));
        result[i] = float(0.5 * std::log2(std::max(sum, 1e-10)) - mean[i] / 16.0);
    }
    return result;
}

void coarse(Range & range, const Energies & target, Energies & history, bool intra) {
    range.flag(intra, 3);
    const float beta = (intra ? 4915 : 6554) / 32768.0f;
    float frequency = 0;
    for (int i = 0; i < bands; ++i) {
        const float time = intra ? 0 : 0.5f * std::max(history[i], -9.0f);
        const float prediction = time + frequency;
        int q = std::clamp(int(std::round(target[i] - prediction)), -16, 16);
        // Reserve four bits per remaining zero and enough for the control flags even at the lowest rate.
        if (range.bits_left() < 4 * (bands - i) + 48) q = 0;
        laplace(range, intra ? intra_model[i] : inter_model[i], q);
        history[i] = prediction + q;
        frequency += (1 - beta) * q;
    }
}

void fine(Range & range, const Allocation & allocation, const Energies & target, Energies & history) {
    for (int i = 0; i < bands; ++i) {
        const int bits = allocation.fine[i];
        const int bins = 1 << bits;
        const int code = std::clamp(int((target[i] - history[i] + 0.5f) * bins), 0, bins - 1);
        range.raw(code, bits);
        history[i] += (code + 0.5f) / bins - 0.5f;
    }
}

void refine(Range & range, const Allocation & allocation, const Energies & target, Energies & history) {
    int left = range.bits_left();
    for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i < bands && left > 0; ++i) {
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
