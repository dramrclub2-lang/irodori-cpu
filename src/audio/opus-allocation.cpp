#include "opus-celt.h"

#include <algorithm>
#include <cmath>

namespace irodori::audio::celt {

namespace {

// RFC 6716, Table 57 and the mono 20 ms caps from Appendix A.
constexpr int quality[bands][11] = {
    {0,90,110,118,126,134,144,152,162,172,200},
    {0,80,100,110,119,127,137,145,155,165,200},
    {0,75,90,103,112,120,130,138,148,158,200},
    {0,69,84,93,104,114,124,132,142,152,200},
    {0,63,78,86,95,103,113,123,133,143,200},
    {0,56,71,80,89,97,107,117,127,137,200},
    {0,49,65,75,83,91,101,111,121,131,200},
    {0,40,58,70,78,85,95,105,115,125,200},
    {0,34,51,65,72,78,88,98,108,118,198},
    {0,29,45,59,66,72,82,92,102,112,193},
    {0,20,39,53,60,66,76,86,96,106,188},
    {0,18,32,47,54,60,70,80,90,100,183},
    {0,10,26,40,47,54,64,74,84,94,178},
    {0,0,20,31,39,47,57,67,77,87,173},
    {0,0,12,23,32,41,51,61,71,81,168},
    {0,0,0,15,25,35,45,55,65,75,163},
    {0,0,0,4,17,29,39,49,59,69,158},
    {0,0,0,0,12,23,33,43,53,63,153},
    {0,0,0,0,1,16,26,36,46,56,148},
    {0,0,0,0,0,10,15,20,30,45,129},
    {0,0,0,0,0,1,1,1,1,20,104}
};
constexpr int caps[] = {193,193,193,193,193,193,193,193,193,193,193,193,194,194,194,184,184,173,139,65,39};

int cap(int i) { return (64 + caps[i]) * 2 * width(i); }
int threshold(int i) { return 12 * width(i); }

int level(int i, int q, int boost) {
    if (!q) return 0;
    const int nominal = q == 11 ? cap(i) : 2 * width(i) * quality[i][q];
    return boost + std::max(0, nominal - 3 * width(i) * (bands - 1 - i));
}

int distribute(Bits & amounts, int quality64, const Bits & boost) {
    const int q = quality64 / 64, fraction = quality64 % 64;
    int total = 0;
    bool coding = false;
    for (int i = bands - 1; i >= 0; --i) {
        const int low = level(i, q, boost[i]);
        int b = low + fraction * std::max(0, level(i, q + 1, boost[i]) - low) / 64;
        if (b >= threshold(i)) coding = true;
        if (!coding) b = b >= 8 ? 8 : 0;
        amounts[i] = std::min(cap(i), b);
        total += amounts[i];
    }
    return total;
}

int interpolate(int budget, const Bits & boost, Bits & amounts) {
    int low = 0, high = 11 * 64;
    while (high - low > 1) {
        const int mid = (low + high) / 2;
        if (distribute(amounts, mid, boost) <= budget) low = mid;
        else high = mid;
    }
    return budget - distribute(amounts, low, boost);
}

int quantum(int i) { return std::max(48, 8 * width(i)); }

Bits boosts(int budget, const Spectrum & spectrum) {
    Bits extra{}, base;
    int left = budget * 2 / 5;
    interpolate(budget - left, extra, base);
    // Estimate noise after de-emphasis from each band's power per bin and bits per bin.
    double level[bands];
    for (int i = 0; i < bands; ++i) {
        const double omega = 3.141592653589793 * (edge[i] + edge[i + 1]) / 240;
        const double emphasis = 1 + double(preemphasis) * preemphasis - 2 * preemphasis * std::cos(omega);
        const int n = 8 * width(i);
        const double energy = power(spectrum.data() + 8 * edge[i], n);
        level[i] = 0.5 * std::log2(1e-20 + energy / (n * emphasis));
    }
    while (left >= 48) {
        int band = -1;
        double highest = -1e10;
        for (int i = 0; i < bands; ++i) {
            const int used = base[i] + extra[i];
            if (used + quantum(i) > cap(i) || quantum(i) > left) continue;
            const double noise = level[i] - (used + quantum(i) / 2) / (64.0 * width(i));
            if (noise > highest) {
                highest = noise;
                band = i;
            }
        }
        if (band < 0) break;
        extra[band] += quantum(band);
        left -= quantum(band);
    }
    return extra;
}

// Leftovers go to the lowest bins first, in units of a short transform's bins.
int share(int i, int coded, int left) {
    const int bins = edge[coded];
    return width(i) * (left / bins) + std::clamp(left % bins - edge[i], 0, width(i));
}

void separate(Allocation & a, int i, int amount) {
    const int n = width(i) * 8;
    const int limit = cap(i);
    int surplus = std::max(0, amount + a.balance - limit);
    const int b = amount + a.balance - surplus;
    const int log = n * (log_width[i] + 24);
    int offset = log / 2 - n * 21;
    if (b + offset < n * 16) offset += log / 4;
    else if (b + offset < n * 24) offset += log / 8;

    int fine = std::clamp((b + offset + n * 4) / (n * 8), 0, std::min(b / 8, 8));
    a.shape[i] = b - 8 * fine;
    a.priority[i] = fine * n * 8 >= b + offset;
    if (surplus > 0) {
        const int more = std::min(8 - fine, surplus / 8);
        a.priority[i] = 8 * more >= surplus - a.balance;
        surplus -= 8 * more;
        fine += more;
    }
    a.fine[i] = fine;
    a.balance = surplus;
}

}  // namespace

Allocation allocate(Range & range, bool short_blocks, const Spectrum & spectrum) {
    // Tables 60 and 62: keep the MDCT's own resolution for all bands.
    range.flag(short_blocks, short_blocks ? 2 : 4);
    for (int i = 1; i < bands; ++i) range.flag(false, short_blocks ? 4 : 5);
    if (short_blocks) range.flag(false, 1);
    range.symbol(0, 7, 32);  // No spreading.
    const auto boost = boosts(range.capacity() - range.used() - 64, spectrum);
    int logp = 6, last_boost = 0;
    for (int i = 0; i < bands; ++i) {
        range.flag(boost[i] > 0, logp);
        if (boost[i] == 0) continue;
        for (int j = quantum(i); j < boost[i]; j += quantum(i)) range.flag(true, 1);
        if (boost[i] < cap(i)) range.flag(false, 1);
        logp = std::max(2, logp - 1);
        last_boost = i;
    }
    range.symbol(41, 46, 128);  // Trim 5.

    // Reserve an eighth bit, the skip decision and the short blocks' anti-collapse bit.
    const int budget = range.capacity() - range.used() - 1 - 8 - (short_blocks ? 8 : 0);
    Bits amounts;
    int unused = interpolate(budget, boost, amounts);
    Allocation a;
    while (a.coded > last_boost + 1) {
        const int i = a.coded - 1;
        const int b = amounts[i] + share(i, a.coded, unused);
        if (b >= std::max(threshold(i), 16)) {
            range.flag(true, 1);
            break;
        }
        a.fine[i] = b >= 8;
        a.priority[i] = !a.fine[i];
        unused += amounts[i] - 8 * a.fine[i];
        --a.coded;
    }
    if (a.coded == last_boost + 1) unused += 8;
    for (int i = 0; i < a.coded; ++i) separate(a, i, amounts[i] + share(i, a.coded, unused));
    return a;
}

}  // namespace irodori::audio::celt
