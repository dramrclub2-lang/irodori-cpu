#include "opus-celt.h"

#include <algorithm>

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
constexpr int change[2][2][2] = {{{0, -2}, {0, -3}}, {{3, 0}, {1, -1}}};

int cap(int i) { return (64 + caps[i]) * 2 * width(i); }
int threshold(int i) { return 12 * width(i); }

struct Plan {
    int start, trim;
    const Bits & boost;

    int level(int i, int q) const {
        if (!q) return 0;
        const int nominal = q == 11 ? cap(i) : 2 * width(i) * quality[i][q];
        const int tilt = (trim - 8) * width(i) * (bands - 1 - i);
        return boost[i] + (nominal > 0 ? std::max(0, nominal + tilt) : 0);
    }

    int distribute(Bits & amounts, int quality64) const {
        const int q = quality64 / 64, fraction = quality64 % 64;
        int total = 0;
        bool coding = false;
        for (int i = bands - 1; i >= start; --i) {
            const int low = level(i, q);
            int b = low + fraction * std::max(0, level(i, q + 1) - low) / 64;
            if (b >= threshold(i)) coding = true;
            if (!coding) b = b >= 8 ? 8 : 0;
            amounts[i] = std::min(cap(i), b);
            total += amounts[i];
        }
        return total;
    }

    int interpolate(int budget, Bits & amounts) const {
        int low = 0, high = 11 * 64;
        while (high - low > 1) {
            const int mid = (low + high) / 2;
            if (distribute(amounts, mid) <= budget) low = mid;
            else high = mid;
        }
        return budget - distribute(amounts, low);
    }

    // Leftovers go to the lowest bins first, in units of a short transform's bins.
    int share(int i, int coded, int left) const {
        const int bins = edge[coded] - edge[start];
        return width(i) * (left / bins) + std::clamp(left % bins - (edge[i] - edge[start]), 0, width(i));
    }
};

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

int quantum(int i) { return std::max(48, 8 * width(i)); }

void code_resolution(Range & range, int start, Choices & c) {
    int logp = c.short_blocks ? 2 : 4;
    const bool may_select = range.bits_left() >= logp + 1;
    bool flag = false, any = false;
    for (int i = start; i < bands; ++i) {
        if (range.bits_left() - may_select >= logp) {
            range.flag(flag != bool(c.tf_flag[i]), logp);
            flag = c.tf_flag[i];
            any |= flag;
        }
        c.tf_flag[i] = flag;
        logp = c.short_blocks ? 4 : 5;
    }
    const auto & table = change[c.short_blocks];
    if (may_select && table[0][any] != table[1][any]) range.flag(c.tf_select, 1);
    else c.tf_select = false;
    for (int i = start; i < bands; ++i) c.tf[i] = table[c.tf_select][c.tf_flag[i]];
}

void code_boosts(Range & range, int start, Choices & c) {
    int logp = 6, spent = 0;
    for (int i = start; i < bands; ++i) {
        int boost = 0;
        for (int p = logp; range.used() + 8 * p < range.capacity() - spent && boost < cap(i); p = 1) {
            const bool more = boost < c.boost[i];
            range.flag(more, p);
            if (!more) break;
            boost += quantum(i);
            spent += quantum(i);
        }
        if (boost) logp = std::max(2, logp - 1);
        c.boost[i] = boost;
    }
    if (range.used() + 48 > range.capacity() - spent) {
        c.trim = 5;
        return;
    }
    constexpr uint8_t trims[] = {126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0};
    const int above = c.trim ? trims[c.trim - 1] : 128;
    range.symbol(128 - above, above - trims[c.trim], 128);
}

Allocation allocate(Range & range, int start, const Choices & c) {
    int lowest = start;
    for (int i = start; i < bands; ++i) if (c.boost[i]) lowest = i;
    // Reserve an eighth bit, the short blocks' anti-collapse bit and the skip decision.
    int budget = range.capacity() - range.used() - 1;
    Allocation a;
    a.collapse_bit = c.short_blocks && budget >= 40;
    budget = std::max(0, budget - 8 * a.collapse_bit);
    const int reserved = budget >= 8 ? 8 : 0;
    budget -= reserved;
    const Plan plan{start, c.trim, c.boost};
    Bits amounts{};
    int unused = plan.interpolate(budget, amounts);
    for (; a.coded > lowest + 1; --a.coded) {
        const int i = a.coded - 1;
        int b = amounts[i] + plan.share(i, a.coded, unused);
        if (b >= std::max(threshold(i), 16)) {
            // The coder may still skip the band; filled with noise alone, a band sounds further from the original.
            range.flag(true, 1);
            break;
        }
        unused += amounts[i];
        a.fine[i] = b >= 8;
        a.priority[i] = !a.fine[i];
        unused -= 8 * a.fine[i];
    }
    if (a.coded == lowest + 1) unused += reserved;
    for (int i = start; i < a.coded; ++i) separate(a, i, amounts[i] + plan.share(i, a.coded, unused));
    return a;
}

}  // namespace irodori::audio::celt
