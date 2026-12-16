// Checks the thread groups of src/parallel.h: two groups used from two threads at once each run every item of their
// own parallel_for once, report their own size as threads() on every thread they use, and run beside each other
// rather than one after the other.
//
//   parallel-check

#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>
#include <vector>

#include "parallel.h"

using namespace irodori;

namespace {

int failed = 0;

void check(bool ok, const char * what) {
    if (!ok) failed++;
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", what);
}

}  // namespace

int main() {
    constexpr int kItems = 48;
    const int outside = threads();
    ThreadGroup a(2), b(3);
    std::atomic<int> active{0}, peak{0};
    std::vector<std::atomic<int>> done_a(kItems), done_b(kItems);
    std::atomic<bool> sizes_a{true}, sizes_b{true};
    const auto work = [&](ThreadGroup & group, std::vector<std::atomic<int>> & done, std::atomic<bool> & sizes) {
        ThreadGroup::Use use(group);
        if (threads() != group.size()) sizes = false;
        parallel_for(kItems, [&](int64_t i) {
            if (threads() != group.size()) sizes = false;
            const int now = ++active;
            for (int seen = peak.load(); now > seen && !peak.compare_exchange_weak(seen, now);) {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            --active;
            done[i]++;
        });
    };
    std::thread ta([&] { work(a, done_a, sizes_a); });
    std::thread tb([&] { work(b, done_b, sizes_b); });
    ta.join();
    tb.join();
    bool once = true;
    for (int i = 0; i < kItems; i++) once = once && done_a[i] == 1 && done_b[i] == 1;
    check(once, "each group runs every item of its own call once");
    check(sizes_a && sizes_b, "threads() is the group's size on every thread the group uses");
    // Alone, each group would keep at most its own size busy; together, more than the larger one.
    check(peak.load() > b.size(), "the groups run beside each other");
    check(threads() == outside, "threads() outside the groups is the process's");
    std::printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
    return failed ? 1 : 0;
}
