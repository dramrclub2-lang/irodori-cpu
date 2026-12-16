#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>

#include "kernels.h"

namespace irodori {

/** Runs call(ctx, i) for i in [0, n) on `workers` threads, the caller's among them. */
void run_parallel(int64_t n, int workers, void (*call)(void * ctx, int64_t i), void * ctx);

/** Runs call(ctx, worker_index) once on the caller's thread and on every existing pool thread, without spawning new ones. */
void run_each(void (*call)(void * ctx, int64_t i), void * ctx);

template <typename F> void parallel_each(F && fn) {
    using Fn = std::remove_reference_t<F>;
    run_each([](void * f, int64_t i) { (*static_cast<Fn *>(f))(i); },
             const_cast<void *>(static_cast<const void *>(&fn)));
}

/** Whether this thread is inside a parallel_for, whose nested calls run on it alone. */
bool in_parallel();

class Pool;

/**
 * Threads of their own for one synthesis among several at once (--parallel): a thread that uses the group runs its
 * parallel_for calls on the group's threads, beside the other groups' calls, and threads() there, on the group's
 * threads too, is the group's size.
 */
class ThreadGroup {
public:
    explicit ThreadGroup(int threads);
    ~ThreadGroup();
    ThreadGroup(const ThreadGroup &) = delete;
    ThreadGroup & operator=(const ThreadGroup &) = delete;

    int size() const { return threads_; }

    /** Makes the group the calling thread's while it lives. */
    class Use {
    public:
        explicit Use(ThreadGroup & group);
        ~Use();
        Use(const Use &) = delete;
        Use & operator=(const Use &) = delete;

    private:
        Pool * pool_;
        int threads_;
    };

private:
    std::unique_ptr<Pool> pool_;
    int threads_;
};

/** The size of the group the calling thread uses, or 0 outside every group. */
int group_threads();

/** Runs fn(i) for i in [0, n), the items taken in turn by threads() threads. */
template <typename F> void parallel_for(int64_t n, F && fn) {
    const int workers = (int) std::min<int64_t>(threads(), n);
    if (workers <= 1 || in_parallel()) {
        for (int64_t i = 0; i < n; i++) fn(i);
        return;
    }
    using Fn = std::remove_reference_t<F>;
    run_parallel(n, workers, [](void * f, int64_t i) { (*static_cast<Fn *>(f))(i); },
                 const_cast<void *>(static_cast<const void *>(&fn)));
}

}  // namespace irodori
