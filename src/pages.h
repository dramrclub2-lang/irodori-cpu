#pragma once

#include <cstddef>
#include <memory>

namespace irodori {

struct PagesFree {
    size_t bytes = 0;
    void operator()(void * p) const;
};

/** Memory of allocate_pages(). */
template <typename T> using Pages = std::unique_ptr<T[], PagesFree>;

void * allocate_page_bytes(size_t bytes);

/**
 * n values, left uninitialized. An allocation of a huge page (2 MiB) or more is mapped on its own, aligned to huge
 * pages, and asks the kernel for them; a kernel that gives none leaves it in small pages. For the packed weights and the
 * codec's and products' buffers: on the development machine, whose kernel gives them when asked, the 20 sentences at
 * int8 under 1.5 CPUs with 2 threads ran at RTFx 6.525 where they ran at 6.433, and at 5.574 where 5.474 with
 * --low-memory, which faults its weights in again for each sentence (2026-12-16).
 */
template <typename T> Pages<T> allocate_pages(size_t n) {
    return Pages<T>(static_cast<T *>(allocate_page_bytes(n * sizeof(T))), PagesFree{n * sizeof(T)});
}

}  // namespace irodori
