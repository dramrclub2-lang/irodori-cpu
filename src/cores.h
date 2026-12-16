#pragma once

#include <string>

namespace irodori {

/**
 * The threads a run takes when --threads is not given: the physical cores among the CPUs the process may run on,
 * capped by its cgroup's CPU quota (cpu.max, rounded up) where one is set; on macOS the performance cores. Two threads
 * on one core's SMT siblings ran the decoder's products at half the speed of one (AGENTS.md, The development machine).
 * `why` says how the number was found.
 */
int default_threads(std::string & why);

}  // namespace irodori
