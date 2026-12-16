#include "cores.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <sched.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

namespace irodori {

namespace {

[[maybe_unused]] std::string read_line(const std::string & path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

#if defined(__linux__)
/** The quota of the cgroup v2 at `dir` and its ancestors, in CPUs, or 0 when none is set or none can be read. */
double cgroup_quota(std::string dir) {
    double least = 0;
    for (;;) {
        std::istringstream max(read_line("/sys/fs/cgroup" + dir + "/cpu.max"));
        std::string quota;
        double period = 0;
        if (max >> quota >> period && quota != "max" && period > 0) {
            const double cpus = std::stod(quota) / period;
            if (least == 0 || cpus < least) least = cpus;
        }
        if (dir.empty() || dir == "/") break;
        dir = dir.substr(0, dir.rfind('/'));
    }
    return least;
}
#endif

}  // namespace

int default_threads(std::string & why) {
#if defined(__linux__)
    cpu_set_t allowed;
    CPU_ZERO(&allowed);
    int cpus = 0;
    std::set<std::pair<std::string, std::string>> cores;
    if (sched_getaffinity(0, sizeof allowed, &allowed) == 0) {
        for (int c = 0; c < CPU_SETSIZE; c++) {
            if (!CPU_ISSET(c, &allowed)) continue;
            cpus++;
            const std::string topology = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
            const std::string package = read_line(topology + "physical_package_id"), core = read_line(topology + "core_id");
            if (!core.empty()) cores.insert({package, core});
        }
    }
    int n = !cores.empty() ? (int) cores.size() : cpus;
    why = !cores.empty() ? std::to_string(n) + " physical cores" : std::to_string(n) + " CPUs, their cores unknown";
    std::ifstream groups("/proc/self/cgroup");
    for (std::string line; std::getline(groups, line);) {
        if (line.rfind("0::", 0) != 0) continue;
        const double quota = cgroup_quota(line.substr(3));
        if (quota > 0 && (int) std::ceil(quota) < n) {
            n = (int) std::ceil(quota);
            char text[64];
            std::snprintf(text, sizeof text, ", a CPU quota of %.2f", quota);
            why += text;
        }
    }
    if (n > 0) return n;
#elif defined(__APPLE__)
    int n = 0;
    size_t size = sizeof n;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, nullptr, 0) == 0 && n > 0) {
        why = std::to_string(n) + " performance cores";
        return n;
    }
    if (sysctlbyname("hw.physicalcpu", &n, &size, nullptr, 0) == 0 && n > 0) {
        why = std::to_string(n) + " physical cores";
        return n;
    }
#endif
    const unsigned n_any = std::thread::hardware_concurrency();
    why = std::to_string(std::max(1u, n_any)) + " CPUs, their cores unknown";
    return (int) std::max(1u, n_any);
}

}  // namespace irodori
