#include "update.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "process.h"
#include "release-keys.h"
#include "release.h"
#include "version.h"

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

namespace fs = std::filesystem;

namespace irodori {

namespace {

constexpr const char * kRepository = IRODORI_RELEASE_REPOSITORY;

std::string trimmed(std::string s) {
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

std::vector<int> numbers(const std::string & version) {
    std::vector<int> out;
    size_t at = 0;
    while (at < version.size()) {
        const size_t dot = version.find('.', at);
        out.push_back(std::stoi(version.substr(at, dot - at)));
        if (dot == std::string::npos) break;
        at = dot + 1;
    }
    return out;
}

// The latest release's version: where /releases/latest redirects, which needs no API and no token.
std::string latest() {
    if (!on_path("curl")) throw std::runtime_error("curl is needed to find the latest release");
    const std::string url = std::string("https://github.com/") + kRepository + "/releases/latest";
    const Finished f =
        run({"curl", "-fsLI", "--proto", "=https", "--proto-redir", "=https", "-o", "/dev/null", "-w", "%{url_effective}", url}, true, true);
    const size_t tag = f.out.rfind("/v");
    const std::string version = tag == std::string::npos ? std::string() : trimmed(f.out.substr(tag + 2));
    if (f.code != 0 || !is_version(version)) throw std::runtime_error("cannot read the latest release from " + url);
    return version;
}

// This binary's path, its links resolved. macOS has no /proc, and update there refused an install.sh install as put
// elsewhere (2026-12-16).
fs::path executable(std::error_code & e) {
#ifdef __APPLE__
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        e = std::make_error_code(std::errc::no_such_file_or_directory);
        return {};
    }
    path.resize(std::strlen(path.c_str()));
    return fs::canonical(path, e);
#else
    return fs::canonical("/proc/self/exe", e);
#endif
}

// The installer's folder of this binary, ~/.local/share/irodori-cpu/<version>/, or empty when it was put elsewhere.
fs::path installed_root() {
    const char * home = std::getenv("HOME");
    std::error_code e;
    const fs::path self = executable(e);
    if (!home || e) return {};
    const fs::path root = fs::weakly_canonical(fs::path(home) / ".local" / "share" / "irodori-cpu", e);
    return self.parent_path().parent_path() == root ? root : fs::path();
}

}  // namespace

int update(int argc, char ** argv) {
    bool check = false;
    for (int i = 2; i < argc; i++) {
        if (std::string(argv[i]) == "--check") {
            check = true;
        } else {
            throw std::runtime_error(std::string("there is no option ") + argv[i] + "; the option is --check");
        }
    }
    const std::string newest = latest();
    const std::string current = IRODORI_CPU_VERSION;
    if (numbers(newest) == numbers(current)) {
        std::fprintf(stderr, "irodori-cpu %s is the latest release\n", current.c_str());
        return 0;
    }
    if (numbers(newest) < numbers(current)) {
        std::fprintf(stderr, "irodori-cpu %s is newer than the latest release, %s; nothing to update\n", current.c_str(), newest.c_str());
        return 0;
    }
    if (check) {
        std::fprintf(stderr, "irodori-cpu %s is out (this is %s); irodori-cpu update installs it\n", newest.c_str(), current.c_str());
        return 0;
    }
    if (installed_root().empty()) {
        throw std::runtime_error("irodori-cpu " + newest + " is out, and this irodori-cpu was not put in place by install.sh, so it is left as "
                                 "it is: run install.sh, or pull and build again");
    }
    std::fprintf(stderr, "irodori-cpu %s is out (this is %s); installing it\n", newest.c_str(), current.c_str());
    const ReleaseSource source{std::string("https://github.com/") + kRepository + "/releases/download", "=https", parse_signing_keys(kReleaseKeys)};
    const fs::path root = installed_root();
    const fs::path bin = fs::path(std::getenv("HOME")) / ".local" / "bin";
    const std::string signer = install_release(source, newest, root, bin);
    std::fprintf(stderr, "Installed irodori-cpu %s, signed with the key %s, in %s.\n", newest.c_str(), signer.c_str(), root.c_str());
    return 0;
}

}  // namespace irodori
