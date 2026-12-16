// Checks what `update` does with a release, on fake releases signed by a throwaway key (tests/make-signature-data.py)
// and fetched through curl from file:// URLs: a good one replaces the installed version and its link; one whose
// signature, list, archive or binary does not hold is refused, and leaves the installed version, the link and the
// folder exactly as they were.
//
// usage: update-check tests/data/signature

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "release.h"
#include "signature.h"

using namespace irodori;
namespace fs = std::filesystem;

namespace {

int failed = 0;

void check(bool ok, const std::string & what) {
    std::printf("%s  %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) failed++;
}

std::string read(const fs::path & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

void write(const fs::path & path, const std::string & text) {
    std::ofstream(path, std::ios::binary) << text;
}

fs::path temporary() {
    std::string pattern = (fs::temp_directory_path() / "update-check.XXXXXX").string();
    if (!mkdtemp(pattern.data())) throw std::runtime_error("cannot make a temporary folder");
    return pattern;
}

// A home with release 0.9.0 installed as install.sh installs it, and a copy of the fake releases to serve.
struct Case {
    fs::path dir, root, bin, served;

    explicit Case(const fs::path & data) : dir(temporary()), root(dir / "share"), bin(dir / "bin"), served(dir / "served") {
        fs::create_directories(root / "0.9.0");
        fs::create_directories(bin);
        write(root / "0.9.0" / "irodori-cpu", "#!/bin/sh\necho \"irodori-cpu 0.9.0\"\n");
        fs::permissions(root / "0.9.0" / "irodori-cpu", fs::perms::owner_all);
        fs::create_symlink(root / "0.9.0" / "irodori-cpu", bin / "irodori-cpu");
        fs::copy(data / "release", served, fs::copy_options::recursive);
    }
    ~Case() {
        std::error_code e;
        fs::remove_all(dir, e);
    }

    // The installed versions, the link and anything else left in the folders.
    std::string state() const {
        std::vector<std::string> names;
        for (const fs::path & p : {root, bin}) {
            for (const auto & entry : fs::recursive_directory_iterator(p)) names.push_back(entry.path().string());
        }
        std::sort(names.begin(), names.end());
        std::string out = fs::read_symlink(bin / "irodori-cpu").string();
        for (const std::string & n : names) out += "\n" + n;
        return out;
    }
};

ReleaseSource source(const Case & c, const std::vector<SigningKey> & keys) {
    // The fake releases are Linux x64's whatever the host, which only names the archive.
    return ReleaseSource{"file://" + c.served.string(), "=file", keys, "linux-x64"};
}

void refused(const fs::path & data, const std::vector<SigningKey> & keys, const std::string & version, const std::string & what,
             const std::function<void(const Case &)> & change = nullptr) {
    Case c(data);
    if (change) change(c);
    const std::string before = c.state();
    try {
        install_release(source(c, keys), version, c.root, c.bin);
        check(false, what + ": installed");
    } catch (const std::runtime_error & e) {
        check(c.state() == before, what + ": refused, nothing changed (" + e.what() + ")");
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: update-check tests/data/signature\n");
        return 2;
    }
    const fs::path data = fs::absolute(argv[1]);
    try {
        const std::vector<SigningKey> keys = parse_signing_keys(read(data / "keys.pub"));
        {
            Case c(data);
            const std::string signer = install_release(source(c, keys), "0.9.1", c.root, c.bin);
            check(signer == "test-a", "0.9.1 is signed by test-a");
            check(fs::read_symlink(c.bin / "irodori-cpu") == c.root / "0.9.1" / "irodori-cpu", "the link names 0.9.1");
            check(!fs::exists(c.root / "0.9.0"), "0.9.0 is removed");
            std::vector<std::string> left;
            for (const auto & entry : fs::directory_iterator(c.root)) left.push_back(entry.path().filename().string());
            for (const auto & entry : fs::directory_iterator(c.bin)) left.push_back(entry.path().filename().string());
            std::sort(left.begin(), left.end());
            check(left == std::vector<std::string>{"0.9.1", "irodori-cpu"}, "nothing but 0.9.1 and the link is left");
        }
        const std::string archive = "irodori-cpu-0.9.1-linux-x64.tar.gz";
        refused(data, keys, "0.9.2", "a binary that reports another version");
        refused(data, keys, "0.9.9", "a release that is not there");
        refused(data, keys, "0.9.1/../0.9.1", "a version with a path in it");
        refused(data, {keys[1]}, "0.9.1", "a release signed by a key not trusted");
        refused(data, {}, "0.9.1", "a build without keys");
        refused(data, keys, "0.9.1", "a missing signature", [](const Case & c) { fs::remove(c.served / "v0.9.1" / "SHA256SUMS.sig"); });
        refused(data, keys, "0.9.1", "another release's signature", [](const Case & c) {
            fs::copy_file(c.served / "v0.9.2" / "SHA256SUMS.sig", c.served / "v0.9.1" / "SHA256SUMS.sig", fs::copy_options::overwrite_existing);
        });
        refused(data, keys, "0.9.1", "a changed list", [](const Case & c) {
            const fs::path sums = c.served / "v0.9.1" / "SHA256SUMS";
            std::string text = read(sums);
            text[0] = text[0] == '0' ? '1' : '0';
            write(sums, text);
        });
        refused(data, keys, "0.9.1", "a changed archive", [&](const Case & c) {
            std::string bytes = read(c.served / "v0.9.1" / archive);
            bytes[bytes.size() / 2] ^= 1;
            write(c.served / "v0.9.1" / archive, bytes);
        });
        refused(data, keys, "0.9.3", "0.9.1's signed files served as 0.9.3", [&](const Case & c) {
            fs::copy(c.served / "v0.9.1", c.served / "v0.9.3");
            fs::rename(c.served / "v0.9.3" / archive, c.served / "v0.9.3" / "irodori-cpu-0.9.3-linux-x64.tar.gz");
        });
    } catch (const std::exception & e) {
        check(false, e.what());
    }
    std::printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
    return failed ? 1 : 0;
}
