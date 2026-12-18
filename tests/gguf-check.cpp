// Checks that the GGUF reader refuses malformed files, such as a voice file someone else made, with an error rather
// than a crash, an allocation the size of a field or a pointer outside the file; and that it reads a well-formed one.
//
//   gguf-check

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "gguf.h"

using namespace irodori;
namespace fs = std::filesystem;

namespace {

int failed = 0;

void check(bool ok, const std::string & what) {
    if (!ok) failed++;
    std::printf("%s %s\n", ok ? "ok    " : "FAILED", what.c_str());
}

struct Bytes {
    std::string b;
    template <typename T> Bytes & put(T v) {
        char raw[sizeof(T)];
        std::memcpy(raw, &v, sizeof(T));
        b.append(raw, sizeof(T));
        return *this;
    }
    Bytes & str(const std::string & s, uint64_t length) {
        put<uint64_t>(length);
        b += s;
        return *this;
    }
    Bytes & str(const std::string & s) { return str(s, s.size()); }
};

/** The parts of a file with one key, general.alignment, and one F32 tensor "t"; a case changes one of them. */
struct File {
    uint64_t alignment = 32, string_length = 0, array_count = 0;
    uint32_t dims = 1;
    uint64_t ne = 4, offset = 0;
    bool array = false, twice = false;
    size_t cut = 0;  // bytes taken off the end

    std::string bytes() const {
        Bytes h;
        const uint64_t tensors = twice ? 2 : 1;
        h.put<uint32_t>(0x46554747).put<uint32_t>(3).put<uint64_t>(tensors).put<uint64_t>(array ? 2 : 1);
        h.str("general.alignment").put<uint32_t>(10).put<uint64_t>(alignment);  // 10: u64
        if (array) h.str("a").put<uint32_t>(9).put<uint32_t>(4).put<uint64_t>(array_count);  // an array of u32
        for (uint64_t i = 0; i < tensors; i++) {
            if (string_length) h.str("t", string_length);
            else h.str("t");
            h.put<uint32_t>(dims);
            for (uint32_t d = 0; d < dims; d++) h.put<uint64_t>(ne);
            h.put<uint32_t>(0).put<uint64_t>(offset);  // F32
        }
        std::string out = h.b;
        out.resize((out.size() + 31) / 32 * 32, '\0');
        out.append(16, '\x01');
        out.resize(out.size() - cut);
        return out;
    }
};

std::string write(const std::string & bytes) {
    const fs::path path = fs::temp_directory_path() / ("gguf-check-" + std::to_string(getpid()) + ".gguf");
    std::ofstream(path, std::ios::binary) << bytes;
    return path.string();
}

void refused(const std::string & what, const File & f) {
    const std::string path = write(f.bytes());
    bool threw = false;
    try {
        const Gguf g(path);
    } catch (const std::runtime_error &) {
        threw = true;
    }
    fs::remove(path);
    check(threw, what + " is refused");
}

}  // namespace

int main() {
    {
        const std::string path = write(File().bytes());
        try {
            const Gguf g(path);
            const Tensor & t = g.tensor("t");
            check(t.ne.size() == 1 && t.ne[0] == 4 && t.bytes == 16 && (uintptr_t) t.data % alignof(float) == 0, "a well-formed file is read");
        } catch (const std::exception & e) {
            check(false, std::string("a well-formed file is read: ") + e.what());
        }
        fs::remove(path);
    }
    File f;
    f.alignment = 0;
    refused("general.alignment 0", f);
    f = File();
    f.alignment = 2;
    refused("general.alignment 2, which leaves F32 values unaligned", f);
    f = File();
    f.dims = 0;
    refused("a tensor of no dimensions", f);
    f = File();
    f.ne = UINT64_MAX / 2;
    refused("a tensor of more elements than the file holds", f);
    f = File();
    f.dims = 2;
    f.ne = (uint64_t) 1 << 33;
    refused("a tensor whose element count overflows", f);
    f = File();
    f.offset = UINT64_MAX - 31;
    refused("a tensor offset that wraps around past the file's end", f);
    f = File();
    f.offset = 8;
    refused("a tensor offset off the alignment", f);
    f = File();
    f.string_length = UINT64_MAX - 8;
    refused("a string length that wraps around past the file's end", f);
    f = File();
    f.array = true;
    f.array_count = (uint64_t) 1 << 60;
    refused("an array count larger than the file", f);
    f = File();
    f.twice = true;
    refused("a tensor named twice", f);
    f = File();
    f.cut = 8;
    refused("a tensor that runs past the file's end", f);
    {
        bool threw = false;
        try {
            const Gguf g(fs::temp_directory_path().string());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        check(threw, "a folder is refused");
    }
    std::printf("%s\n", failed ? "gguf-check FAILED" : "gguf-check passed");
    return failed ? 1 : 0;
}
