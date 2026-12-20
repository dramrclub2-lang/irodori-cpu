#pragma once

#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace irodori {

// ggml's GGUF writer (gguf_write_to_file()) byte for byte, for the keys a voice file has, so that a file of either
// program is the other's for the same latent.
class GgufWriter {
public:
    void str(const std::string & key, const std::string & v) {
        kv(key, kString);
        put_string(v);
    }
    void u32(const std::string & key, uint32_t v) {
        kv(key, kU32);
        put(v);
    }
    void f32(const std::string & key, float v) {
        kv(key, kF32);
        put(v);
    }
    void boolean(const std::string & key, bool v) {
        kv(key, kBool);
        put((int8_t) v);
    }
    template <typename T> void array(const std::string & key, uint32_t type, const std::vector<T> & v) {
        kv(key, kArray);
        put(type);
        put((uint64_t) v.size());
        for (const T & x : v) put(x);
    }

    void tensor(const std::string & name, const void * data, int64_t ne0, int64_t ne1 = 0) {
        append(tensors_, (uint64_t) name.size());
        tensors_ += name;
        append(tensors_, (uint32_t) (ne1 ? 2 : 1));
        append(tensors_, ne0);
        if (ne1) append(tensors_, ne1);
        append(tensors_, (uint32_t) 0);  // F32
        append(tensors_, (uint64_t) data_.size());
        data_.append(static_cast<const char *>(data), ne0 * (ne1 ? ne1 : 1) * sizeof(float));
        pad(data_);
        tensor_count_++;
    }

    void write(const std::string & path) const {
        std::string out = "GGUF";
        append(out, (uint32_t) 3);
        append(out, tensor_count_);
        append(out, count_);
        out += kvs_;
        out += tensors_;
        pad(out);
        std::ofstream f(path, std::ios::binary);
        f.write(out.data(), (std::streamsize) out.size());
        f.write(data_.data(), (std::streamsize) data_.size());
        f.close();
        if (!f) throw std::runtime_error("cannot write " + path);
    }

    static constexpr uint32_t kI32 = 5, kF32 = 6;

private:
    static constexpr uint32_t kU32 = 4, kBool = 7, kString = 8, kArray = 9;
    static constexpr size_t kAlignment = 32;

    template <typename T> static void append(std::string & s, T v) { s.append(reinterpret_cast<const char *>(&v), sizeof v); }
    static void pad(std::string & s) { s.append((kAlignment - s.size() % kAlignment) % kAlignment, '\0'); }
    template <typename T> void put(T v) { append(kvs_, v); }
    void put_string(const std::string & v) {
        put((uint64_t) v.size());
        kvs_ += v;
    }
    void kv(const std::string & key, uint32_t type) {
        put_string(key);
        put(type);
        count_++;
    }

    std::string kvs_, tensors_, data_;
    int64_t count_ = 0, tensor_count_ = 0;
};

}  // namespace irodori
