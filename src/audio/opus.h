#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace irodori::audio {

class OpusEncoder {
public:
    // Mono, 48000 Hz, 16 to 256 kbps on average, the Ogg pages included. Both calls append whole pages.
    explicit OpusEncoder(int sample_rate, int bitrate_kbps = 64);
    OpusEncoder(OpusEncoder &&) noexcept;
    ~OpusEncoder();
    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    class Packets;
    void packet(bool last, std::string & out);
    void page(unsigned flags, uint64_t granule, std::string & out);

    std::unique_ptr<Packets> packets_;
    bool finished_ = false;
    uint64_t samples_ = 0, frames_ = 0;
    int page_size_ = 1, waiting_ = 0;  // Packets a page takes, and those on the page being filled.
    uint32_t serial_ = 0, sequence_ = 0;
    std::string lacing_, payload_;
};

}  // namespace irodori::audio
