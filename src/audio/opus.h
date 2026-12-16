#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace irodori::audio {

class OpusEncoder {
public:
    // Mono, 48000 Hz, 16 to 256 kbps before Ogg framing. Both calls append whole pages.
    explicit OpusEncoder(int sample_rate, int bitrate_kbps = 64);
    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    void packet(int padding, bool last, std::string & out);
    void page(unsigned flags, uint64_t granule, std::string & out);

    int bitrate_, filled_ = 0;
    float previous_ = 0;
    std::array<float, 120 + 960> input_{};
    std::array<float, 21> energy_{};
    bool finished_ = false, intra_ = true;
    uint64_t frames_ = 0;
    uint32_t serial_ = 0, sequence_ = 0;
    std::string lacing_, payload_;
};

}  // namespace irodori::audio
