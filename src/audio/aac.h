#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace irodori::audio {

// ISO/IEC 13818-7 / 14496-3 AAC-LC mono encoder framed in ADTS.
class AacEncoder {
public:
    static constexpr int kDefaultBitrateKbps = 96;

    AacEncoder(int sample_rate, int bitrate_kbps = kDefaultBitrateKbps);
    ~AacEncoder();
    AacEncoder(AacEncoder &&) noexcept;
    AacEncoder & operator=(AacEncoder &&) noexcept;
    AacEncoder(const AacEncoder &) = delete;
    AacEncoder & operator=(const AacEncoder &) = delete;

    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace irodori::audio
