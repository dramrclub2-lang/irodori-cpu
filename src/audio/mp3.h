#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace irodori::audio {

// MPEG-1 Layer III (MP3) constant-bitrate mono encoder.
class Mp3Encoder {
public:
    static constexpr int kDefaultBitrateKbps = 128;

    Mp3Encoder(int sample_rate, int bitrate_kbps = kDefaultBitrateKbps);
    ~Mp3Encoder();
    Mp3Encoder(Mp3Encoder &&) noexcept;
    Mp3Encoder & operator=(Mp3Encoder &&) noexcept;
    Mp3Encoder(const Mp3Encoder &) = delete;
    Mp3Encoder & operator=(const Mp3Encoder &) = delete;

    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace irodori::audio
