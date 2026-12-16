#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace irodori {

// A WAVE file's samples as float, channels interleaved, scaled as torchaudio.load() scales them (speech.cpp's reader).
struct Wav {
    int sample_rate = 0;
    int channels = 0;
    std::vector<float> samples;

    std::vector<float> mono() const;
};

// 16-, 24- or 32-bit integer PCM or 32-bit float; anything else throws.
Wav read_wav(const std::string & path);

// A WAVE file's bytes, as read_wav() reads a file; its messages call it `name`.
Wav parse_wav(const std::string & bytes, const std::string & name);

inline int16_t pcm16(float s) {
    return (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, s)) * 32767.0f);
}

// UINT32_MAX marks unknown lengths on a non-seekable stream.
std::string wav_header(int sample_rate, uint32_t bytes);

// Mono 16-bit PCM, clipped to [-1, 1].
void write_wav(const std::string & path, const std::vector<float> & samples, int sample_rate);

}  // namespace irodori
