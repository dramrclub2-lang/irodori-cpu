#pragma once

#include <cstdio>
#include <memory>
#include <variant>

#include "audio/aac.h"
#include "audio/flac.h"
#include "audio/mp3.h"
#include "audio/opus.h"
#include "audio/pcm.h"
#include "http.h"

namespace irodori {

class SpeechOutput {
public:
    SpeechOutput(http::Reply & reply, const std::string & format, int rate, bool sse, uint64_t seed, bool native_pcm = false);
    void write(const float * samples, size_t n);
    void finish();

private:
    using Encoder = std::variant<PcmEncoder, FlacEncoder, audio::OpusEncoder, audio::Mp3Encoder, audio::AacEncoder>;
    Encoder select(const std::string & format);
    void send(std::string & bytes);

    http::Reply & reply_;
    const int rate_;
    const bool sse_, wav_, native_pcm_;
    const uint64_t seed_;
    std::string type_;
    Encoder encoder_;
    bool started_ = false;
    uint64_t samples_ = 0;
    std::string buffered_;
    // A deleter of its own: GCC warns that decltype(&std::fclose) drops fclose's attributes.
    struct Close {
        void operator()(FILE * f) const { std::fclose(f); }
    };
    std::unique_ptr<FILE, Close> file_;
};

}  // namespace irodori
