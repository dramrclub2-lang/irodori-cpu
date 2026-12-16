#pragma once

#include <cstdio>
#include <memory>
#include <variant>

#include "audio/flac.h"
#include "audio/opus.h"
#include "audio/pcm.h"
#include "http.h"

namespace irodori {

class SpeechOutput {
public:
    SpeechOutput(http::Reply & reply, const std::string & format, int rate, bool sse, uint64_t seed);
    void write(const float * samples, size_t n);
    void finish();

private:
    using Encoder = std::variant<PcmEncoder, FlacEncoder, audio::OpusEncoder>;
    Encoder select(const std::string & format);
    void send(std::string & bytes);

    http::Reply & reply_;
    const int rate_;
    const bool sse_, wav_;
    const uint64_t seed_;
    std::string type_;
    Encoder encoder_;
    bool started_ = false;
    uint64_t samples_ = 0;
    std::string buffered_;
    std::unique_ptr<FILE, decltype(&std::fclose)> file_{nullptr, std::fclose};
};

}  // namespace irodori
