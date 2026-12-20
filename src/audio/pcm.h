#pragma once

#include <string>
#include <vector>

namespace irodori {

std::vector<float> upsample_24k(const std::vector<float> & input, size_t samples);

class PcmEncoder {
public:
    explicit PcmEncoder(int sample_rate, int input_rate = 48000);
    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    void decimate(std::string & out);
    std::vector<float> pending_;
};

}  // namespace irodori
