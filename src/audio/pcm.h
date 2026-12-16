#pragma once

#include <string>
#include <vector>

namespace irodori {

class PcmEncoder {
public:
    explicit PcmEncoder(int sample_rate);
    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    void decimate(std::string & out);
    static constexpr size_t radius = 127;
    std::vector<float> pending_;
};

}  // namespace irodori
