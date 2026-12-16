#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace irodori {

class FlacEncoder {
public:
    explicit FlacEncoder(int sample_rate);
    void write(const float * samples, size_t n, std::string & out);
    void finish(std::string & out);

private:
    void header(std::string & out);
    void frame(std::string & out);

    bool started_ = false;
    uint32_t number_ = 0;
    std::vector<int16_t> block_;
};

}  // namespace irodori
