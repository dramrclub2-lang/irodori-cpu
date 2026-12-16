#pragma once

#include "audio/mp3-tables.h"

namespace irodori::audio::mp3 {

struct GranuleData;

class AttackDetector {
public:
    // The PQMF delays the MDCT center by 240 samples. The next 576-sample
    // interval starts 288 - 240 samples into the queued granule.
    static constexpr int kOffset = kSamplesPerGranule / 2 - 240;
    bool analyze(const float * queued);

private:
    float previous_ = 0;
    float average_ = 0;
};

void shape_noise(const float * xr, int sr_index, int bitrate_kbps, GranuleData & gr);

}  // namespace irodori::audio::mp3
