#pragma once

#include "audio/aac-tables.h"

namespace irodori::audio::aac {

struct PsychoResult {
    bool attack = false;
    int num_groups = 1;
    int group_len[kNumShortWindows]{};
    int scale_factor_grouping = 0;
};

class PsychoModel {
public:
    PsychoResult analyze(const float * pcm_2048);

private:
    float previous_ = 0;
    float average_ = 0;
};

}  // namespace irodori::audio::aac
