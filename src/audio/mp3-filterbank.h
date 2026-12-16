#pragma once

#include "audio/mp3-tables.h"

namespace irodori::audio::mp3 {

// MPEG-1 Layer III hybrid analysis filterbank (32-band PQMF + 36/12-point MDCT + alias reduction).
class Filterbank {
public:
    Filterbank();

    // Transform 576 mono PCM samples into 576 MDCT lines in bitstream order
    // (subband-major for normal/start/stop, scalefactor-band/window reordered for short).
    void analyze(const float * pcm, int block_type, int sr_index, float * xr);

private:
    void polyphase_step(const float * pcm32, float * sb32);

    float fifo_[512]{};
    int fifo_off_ = 0;
    float prev_sb_[kSubbands][18]{};

    float dct_even_[16][16]{};
    float dct_odd_[16][16]{};
    float win_[4][36]{};
    float win_short_[12]{};
    float mdct36_[36][18]{};
    float mdct12_[6][12]{};
    float alias_cs_[8]{};
    float alias_ca_[8]{};
};

}  // namespace irodori::audio::mp3
