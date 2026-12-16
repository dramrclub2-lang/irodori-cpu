#pragma once

#include <cstdint>

namespace irodori::audio {
class BitWriter;
}

namespace irodori::audio::mp3 {

struct HuffTable {
    int xlen;                // Table dimension (0 for unused, 2..16 for active)
    int linbits;             // Number of escape bits when |x| or |y| >= 15
    const uint8_t * hlen;    // Code lengths [xlen * xlen]
    const uint16_t * hcod;   // Codewords [xlen * xlen]
};

extern const HuffTable kHuffTables[32];
extern const uint8_t kQuadLenA[16];
extern const uint16_t kQuadCodA[16];

struct HuffChoice {
    int big_values = 0;       // Pairs in big_values region (2 * big_values lines)
    int count1 = 0;           // Quads in count1 region (4 * count1 lines)
    int table_select[3] = {0, 0, 0};
    int region0_count = 0;
    int region1_count = 0;
    int count1_table = 0;     // 0 = A, 1 = B
    int bits = 0;             // Total Huffman bits (part3)
};

// Choose optimal big_values/count1 split, region counts, and Huffman tables for 576 signed quantized lines.
HuffChoice choose_huffman(const int * ix, int block_type, int sr_index);

// Write the Huffman bitstream (part3) for 576 signed quantized lines; returns bits written.
int write_huffman(BitWriter & bw, const int * ix, const HuffChoice & choice, int block_type, int sr_index);

}  // namespace irodori::audio::mp3
