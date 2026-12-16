// Float32 on stdin in uneven pieces, encoded bytes on stdout for stream-check.py.
#include <cstdio>
#include <string>

#include "audio/flac.h"
#include "audio/pcm.h"

template <class Encoder> int encode(Encoder encoder) {
    float buf[8193];
    std::string bytes;
    for (size_t i = 0;; i++) {
        const size_t chunks[] = {1, 7, 253, 4096, 8193, 2};
        const size_t n = std::fread(buf, sizeof(float), chunks[i % 6], stdin);
        if (n == 0) break;
        encoder.write(buf, n, bytes);
        std::fwrite(bytes.data(), 1, bytes.size(), stdout);
        bytes.clear();
    }
    encoder.finish(bytes);
    std::fwrite(bytes.data(), 1, bytes.size(), stdout);
    return std::ferror(stdin) || std::ferror(stdout);
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const std::string format = argv[1];
    if (format == "flac") return encode(irodori::FlacEncoder(48000));
    if (format == "pcm") return encode(irodori::PcmEncoder(24000));
    if (format == "pcm48") return encode(irodori::PcmEncoder(48000));
    return 2;
}
