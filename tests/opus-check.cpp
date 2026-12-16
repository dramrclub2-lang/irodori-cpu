// usage: opus-check <speech.wav>...    Set FFMPEG to use a particular ffmpeg executable. Decodes every stream with
// ffmpeg's own decoder, and with libopus where ffmpeg has it.

#include "audio/opus.h"
#include "resample.h"
#include "wav.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using Samples = std::vector<float>;
namespace fs = std::filesystem;

void check(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

struct Scratch {
    fs::path dir;

    Scratch() {
        auto pattern = (fs::temp_directory_path() / "opus-check-XXXXXX").string();
        check(mkdtemp(pattern.data()) != nullptr, "cannot make temporary directory");
        dir = pattern;
    }
    ~Scratch() {
        std::error_code ec;
        fs::remove_all(dir, ec);
    }
};

uint64_t little(std::string_view s, size_t at, int bytes) {
    uint64_t value = 0;
    for (int i = bytes; i-- > 0;) value = 256 * value + uint8_t(s.at(at + i));
    return value;
}

uint32_t crc(std::string_view page) {
    uint32_t value = 0;
    for (size_t i = 0; i < page.size(); ++i) {
        const unsigned byte = i >= 22 && i < 26 ? 0 : uint8_t(page[i]);
        for (unsigned mask = 128; mask; mask >>= 1) {
            const bool feedback = bool(value >> 31) != bool(byte & mask);
            value <<= 1;
            if (feedback) value ^= 0x04c11db7;
        }
    }
    return value;
}

void verify(std::string_view data, size_t samples) {
    uint64_t serial = 0, skip = 0, frames = 0;
    size_t sequence = 0;
    int mode = 0;
    while (!data.empty()) {
        check(data.size() >= 27 && data.substr(0, 4) == "OggS" && data[4] == 0, "bad Ogg header");
        if (sequence == 0) serial = little(data, 14, 4);
        check(little(data, 14, 4) == serial && little(data, 18, 4) == sequence, "broken page sequence");
        const size_t segments = uint8_t(data[26]);
        size_t pos = 27 + segments, length = 0;
        check(segments && pos <= data.size(), "bad segment table");
        for (size_t i = 0; i < segments; ++i) {
            const int lace = uint8_t(data[27 + i]);
            length += lace;
            check(length <= data.size() - pos, "truncated packet");
            if (lace == 255) continue;
            const auto packet = data.substr(pos, length);
            if (sequence == 0) {
                check(segments == 1 && length == 19 && packet.substr(0, 8) == "OpusHead", "bad identification header");
                check(packet[8] == 1 && packet[9] == 1 && packet[18] == 0 && little(packet, 12, 4) == 48000,
                      "wrong channel mapping or sample rate");
                skip = little(packet, 10, 2);
            } else if (sequence == 1) {
                check(packet.substr(0, 8) == "OpusTags" && length >= 16 + little(packet, 8, 4), "bad comment header");
            } else {
                // One mono fullband 20 ms frame, of SILK and CELT or of CELT alone.
                check(length > 1 && length <= 1276, "wrong packet size");
                const int toc = uint8_t(packet[0]);
                check(toc == 0x78 || toc == 0xf8, "wrong mode");
                check(!frames || toc == mode, "the mode changes within the stream");
                mode = toc;
                ++frames;
            }
            pos += length;
            length = 0;
        }
        check(length == 0 && crc(data.substr(0, pos)) == little(data, 22, 4), "unfinished packet or bad CRC");
        const bool last = pos == data.size();
        check(data[5] == (last ? 4 : sequence == 0 ? 2 : 0), "wrong BOS, EOS or continuation flag");
        const auto granule = little(data, 6, 8);
        check(granule == (last ? samples + skip : frames * 960), "wrong granule position");
        if (last) check(granule <= frames * 960 && frames * 960 < granule + 960, "invalid end trim");
        data.remove_prefix(pos);
        ++sequence;
    }
    check(frames > 0, "no audio packets");
}

// Returns the samples the pages reach.
uint64_t complete_pages(std::string_view output) {
    uint64_t granule = 0;
    while (!output.empty()) {
        check(output.size() >= 27 && output.substr(0, 4) == "OggS", "write split a page header");
        const size_t segments = uint8_t(output[26]);
        size_t size = 27 + segments;
        check(size <= output.size(), "write split the segment table");
        for (size_t i = 0; i < segments; ++i) size += uint8_t(output[27 + i]);
        check(size <= output.size(), "write split a page body");
        granule = little(output, 6, 8);
        output.remove_prefix(size);
    }
    return granule;
}

std::string encode(const Samples & input, int bitrate, size_t chunk, bool streaming = false) {
    irodori::audio::OpusEncoder encoder(48000, bitrate);
    std::string output;
    uint64_t reached = 0;
    for (size_t i = 0; i < input.size(); i += chunk) {
        const size_t start = output.size();
        encoder.write(input.data() + i, std::min(chunk, input.size() - i), output);
        if (!streaming) continue;
        if (start != output.size()) reached = complete_pages(std::string_view(output).substr(start));
        check(reached + 48000 > i, "the stream falls a second behind its input");
    }
    encoder.finish(output);
    return output;
}

// Returns ffmpeg's messages, and its exit status in failed.
std::string run_ffmpeg(const Scratch & scratch, const fs::path & in, const fs::path & out, const char * decoder,
                       const char * messages, bool & failed) {
    const auto errors = scratch.dir / "errors";
    const char * program = std::getenv("FFMPEG");
    if (!program) program = "ffmpeg";
    const pid_t child = fork();
    check(child >= 0, "fork failed");
    if (!child) {
        if (!std::freopen(errors.c_str(), "w", stderr)) _exit(126);
        execlp(program, program, "-nostdin", "-v", messages, "-xerror", "-err_detect", "explode", "-y",
               "-c:a", decoder, "-i", in.c_str(), "-f", "f32le", out.c_str(), (char *) nullptr);
        _exit(127);
    }
    int status;
    pid_t pid;
    do {
        pid = waitpid(child, &status, 0);
    } while (pid < 0 && errno == EINTR);
    failed = pid != child || !WIFEXITED(status) || WEXITSTATUS(status);
    std::ifstream log(errors);
    return std::string((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
}

Samples decode(const Scratch & scratch, const std::string & stream, size_t samples) {
    const auto file = scratch.dir / "audio.opus", pcm = scratch.dir / "decoded.raw";
    {
        std::ofstream out(file, std::ios::binary);
        out << stream;
        out.close();
        check(bool(out), "cannot write Opus file");
    }
    static bool libopus = true;
    for (const char * decoder : {"libopus", "opus"}) {
        if (decoder[0] == 'l' && !libopus) continue;
        bool failed;  // ffmpeg warns of any output without samples.
        const auto message = run_ffmpeg(scratch, file, pcm, decoder, samples ? "warning" : "error", failed);
        if (failed && message.find("Unknown decoder") != std::string::npos) {
            std::puts("this ffmpeg has no libopus: decoding with its own decoder only");
            libopus = false;
            continue;
        }
        check(!failed && message.empty(), std::string("ffmpeg's ") + decoder + " failed: " + message);
        // The Ogg demuxer applies pre-skip and end trim. Searching for a better lag would hide timing errors.
        check(fs::file_size(pcm) == samples * sizeof(float), "decoded sample count differs from input");
    }
    Samples result(samples);
    std::ifstream in(pcm, std::ios::binary);
    if (samples) in.read(reinterpret_cast<char *>(result.data()), samples * sizeof(float));
    check(bool(in), "cannot read decoded samples");
    for (float v : result) if (!std::isfinite(v)) throw std::runtime_error("non-finite decoded sample");
    return result;
}

struct Score {
    double snr, segmental;
};

Score measure(const Samples & x, const Samples & y) {
    struct Energy { double signal = 0, error = 0; };
    std::vector<Energy> segments((x.size() + 959) / 960);
    Energy sum;
    double peak = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        const double error = double(y[i]) - x[i];
        auto & s = segments[i / 960];
        s.signal += double(x[i]) * x[i];
        s.error += error * error;
    }
    for (auto s : segments) {
        sum.signal += s.signal;
        sum.error += s.error;
        peak = std::max(peak, s.signal);
    }
    check(peak > 0, "expected a non-silent test signal");
    auto snr = [](Energy e) { return 10 * std::log10(e.signal / std::max(e.error, 1e-30)); };
    double total = 0;
    int active = 0;
    // Only the segmental mean excludes windows more than 50 dB below the loudest 20 ms.
    for (auto s : segments) {
        if (s.signal <= peak * 1e-5) continue;
        total += snr(s);
        ++active;
    }
    return {snr(sum), total / active};
}

double seconds(const Samples & input, int bitrate, const std::string & expected) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> times;
    for (double & t : times) {
        const auto start = Clock::now();
        const auto stream = encode(input, bitrate, 4096);
        t = std::chrono::duration<double>(Clock::now() - start).count();
        check(stream == expected, "unstable output between runs");
    }
    std::sort(times.begin(), times.end());
    return times[2];
}

struct Rate {
    int kbps;
    Score speech, sweep, clicks;
};

// About 3 dB under the least of twenty recordings and voices (2026-12-16: 14.77/17.30, 18.43/19.22 and 23.04/23.60 dB),
// the sweep (8.43/19.91, 29.00/31.64 and 33.14/35.75) and the clicks (1.55/2.00, 7.58/7.62 and 7.62/7.66), which lose 1/6
// of their power above the 20 kHz cutoff. The encoder spends bits where they are heard, so a better one may have less SNR.
// The sweep fell to -8 dB at 32 kbps when a steady tone made the decoders' roundings grow.
constexpr Rate rates[] = {
    {32, {11, 14}, {5, 17}, {1, 1}},
    {64, {15, 16}, {26, 28}, {5, 5}},
    {96, {20, 20}, {30, 32}, {5, 5}}
};

Samples round_trip(const Scratch & scratch, const Samples & input, int kbps, double * time = nullptr) {
    const auto stream = encode(input, kbps, input.size());
    verify(stream, input.size());
    for (size_t chunk : {1, 7, 960, 1152, 4096}) {
        check(encode(input, kbps, chunk, true) == stream, "stream changes with chunk size " + std::to_string(chunk));
    }
    if (time) *time += seconds(input, kbps, stream);
    return decode(scratch, stream, input.size());
}

bool test(const Scratch & scratch, const Samples & input, const std::string & name, const Rate & rate,
          Score bound, double * time = nullptr) {
    const Score s = measure(input, round_trip(scratch, input, rate.kbps, time));
    const bool ok = s.snr >= bound.snr && s.segmental >= bound.segmental;
    std::printf("%3d kbps  %-24s SNR %5.2f dB  segmental %5.2f dB%s\n", rate.kbps, name.c_str(),
                s.snr, s.segmental, ok ? "" : "  FAIL");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <speech.wav>...\n", argv[0]);
        return 2;
    }
    try {
        const Scratch scratch;
        Samples sweep(96000), clicks(96000);
        for (size_t i = 0; i < sweep.size(); ++i) {
            const double t = double(i) / 48000;
            sweep[i] = float(0.5 * std::sin(2 * 3.141592653589793 * t * (110 + 2800 * t)));
        }
        for (size_t i = 104; i < clicks.size(); i += 6343) clicks[i] = 0.9f;
        // Past 648 samples the pre-skip takes one more frame.
        for (int size : {0, 1, 2, 119, 120, 647, 648, 649, 959, 960, 961, 1608, 1609, 4096}) {
            const int rate = size % 2 ? 24 : 64;
            const auto stream = encode(Samples(sweep.begin(), sweep.begin() + size), rate, 7);
            verify(stream, size);
            decode(scratch, stream, size);
        }

        // Check packet lengths, piece boundaries and both decoders on either side of the switch from SILK.
        for (int kbps : {53, 54, 55, 56}) round_trip(scratch, sweep, kbps);

        bool ok = true;
        for (const auto & rate : rates) {
            const auto silence = round_trip(scratch, Samples(48000), rate.kbps);
            double peak = 0;
            for (float v : silence) peak = std::max(peak, std::abs(double(v)));
            std::printf("%3d kbps  silence  peak %.3g\n", rate.kbps, peak);
            check(peak < 0.5 / 32768, "noise in silent stream");  // It rounds to zeros in 16 bits.
            ok &= test(scratch, sweep, "sweep", rate, rate.sweep);
            ok &= test(scratch, clicks, "clicks", rate, rate.clicks);
            double time = 0, duration = 0;
            for (int i = 1; i < argc; ++i) {
                const auto wav = irodori::read_wav(argv[i]);
                auto input = wav.mono();
                if (wav.sample_rate != 48000) input = irodori::Resampler(wav.sample_rate, 48000)(std::move(input));
                duration += double(input.size()) / 48000;
                ok &= test(scratch, input, fs::path(argv[i]).stem().string(), rate, rate.speech, &time);
            }
            std::printf("one thread, %.3f s of speech in %.4f s, %.1fx real time\n", duration, time, duration / time);
        }
        std::puts(ok ? "ok" : "FAILED");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
