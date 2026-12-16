// usage: opus-check <speech.wav>...    Set FFMPEG to use a particular ffmpeg executable.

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

void verify(std::string_view data, size_t samples, int bitrate) {
    uint64_t serial = 0, skip = 0, frames = 0;
    size_t sequence = 0;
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
                check(length && uint8_t(packet[0]) == 0xf8, "expected one mono fullband 20 ms frame");
                check(length == (bitrate * 5 + frames % 2) / 2, "wrong packet size");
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

void complete_pages(std::string_view output) {
    while (!output.empty()) {
        check(output.size() >= 27 && output.substr(0, 4) == "OggS", "write split a page header");
        const size_t segments = uint8_t(output[26]);
        size_t size = 27 + segments;
        check(size <= output.size(), "write split the segment table");
        for (size_t i = 0; i < segments; ++i) size += uint8_t(output[27 + i]);
        check(size <= output.size(), "write split a page body");
        output.remove_prefix(size);
    }
}

std::string encode(const Samples & input, int bitrate, size_t chunk, bool streaming = false) {
    irodori::audio::OpusEncoder encoder(48000, bitrate);
    std::string output;
    for (size_t i = 0; i < input.size(); i += chunk) {
        const size_t start = output.size();
        encoder.write(input.data() + i, std::min(chunk, input.size() - i), output);
        if (streaming && start != output.size()) complete_pages(std::string_view(output).substr(start));
    }
    if (streaming && input.size() >= 9600) check(!output.empty(), "no pages during synthesis");
    encoder.finish(output);
    return output;
}

Samples decode(const Scratch & scratch, const std::string & stream, size_t samples) {
    const auto file = scratch.dir / "audio.opus", pcm = scratch.dir / "decoded.raw", errors = scratch.dir / "errors";
    {
        std::ofstream out(file, std::ios::binary);
        out << stream;
        out.close();
        check(bool(out), "cannot write Opus file");
    }
    const char * program = std::getenv("FFMPEG");
    if (!program) program = "ffmpeg";
    const pid_t child = fork();
    check(child >= 0, "fork failed");
    if (!child) {
        if (!std::freopen(errors.c_str(), "w", stderr)) _exit(126);
        execlp(program, program, "-nostdin", "-v", "error", "-xerror", "-err_detect", "explode", "-y",
               "-c:a", "opus", "-i", file.c_str(), "-f", "f32le", pcm.c_str(), (char *) nullptr);
        _exit(127);
    }
    int status;
    pid_t pid;
    do {
        pid = waitpid(child, &status, 0);
    } while (pid < 0 && errno == EINTR);
    std::ifstream log(errors);
    const std::string message((std::istreambuf_iterator<char>(log)), std::istreambuf_iterator<char>());
    check(pid == child && WIFEXITED(status) && !WEXITSTATUS(status) && message.empty(), "ffmpeg failed: " + message);
    // The Ogg demuxer applies pre-skip and end trim. Searching for a better lag would hide timing errors.
    check(fs::file_size(pcm) == samples * sizeof(float), "decoded sample count differs from input");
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

// On five speech.cpp samples (Apple M5, 2026-12-16) the minima were 19.85/18.82, 27.05/26.51
// and 32.48/31.71 dB. Leave about 3 dB for different voices and quantization decisions.
// The sweep reached 28/34 to 41/43 dB. An impulse loses 1/6 of its power above the 20 kHz
// cutoff even with perfect in-band coding, so the click bounds follow the measured 4.4 to 7.5 dB.
constexpr Rate rates[] = {
    {32, {17, 16}, {24, 29}, {3, 3}},
    {64, {24, 23}, {36, 38}, {5, 6}},
    {96, {29, 28}, {36, 38}, {6, 6}}
};

Samples round_trip(const Scratch & scratch, const Samples & input, int kbps, double * time = nullptr) {
    const auto stream = encode(input, kbps, input.size());
    verify(stream, input.size(), kbps);
    for (size_t chunk : {1, 7, 960, 4096}) {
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
        // Exercise the extra frame needed past 840 samples, and the zero lace after a 255-byte packet.
        for (int size : {0, 1, 119, 120, 839, 840, 841, 959, 960, 961, 1800, 1801, 4096}) {
            const int rate = size % 2 ? 102 : 103;
            const auto stream = encode(Samples(sweep.begin(), sweep.begin() + size), rate, 7);
            verify(stream, size, rate);
            decode(scratch, stream, size);
        }

        bool ok = true;
        for (const auto & rate : rates) {
            const auto silence = round_trip(scratch, Samples(48000), rate.kbps);
            double peak = 0;
            for (float v : silence) peak = std::max(peak, std::abs(double(v)));
            std::printf("%3d kbps  silence  peak %.3g\n", rate.kbps, peak);
            check(peak < 1e-6, "noise in silent stream");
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
