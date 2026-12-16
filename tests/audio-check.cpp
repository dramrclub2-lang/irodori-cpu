// Checks the MP3 and AAC-LC encoders against external decoders (ffmpeg, plus lame --decode and AudioToolbox aac_at
// where available): DSP/table invariants, chunk-size invariance, synthetic signals
// (silence, sine sweep, clicks), real speech WAVs (resampled to 48 kHz if needed), additional sample rates, and
// single-threaded encoding speed.
//
// usage: audio-check [speech.wav ...]

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>

#include "audio-eval.h"
#include "audio/aac-huffman.h"
#include "audio/aac.h"
#include "audio/bitwriter.h"
#include "audio/fft.h"
#include "audio/mp3-huffman.h"
#include "audio/mp3-tables.h"
#include "audio/mp3.h"
#include "resample.h"
#include "wav.h"

using namespace irodori;
using namespace irodori::audio;
using namespace irodori::test;

namespace {

constexpr int kRate = 48000;
constexpr double kPi = 3.14159265358979323846;

struct Bound {
    int bitrate_kbps;
    double snr_db;
    double seg_snr_db;
};

// Bounds set from what MPEG-1 Layer III and AAC-LC reach on 48 kHz mono speech and test signals with a safety margin
// that still catches filterbank, Huffman, scalefactor, TNS, or window-switching regressions (measured 2026-12-16).
constexpr Bound kMp3SpeechBounds[] = {
    {64, 22.0, 22.0},
    {96, 26.0, 27.0},
    {128, 30.0, 32.0},
    {192, 37.0, 39.0},
};

constexpr Bound kAacSpeechBounds[] = {
    {48, 20.0, 20.0},
    {64, 23.0, 23.0},
    {96, 27.0, 28.0},
    {128, 30.0, 31.0},
};

bool check_tables_and_mdct() {
    // 1. Verify fast MDCT matches direct cosine sum for N=256 and N=2048.
    for (size_t n : {256ul, 2048ul}) {
        Mdct mdct(n);
        std::vector<float> z(n);
        for (size_t i = 0; i < n; i++) z[i] = std::sin(0.13f * static_cast<float>(i)) + 0.3f * std::cos(0.41f * static_cast<float>(i));
        std::vector<float> got(n / 2);
        mdct.forward(z.data(), got.data());
        double sig = 0.0, err = 0.0;
        const double n0 = static_cast<double>(n) * 0.25 + 0.5;
        for (size_t k = 0; k < n / 2; k++) {
            double ref = 0.0;
            for (size_t i = 0; i < n; i++) {
                ref += static_cast<double>(z[i]) * std::cos(2.0 * kPi / n * (i + n0) * (k + 0.5));
            }
            ref *= 2.0;
            sig += ref * ref;
            err += (got[k] - ref) * (got[k] - ref);
        }
        const double d = 10.0 * std::log10(sig / std::max(err, 1e-30));
        if (d < 105.0) {
            std::printf("MDCT(%zu) mismatch: SNR %.1f dB  FAIL\n", n, d);
            return false;
        }
    }

    // 2. Verify Kraft sum == 1.0 for every active MP3 and AAC Huffman codebook.
    auto check_kraft = [](const char * label, const uint8_t * lens, int count) {
        double sum = 0.0;
        for (int i = 0; i < count; i++) sum += std::ldexp(1.0, -static_cast<int>(lens[i]));
        if (std::fabs(sum - 1.0) > 1e-9) {
            std::printf("Huffman %s Kraft sum %.12f != 1.0  FAIL\n", label, sum);
            return false;
        }
        return true;
    };
    if (!check_kraft("MP3 quad A", mp3::kQuadLenA, 16)) return false;
    for (int t = 1; t < 32; t++) {
        const auto & tbl = mp3::kHuffTables[t];
        if (tbl.xlen == 0) continue;
        if (!check_kraft(("MP3 table " + std::to_string(t)).c_str(), tbl.hlen, tbl.xlen * tbl.xlen)) return false;
    }
    if (!check_kraft("AAC scalefactor", aac::kSfHuffLen, 121)) return false;
    for (int cb = 1; cb <= 11; cb++) {
        const auto & book = aac::kCodebooks[cb];
        if (!check_kraft(("AAC CB " + std::to_string(cb)).c_str(), book.len, book.size)) return false;
    }
    // The first band requires escapes. Smaller books must still compete on the rest.
    const int widths[] = {0, 4, 8, 12, 16, 20};
    const int group[] = {1};
    int q[20] = {24, -16, 1, 0};
    std::fill(q + 4, q + 20, 1);
    const auto plan = aac::plan_sections(q, false, 1, group, 5, widths);
    aac::SectionPlan split;
    split.max_sfb = 5;
    split.num_sec[0] = 2;
    split.sec[0][0] = {11, 0, 1};
    split.sec[0][1] = {2, 1, 5};
    auto size = [&](const aac::SectionPlan & sections) {
        BitWriter bits;
        aac::write_section_data(bits, sections, false);
        aac::write_spectral_data(bits, sections, q, group, widths);
        return static_cast<int>(bits.bit_pos());
    };
    if (size(plan) != plan.section_bits + plan.spectral_bits || size(plan) > size(split)) {
        std::printf("AAC section cost disagrees with the writer or exceeds a valid split  FAIL\n");
        return false;
    }
    std::printf("tables & MDCT invariants: ok\n");
    return true;
}

template <typename Enc>
std::string encode_with_chunk(const std::vector<float> & x, int sr, int br, size_t chunk) {
    Enc enc(sr, br);
    std::string out;
    for (size_t pos = 0; pos < x.size(); pos += chunk) {
        enc.write(x.data() + pos, std::min(chunk, x.size() - pos), out);
    }
    enc.finish(out);
    return out;
}

bool valid_mp3_frames(const std::string & data, int bitrate, size_t samples) {
    const size_t frame_size = 144000 * bitrate / kRate;
    if (data.size() % frame_size || data.size() / frame_size * 1152 < samples) return false;
    size_t slots = 0, used = 0;
    for (size_t pos = 0; pos < data.size(); pos += frame_size) {
        const auto * frame = reinterpret_cast<const unsigned char *>(data.data() + pos);
        if (frame[0] != 0xff || (frame[1] & 0xfe) != 0xfa || (frame[2] & 0x0e) != 0x04 || (frame[3] >> 6) != 3)
            return false;
        const int index = frame[2] >> 4;
        if (index == 15 || mp3::kBitrates[index] != bitrate) return false;
        const size_t header = (frame[1] & 1) ? 4 : 6;
        const auto * side = frame + header;
        auto bits = [&](int start, int count) {
            size_t result = 0;
            for (int i = start; i < start + count; ++i) result = 2 * result + ((side[i / 8] >> (7 - i % 8)) & 1);
            return result;
        };
        // main_data_begin counts bytes backwards through the audio slots.
        // Neither granule may reuse previous audio or borrow from a future frame.
        const size_t back = bits(0, 9) * 8;
        if (back > slots - used) return false;
        used = slots - back + bits(18, 12) + bits(18 + 59, 12);
        slots += (frame_size - header - 17) * 8;
        if (used > slots) return false;
    }
    return true;
}

bool check_mp3_stream(const std::vector<float> & sig) {
    for (int br : {64, 96, 128}) {
        const auto whole = encode_with_chunk<Mp3Encoder>(sig, kRate, br, sig.size());
        if (!valid_mp3_frames(whole, br, sig.size())) {
            std::printf("MP3 %dk invalid frame or reservoir offset  FAIL\n", br);
            return false;
        }
        for (size_t ch : {1ul, 7ul, 1152ul, 4096ul}) {
            if (encode_with_chunk<Mp3Encoder>(sig, kRate, br, ch) != whole) {
                std::printf("MP3 %dk chunk=%zu differs from whole write  FAIL\n", br, ch);
                return false;
            }
        }
    }
    return true;
}

bool check_aac_stream(const std::vector<float> & sig) {
    for (int br : {64, 96, 128}) {
        const auto whole = encode_with_chunk<AacEncoder>(sig, kRate, br, sig.size());
        for (size_t chunk : {1ul, 7ul, 1024ul, 1152ul, 4096ul}) {
            AacEncoder encoder(kRate, br);
            std::string bytes;
            size_t pos = 0, frames = 0;
            auto consume = [&] {
                if (whole.compare(pos, bytes.size(), bytes) != 0) return false;
                pos += bytes.size();
                for (size_t i = 0; i < bytes.size(); ++frames) {
                    const auto * p = reinterpret_cast<const unsigned char *>(bytes.data() + i);
                    if (bytes.size() - i < 7 || p[0] != 0xff || (p[1] & 0xf6) != 0xf0) return false;
                    const int profile = (p[2] >> 6) + 1;
                    const int rate_index = (p[2] >> 2) & 15;
                    const int channels = ((p[2] & 1) << 2) | (p[3] >> 6);
                    if (profile != 2 || rate_index != 3 || channels != 1 || (p[6] & 3) != 0) return false;
                    const size_t header = (p[1] & 1) ? 7 : 9;
                    const size_t length = ((p[3] & 3) << 11) | (p[4] << 3) | (p[5] >> 5);
                    if (length <= header || length > bytes.size() - i || length - header > 6144 / 8) return false;
                    i += length;
                }
                bytes.clear();
                return true;
            };
            for (size_t i = 0; i < sig.size(); i += chunk) {
                encoder.write(sig.data() + i, std::min(chunk, sig.size() - i), bytes);
                if (!bytes.empty() && !consume()) return false;
            }
            if (sig.size() >= kRate && !frames) return false;
            encoder.finish(bytes);
            if (!consume() || pos != whole.size() || frames * 1024 < sig.size() + 1024) return false;
        }
    }
    return true;
}

bool check_chunk_invariance(const std::vector<float> & sig) {
    bool ok = check_mp3_stream(sig);
    for (size_t n : {1ul, 575ul, 576ul, 577ul, 1151ul, 1152ul, 1153ul}) {
        std::vector<float> burst(n);
        burst.back() = 0.5f;
        ok = check_mp3_stream(burst) && ok;
    }
    bool aac_ok = check_aac_stream(sig) && check_aac_stream(std::vector<float>(4097));
    for (size_t n : {1ul, 7ul, 1023ul, 1024ul, 1025ul, 2047ul, 2048ul, 2049ul}) {
        std::vector<float> burst(n);
        burst.back() = 0.5f;
        aac_ok = check_aac_stream(burst) && aac_ok;
    }
    if (!aac_ok) {
        std::printf("AAC write split a frame, changed bytes, or lost samples  FAIL\n");
        ok = false;
    }
    // Empty input must produce zero bytes and not throw.
    {
        Mp3Encoder m(kRate);
        AacEncoder a(kRate);
        std::string om, oa;
        m.finish(om);
        a.finish(oa);
        if (!om.empty() || !oa.empty()) {
            std::printf("empty input produced bytes  FAIL\n");
            ok = false;
        }
    }
    if (ok) std::printf("chunk invariance (1, 7, one frame, 4096 vs whole): ok\n");
    return ok;
}

std::vector<float> make_sweep(int sr, double seconds) {
    std::vector<float> out(static_cast<size_t>(sr * seconds));
    double phase = 0.0;
    for (size_t i = 0; i < out.size(); i++) {
        const double f = 100.0 * std::pow(130.0, static_cast<double>(i) / out.size());  // 100 Hz -> 13 kHz
        phase += 2.0 * kPi * f / sr;
        out[i] = static_cast<float>(0.5 * std::sin(phase));
    }
    return out;
}

std::vector<float> make_clicks(std::vector<size_t> & positions) {
    std::vector<float> out(kRate * 2, 0.0f);
    positions.clear();
    for (int k = 1; k <= 5; k++) {
        const size_t pos = static_cast<size_t>(k) * 14000;
        positions.push_back(pos);
        const int len = (k % 2 == 0) ? 24 : 96;  // Alternate 0.5 ms sharp and 2 ms bursts
        const float freq = (k % 2 == 0) ? 5000.0f : 3000.0f;
        for (int j = 0; j < len; j++) {
            const float env = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(kPi) * j / len));
            out[pos + static_cast<size_t>(j)] = 0.75f * env * std::sin(2.0f * static_cast<float>(kPi) * freq * j / kRate);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::string ffmpeg = find_tool("ffmpeg", "/opt/homebrew/bin/ffmpeg");
        if (ffmpeg.empty()) {
            std::fprintf(stderr, "error: ffmpeg not found on PATH or /opt/homebrew/bin/ffmpeg\n");
            return 2;
        }
        const std::string lame = find_tool("lame", "/opt/homebrew/bin/lame");
        const bool has_aac_at = ffmpeg_has_decoder(ffmpeg, "aac_at");
        std::printf("decoders: ffmpeg=%s, lame=%s, aac_at=%s\n",
                    ffmpeg.c_str(), lame.empty() ? "none" : lame.c_str(), has_aac_at ? "yes" : "no");

        const std::filesystem::path tmp =
            std::filesystem::temp_directory_path() / ("irodori-audio-check-" + std::to_string(getpid()));
        std::filesystem::create_directories(tmp);
        struct Cleanup {
            std::filesystem::path p;
            ~Cleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
        } cleanup{tmp};

        bool ok = check_tables_and_mdct();

        // Load real speech WAVs (resampling to 48 kHz if needed).
        struct NamedSignal {
            std::string name;
            std::vector<float> samples;
        };
        std::vector<NamedSignal> speeches;
        for (int a = 1; a < argc; a++) {
            const Wav w = read_wav(argv[a]);
            std::vector<float> mono = w.mono();
            if (w.sample_rate != kRate) mono = Resampler(w.sample_rate, kRate)(std::move(mono));
            speeches.push_back({std::filesystem::path(argv[a]).filename().string(), std::move(mono)});
        }

        const std::vector<float> silence(kRate * 3 / 2, 0.0f);
        const std::vector<float> sweep = make_sweep(kRate, 2.5);
        std::vector<size_t> click_pos;
        const std::vector<float> clicks = make_clicks(click_pos);

        ok = check_chunk_invariance(speeches.empty() ? sweep : speeches[0].samples) && ok;

        // 1. Silence check (MP3 + AAC, primary and secondary decoders).
        {
            const std::string mp3_p = (tmp / "silence.mp3").string();
            const std::string aac_p = (tmp / "silence.aac").string();
            const std::string wav_p = (tmp / "dec.wav").string();
            write_bytes(mp3_p, encode_with_chunk<Mp3Encoder>(silence, kRate, Mp3Encoder::kDefaultBitrateKbps, silence.size()));
            write_bytes(aac_p, encode_with_chunk<AacEncoder>(silence, kRate, AacEncoder::kDefaultBitrateKbps, silence.size()));

            auto check_sil = [&](const char * tag, const std::vector<float> & dec, const std::string & err) {
                float peak = 0.0f;
                for (float v : dec) peak = std::max(peak, std::fabs(v));
                const bool pass = !dec.empty() && peak < 1e-5f;
                std::printf("silence %-16s peak=%.2e%s\n", tag, peak, pass ? "" : "  FAIL");
                if (!pass && !err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
                return pass;
            };
            std::string err;
            ok = check_sil("MP3 [ffmpeg]", decode_ffmpeg(ffmpeg, "mp3", mp3_p, wav_p, err), err) && ok;
            if (!lame.empty()) ok = check_sil("MP3 [lame]", decode_lame(lame, mp3_p, wav_p, err), err) && ok;
            ok = check_sil("AAC [ffmpeg]", decode_ffmpeg(ffmpeg, "aac", aac_p, wav_p, err), err) && ok;
            if (has_aac_at) ok = check_sil("AAC [aac_at]", decode_ffmpeg(ffmpeg, "aac_at", aac_p, wav_p, err), err) && ok;
        }

        auto run_mp3_case = [&](const std::string & name, const std::vector<float> & sig, int br,
                                double snr_bound, double seg_bound, const std::vector<size_t> & cpos, bool check_alt) {
            const std::string data = encode_with_chunk<Mp3Encoder>(sig, kRate, br, sig.size());
            const std::string mp3_p = (tmp / "case.mp3").string();
            const std::string wav_p = (tmp / "dec.wav").string();
            write_bytes(mp3_p, data);
            std::string err;
            const auto dec = decode_ffmpeg(ffmpeg, "mp3", mp3_p, wav_p, err);
            const AudioScore s = align_and_score(sig, dec, cpos);
            const bool pre_ok = cpos.empty() || s.pre_echo_db >= 55.0;
            const bool pass = !dec.empty() && s.snr >= snr_bound && s.seg_snr >= seg_bound &&
                              s.gain > 0.98 && s.gain < 1.02 && pre_ok;
            std::printf("MP3 %3dk %-22s [ffmpeg] d=%4d gain=%.4f SNR=%5.2f (>=%4.1f) seg=%5.2f (>=%4.1f)%s%s\n",
                        br, name.c_str(), s.delay, s.gain, s.snr, snr_bound, s.seg_snr, seg_bound,
                        cpos.empty() ? "" : (" pre=" + std::to_string(static_cast<int>(s.pre_echo_db)) + "dB").c_str(),
                        pass ? "" : "  FAIL");
            if (!pass && !err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
            ok = ok && pass;

            if (check_alt && !lame.empty()) {
                const auto dec2 = decode_lame(lame, mp3_p, wav_p, err);
                const AudioScore s2 = align_and_score(sig, dec2, cpos);
                const bool pass2 = !dec2.empty() && s2.snr >= snr_bound && s2.seg_snr >= seg_bound;
                std::printf("MP3 %3dk %-22s [lame  ] d=%4d gain=%.4f SNR=%5.2f seg=%5.2f%s\n",
                            br, name.c_str(), s2.delay, s2.gain, s2.snr, s2.seg_snr, pass2 ? "" : "  FAIL");
                ok = ok && pass2;
            }
        };

        auto run_aac_case = [&](const std::string & name, const std::vector<float> & sig, int br,
                                double snr_bound, double seg_bound, const std::vector<size_t> & cpos, bool check_alt) {
            const std::string data = encode_with_chunk<AacEncoder>(sig, kRate, br, sig.size());
            const double kbps = static_cast<double>(data.size()) * 8.0 / 1000.0 / (static_cast<double>(sig.size()) / kRate);
            const std::string aac_p = (tmp / "case.aac").string();
            const std::string wav_p = (tmp / "dec.wav").string();
            write_bytes(aac_p, data);
            std::string err;
            const auto dec = decode_ffmpeg(ffmpeg, "aac", aac_p, wav_p, err);
            const AudioScore s = align_and_score(sig, dec, cpos);
            const bool pre_ok = cpos.empty() || s.pre_echo_db >= 55.0;
            const bool pass = !dec.empty() && s.snr >= snr_bound && s.seg_snr >= seg_bound &&
                              s.gain > 0.98 && s.gain < 1.02 && pre_ok;
            std::printf("AAC %3dk %-22s [ffmpeg] d=%4d gain=%.4f SNR=%5.2f (>=%4.1f) seg=%5.2f (>=%4.1f) [%5.1fk]%s%s\n",
                        br, name.c_str(), s.delay, s.gain, s.snr, snr_bound, s.seg_snr, seg_bound, kbps,
                        cpos.empty() ? "" : (" pre=" + std::to_string(static_cast<int>(s.pre_echo_db)) + "dB").c_str(),
                        pass ? "" : "  FAIL");
            if (!pass && !err.empty()) std::fprintf(stderr, "  %s\n", err.c_str());
            ok = ok && pass;

            if (check_alt && has_aac_at) {
                const auto dec2 = decode_ffmpeg(ffmpeg, "aac_at", aac_p, wav_p, err);
                const AudioScore s2 = align_and_score(sig, dec2, cpos);
                const bool pass2 = !dec2.empty() && s2.snr >= snr_bound && s2.seg_snr >= seg_bound;
                std::printf("AAC %3dk %-22s [aac_at] d=%4d gain=%.4f SNR=%5.2f seg=%5.2f%s\n",
                            br, name.c_str(), s2.delay, s2.gain, s2.snr, s2.seg_snr, pass2 ? "" : "  FAIL");
                ok = ok && pass2;
            }
        };

        // 2. Synthetic signals: sweep (100 Hz -> 13 kHz) and clicks (short blocks + TNS + pre-echo).
        std::printf("\n--- Synthetic signals (48 kHz mono) ---\n");
        for (int br : {64, 96, 128}) {
            run_mp3_case("sweep_100_13k", sweep, br, br == 64 ? 40.0 : 48.0, 60.0, {}, br == 128);
            run_mp3_case("clicks", clicks, br, 45.0, 45.0, click_pos, br == 128);
        }
        for (int br : {48, 64, 96, 128}) {
            run_aac_case("sweep_100_13k", sweep, br, br == 48 ? 35.0 : 42.0, 60.0, {}, br == 96);
            run_aac_case("clicks", clicks, br, 50.0, 50.0, click_pos, br == 96);
        }

        // 3. Additional sample rates (MP3 32/44.1 kHz, AAC 24/44.1 kHz).
        std::printf("\n--- Additional sample rates ---\n");
        for (int sr : {32000, 44100}) {
            std::vector<float> tone(static_cast<size_t>(sr));
            for (size_t i = 0; i < tone.size(); i++) tone[i] = 0.5f * std::sin(2.0f * static_cast<float>(kPi) * 1000.0f * i / sr);
            const std::string mp3_p = (tmp / "sr.mp3").string();
            const std::string wav_p = (tmp / "dec.wav").string();
            write_bytes(mp3_p, encode_with_chunk<Mp3Encoder>(tone, sr, 128, tone.size()));
            std::string err;
            const auto dec = decode_ffmpeg(ffmpeg, "mp3", mp3_p, wav_p, err);
            const AudioScore s = align_and_score(tone, dec);
            const bool pass = !dec.empty() && s.snr >= 60.0;
            std::printf("MP3 128k %5d Hz sine  SNR=%5.2f dB%s\n", sr, s.snr, pass ? "" : "  FAIL");
            ok = ok && pass;
        }
        for (int sr : {24000, 44100}) {
            std::vector<float> tone(static_cast<size_t>(sr));
            for (size_t i = 0; i < tone.size(); i++) tone[i] = 0.5f * std::sin(2.0f * static_cast<float>(kPi) * 1000.0f * i / sr);
            const std::string aac_p = (tmp / "sr.aac").string();
            const std::string wav_p = (tmp / "dec.wav").string();
            write_bytes(aac_p, encode_with_chunk<AacEncoder>(tone, sr, 96, tone.size()));
            std::string err;
            const auto dec = decode_ffmpeg(ffmpeg, "aac", aac_p, wav_p, err);
            const AudioScore s = align_and_score(tone, dec);
            const bool pass = !dec.empty() && s.snr >= 60.0;
            std::printf("AAC  96k %5d Hz sine  SNR=%5.2f dB%s\n", sr, s.snr, pass ? "" : "  FAIL");
            ok = ok && pass;
        }

        // 4. Real speech WAV files across bitrates.
        if (!speeches.empty()) {
            std::printf("\n--- Speech WAVs (48 kHz mono) ---\n");
            for (size_t idx = 0; idx < speeches.size(); idx++) {
                const auto & sp = speeches[idx];
                const bool alt = (idx == 0);
                for (const auto & b : kMp3SpeechBounds) {
                    run_mp3_case(sp.name, sp.samples, b.bitrate_kbps, b.snr_db, b.seg_snr_db, {}, alt && b.bitrate_kbps == 128);
                }
                for (const auto & b : kAacSpeechBounds) {
                    run_aac_case(sp.name, sp.samples, b.bitrate_kbps, b.snr_db, b.seg_snr_db, {}, alt);
                }
            }
        }

        // 5. Single-threaded encoding speed (audio seconds per wall second).
        std::printf("\n--- Encoding speed (1 thread, 48 kHz mono) ---\n");
        std::vector<float> bench_audio;
        if (!speeches.empty()) {
            for (const auto & sp : speeches) bench_audio.insert(bench_audio.end(), sp.samples.begin(), sp.samples.end());
        } else {
            for (int k = 0; k < 4; k++) bench_audio.insert(bench_audio.end(), sweep.begin(), sweep.end());
        }
        const double audio_sec = static_cast<double>(bench_audio.size()) / kRate;
        for (int br : {64, 96, 128}) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string out = encode_with_chunk<Mp3Encoder>(bench_audio, kRate, br, 4096);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("MP3 %3d kbps: %5.1f audio-s/s (%.2f s in %.3f s, %zu bytes)\n", br, audio_sec / dt, audio_sec, dt, out.size());
        }
        for (int br : {64, 96, 128}) {
            const auto t0 = std::chrono::steady_clock::now();
            std::string out = encode_with_chunk<AacEncoder>(bench_audio, kRate, br, 4096);
            const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("AAC %3d kbps: %5.1f audio-s/s (%.2f s in %.3f s, %zu bytes)\n", br, audio_sec / dt, audio_sec, dt, out.size());
        }

        std::printf(ok ? "\nok\n" : "\nFAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
