#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

#include "wav.h"

namespace irodori::test {

struct AudioScore {
    int delay = 0;
    double gain = 0.0;
    double snr = -INFINITY;
    double seg_snr = -INFINITY;
    double pre_echo_db = INFINITY;
};

inline std::string find_tool(const char * name, const char * homebrew_path) {
    if (std::filesystem::exists(homebrew_path)) return homebrew_path;
    const char * path_env = std::getenv("PATH");
    if (!path_env) return {};
    std::string dirs(path_env);
    size_t start = 0;
    while (start <= dirs.size()) {
        const size_t colon = dirs.find(':', start);
        const std::string dir = dirs.substr(start, colon == std::string::npos ? std::string::npos : colon - start);
        if (!dir.empty()) {
            const std::string cand = dir + "/" + name;
            if (access(cand.c_str(), X_OK) == 0) return cand;
        }
        if (colon == std::string::npos) break;
        start = colon + 1;
    }
    return {};
}

inline int run_cmd(const std::vector<std::string> & args, std::string & err_out) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return -1;
    const pid_t pid = fork();
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        std::vector<char *> argv;
        argv.reserve(args.size() + 1);
        for (const auto & s : args) argv.push_back(const_cast<char *>(s.c_str()));
        argv.push_back(nullptr);
        execv(argv[0], argv.data());
        _exit(127);
    }
    close(pipefd[1]);
    err_out.clear();
    char buf[512];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) err_out.append(buf, static_cast<size_t>(n));
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

inline bool ffmpeg_has_decoder(const std::string & ffmpeg, const char * codec) {
    std::string out;
    if (run_cmd({ffmpeg, "-hide_banner", "-decoders"}, out) != 0) return false;
    return out.find(std::string(" ") + codec + " ") != std::string::npos;
}

inline void write_bytes(const std::string & path, const std::string & data) {
    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

inline std::vector<float> decode_ffmpeg(const std::string & ffmpeg,
                                        const char * codec,
                                        const std::string & in_path,
                                        const std::string & wav_path,
                                        std::string & err) {
    std::vector<std::string> args = {ffmpeg, "-v", "error", "-y"};
    if (codec) {
        args.push_back("-c:a");
        args.push_back(codec);
    }
    args.insert(args.end(), {"-i", in_path, "-c:a", "pcm_f32le", wav_path});
    if (run_cmd(args, err) != 0) return {};
    return read_wav(wav_path).mono();
}

inline std::vector<float> decode_lame(const std::string & lame,
                                      const std::string & mp3_path,
                                      const std::string & wav_path,
                                      std::string & err) {
    if (run_cmd({lame, "--quiet", "--decode", mp3_path, wav_path}, err) != 0) return {};
    return read_wav(wav_path).mono();
}

inline AudioScore align_and_score(const std::vector<float> & ref,
                                  const std::vector<float> & dec,
                                  const std::vector<size_t> & click_positions = {}) {
    AudioScore s;
    const size_t n = ref.size();
    if (dec.size() < n) return s;

    const int max_d = std::min<int>(3500, static_cast<int>(dec.size() - n));
    int best_d = 0;
    double best_corr = -1e30;
    for (int d = 0; d <= max_d; d++) {
        double c = 0.0;
        for (size_t i = 0; i < n; i += 4) c += static_cast<double>(ref[i]) * dec[i + static_cast<size_t>(d)];
        if (c > best_corr) {
            best_corr = c;
            best_d = d;
        }
    }
    int refined = best_d;
    best_corr = -1e30;
    for (int d = std::max(0, best_d - 8); d <= std::min(max_d, best_d + 8); d++) {
        double c = 0.0;
        for (size_t i = 0; i < n; i++) c += static_cast<double>(ref[i]) * dec[i + static_cast<size_t>(d)];
        if (c > best_corr) {
            best_corr = c;
            refined = d;
        }
    }

    double sig = 0.0, err = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double r = ref[i];
        const double y = dec[i + static_cast<size_t>(refined)];
        sig += r * r;
        err += (y - r) * (y - r);
    }
    s.delay = refined;
    s.gain = sig > 0.0 ? best_corr / sig : 0.0;
    s.snr = 10.0 * std::log10(sig / std::max(err, 1e-30));

    // Segmental SNR over 20 ms (960-sample) frames with active signal > -40 dBFS.
    double seg_sum = 0.0;
    int seg_cnt = 0;
    for (size_t p = 0; p + 960 <= n; p += 960) {
        double fs = 0.0, fe = 0.0;
        for (size_t i = 0; i < 960; i++) {
            const double r = ref[p + i];
            const double y = dec[p + i + static_cast<size_t>(refined)];
            fs += r * r;
            fe += (y - r) * (y - r);
        }
        if (fs > 1e-4 * 960.0) {
            seg_sum += 10.0 * std::log10(fs / std::max(fe, 1e-30));
            seg_cnt++;
        }
    }
    s.seg_snr = seg_cnt > 0 ? seg_sum / seg_cnt : s.snr;

    if (!click_positions.empty()) {
        double pre_e = 0.0;
        for (size_t p : click_positions) {
            for (size_t i = p - 480; i < p - 24; i++) {
                const double y = dec[i + static_cast<size_t>(refined)];
                pre_e += y * y;
            }
        }
        s.pre_echo_db = 10.0 * std::log10(sig / std::max(pre_e, 1e-30));
    }
    return s;
}

}  // namespace irodori::test
