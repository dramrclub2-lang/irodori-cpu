#pragma once

#include <algorithm>
#include <map>
#include <string>
#include <vector>

#include "http.h"
#include "options.h"

namespace irodori {

struct CommandLine {
    std::string model, text, out, voice;
    std::map<std::string, std::string> voices;
    std::vector<std::pair<std::string, std::string>> flags;
    int threads = 0;
    int parallel = 1;  // syntheses at once (--parallel), each on threads() / parallel threads
    bool low_memory = false;
    Precisions precision{Precision::Int8, Precision::Int8, Precision::F32};

    http::Config http;
    std::string second_model, voices_dir, key_file;
    std::map<std::string, std::string> aliases;
};

Values flag_values(const CommandLine & o, const Options & options);

/** The threads each of `parallel` syntheses at once runs on: the run's threads shared among them, one at least. */
inline int lane_threads(int parallel) { return std::max(1, threads() / parallel); }
int run_server(CommandLine & o, const Kernels & kernels);

}  // namespace irodori
