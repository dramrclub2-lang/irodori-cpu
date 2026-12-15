#include "voice.h"

#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "models.h"
#include "voice-file.h"

namespace irodori {

int voice(int argc, char ** argv) {
    std::string model = "irodori-tts-v5-mf";
    std::optional<double> lufs;
    bool keep = false;
    std::vector<std::string> files;
    for (int i = 2; i < argc; i++) {
        const std::string a = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (a == "--lufs") {
            lufs = std::stod(value());
        } else if (a == "--keep-loudness") {
            keep = true;
        } else if (a == "--model") {
            model = value();
        } else if (a == "--threads") {
            set_threads(std::stoi(value()));
        } else if (a.rfind("--", 0) == 0) {
            throw std::runtime_error("unknown option " + a);
        } else {
            files.push_back(a);
        }
    }
    if (files.size() < 2) {
        throw std::runtime_error("usage: irodori-cpu voice [--lufs X | --keep-loudness] [--model MODEL] REF.wav... OUT.voice.gguf");
    }
    if (keep && lufs) throw std::runtime_error("--lufs and --keep-loudness exclude each other");
    const std::string out = files.back();
    files.pop_back();
    if (out.size() < 5 || out.compare(out.size() - 5, 5, ".gguf") != 0) throw std::runtime_error("the voice file's name ends in .gguf: " + out);
    // The codec, which both models share, is read from the model file; a voice file works with either.
    const Gguf file(model_file(model));
    VoiceRecipe recipe{files, std::nullopt};
    if (!keep) recipe.lufs = lufs ? *lufs : model_lufs(file);
    const Kernels kernels = select_kernels(Precisions{});
    make_voice_file(file, kernels, recipe, out);
    std::fprintf(stderr, "wrote %s from %zu recording%s\n", out.c_str(), files.size(), files.size() == 1 ? "" : "s");
    return 0;
}

}  // namespace irodori
