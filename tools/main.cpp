// irodori-cpu: Irodori-TTS v5-Small and its distillations on the CPU.

#include <cstdio>
#include <exception>
#include <string>

#include "models.h"
#include "serve.h"
#include "update.h"
#include "version.h"
#include "voice.h"

namespace {

const char * kUsage =
    "usage: irodori-cpu COMMAND ...\n"
    "  worker MODEL [options]           answers JSON Lines on stdin as speech.cpp's speech worker does\n"
    "  serve MODEL [MODEL] [options]    serves OpenAI's speech API over HTTP on 127.0.0.1:8080\n"
    "  say MODEL --text TEXT -o OUT.wav speaks a text into a WAVE file\n"
    "  options MODEL [--json]           lists the options a request and the command line take\n"
    "  pull NAME[:TYPE]...              fetches models or fast-24k and prints their paths\n"
    "  voice [--lufs X | --keep-loudness] [--model MODEL] REF.wav... OUT.voice.gguf\n"
    "                                   makes a voice file from recordings\n"
    "  update [--check]                 installs the latest release\n"
    "  --version\n"
    "MODEL is a .gguf file or one of irodori-tts-v5-mf, irodori-tts-v5, irodori-tts-v5-pdd4 and irodori-tts-v5-pdd2,\n"
    "with :q8_0 (the default) or :f16.\n";

}  // namespace

int main(int argc, char ** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command == "worker" || command == "say" || command == "serve" || command == "options") return irodori::serve(argc, argv);
    try {
        if (command == "--version" || command == "version") {
            std::printf("irodori-cpu %s\n", IRODORI_CPU_VERSION);
            return 0;
        }
        if (command == "pull") {
            if (argc < 3) throw std::runtime_error("usage: irodori-cpu pull NAME[:TYPE]...");
            for (int i = 2; i < argc; i++) std::printf("%s\n", irodori::pull(argv[i]).c_str());
            return 0;
        }
        if (command == "voice") return irodori::voice(argc, argv);
        if (command == "update") return irodori::update(argc, argv);
        std::fputs(kUsage, command.empty() || command == "--help" || command == "-h" ? stdout : stderr);
        return command.empty() || command == "--help" || command == "-h" ? 0 : 2;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
