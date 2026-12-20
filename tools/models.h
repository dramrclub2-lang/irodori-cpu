#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace irodori {

struct CatalogFile {
    std::string type, file;
    uint64_t size;
    std::string sha256;
};

struct CatalogModel {
    std::string name, repository, revision, type;
    std::vector<CatalogFile> files;
};

const std::vector<CatalogModel> & catalog();

class Synthesizer;
class Gguf;

std::string catalog_name(const Synthesizer & synth);

// The worker and options have always given the GGUF name of v5-Small and v5-Small-MF.
std::string info_name(const Gguf & model, const Synthesizer & synth);

// A model file's path: `argument` itself when it names a .gguf file, or the file of a catalog name NAME[:TYPE],
// fetched first unless it is in the model folder.
std::string model_file(const std::string & argument);

// Empty when not yet installed and fetch is false.
std::filesystem::path fast_decoder_file(bool fetch);

// Fetches NAME[:TYPE] or fast-24k unless it is in the model folder, and returns its path.
std::filesystem::path pull(const std::string & name);

// speech.cpp's model folder, which the two share: SPEECH_MODEL_DIR, or speech.cpp/models in the user's cache folder.
std::filesystem::path model_dir();

}  // namespace irodori
