// Checks the text stage against the official implementation on folders that speech.cpp's reference/irodori-tts-v5/
// writes: a dump.py dump's normalized text and token ids (meta.json, input_ids.npy) from its text, and the text state
// (text_state.npy), the backbone (text_backbone.npy) and its layers (text_layers.npy) from its ids, so the encoder's
// error is its own; and in a folder of text_cases.py, every case's normalized text and ids (text-cases.tsv).
// IRODORI_KERNELS=plain runs the plain kernels, IRODORI_PRECISION=bf16 or int8 that precision.
//
// usage: text-check <model.gguf> <dump dir>...

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <sstream>
#include <string>

#include "npy.h"
#include "text-encoder.h"
#include "text-normalizer.h"
#include "unicode.h"

using namespace irodori;

namespace {

double snr(const float * ours, const float * official, size_t n) {
    double signal = 0, noise = 0;
    for (size_t i = 0; i < n; i++) {
        const double e = (double) ours[i] - official[i];
        signal += (double) official[i] * official[i];
        noise += e * e;
    }
    return noise == 0 ? INFINITY : 10 * std::log10(signal / noise);
}

std::string read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

/** The string value of `key` in the JSON object `json`, its escapes decoded; false when the key is absent. */
bool json_string(const std::string & json, const std::string & key, std::string & out) {
    size_t at = json.find("\"" + key + "\"");
    if (at == std::string::npos) return false;
    at = json.find('"', json.find(':', at) + 1) + 1;
    std::vector<uint32_t> cps;
    std::string raw;
    auto flush = [&] {
        for (uint32_t c : decode_utf8(raw)) cps.push_back(c);
        raw.clear();
    };
    for (; json.at(at) != '"'; at++) {
        if (json[at] != '\\') {
            raw += json[at];
            continue;
        }
        flush();
        const char e = json.at(++at);
        if (e == 'u') {
            uint32_t c = (uint32_t) std::stoul(json.substr(at + 1, 4), nullptr, 16);
            at += 4;
            if (c >= 0xD800 && c < 0xDC00 && json.compare(at + 1, 2, "\\u") == 0) {
                c = 0x10000 + ((c - 0xD800) << 10) + ((uint32_t) std::stoul(json.substr(at + 3, 4), nullptr, 16) - 0xDC00);
                at += 6;
            }
            cps.push_back(c);
        } else {
            cps.push_back(e == 'n' ? '\n' : e == 't' ? '\t' : e == 'r' ? '\r' : e == 'b' ? '\b' : e == 'f' ? '\f' : (uint32_t) e);
        }
    }
    flush();
    out = encode_utf8(cps);
    return true;
}

std::string from_hex(const std::string & hex) {
    std::string s;
    for (size_t i = 0; i + 1 < hex.size(); i += 2) s += (char) std::stoi(hex.substr(i, 2), nullptr, 16);
    return s;
}

std::string show(const std::vector<int32_t> & ids) {
    std::string s;
    for (int32_t id : ids) s += " " + std::to_string(id);
    return s;
}

/**
 * The cases of text_cases.py's file that normalize or tokenize otherwise than the official runtime: hex of a text,
 * hex of its normalized text, and its ids, which a text that normalizes to nothing has none of.
 */
/**
 * The cases of a file of text_cases.py: each input, what `normalize` makes of it against the official, and the ids of
 * that (none for an empty one). Returns the cases that differ.
 */
int check_cases(const TextEncoder & encoder, const std::string & path, const std::function<std::string(const std::string &)> & normalize,
                int & total) {
    std::istringstream lines(read_file(path));
    std::string line;
    int failed = 0;
    while (std::getline(lines, line)) {
        const size_t a = line.find('\t'), b = line.find('\t', a + 1);
        const std::string text = from_hex(line.substr(0, a)), want_text = from_hex(line.substr(a + 1, b - a - 1));
        std::vector<int32_t> want;
        std::istringstream ids(line.substr(b + 1));
        for (int32_t id; ids >> id;) want.push_back(id);
        total++;
        const std::string got_text = normalize(text);
        const std::vector<int32_t> got = got_text.empty() ? std::vector<int32_t>{} : encoder.ids(got_text, 1 << 20, "the case");
        if (got_text != want_text || got != want) {
            failed++;
            std::printf("  MISMATCH: %s\n    normalized: %s\n    official:   %s\n    ids:%s\n    official:%s\n", text.c_str(),
                        got_text.c_str(), want_text.c_str(), show(got).c_str(), show(want).c_str());
        }
    }
    return failed;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <dump dir>...\n", argv[0]);
        return 2;
    }
    try {
        const char * why = nullptr;
        const Kernels kernels = kernels_from_env(&why);
        std::printf("kernels: %s (%s), %s, %d threads\n", kernels.name, why, precision_name(kernels.precision), threads());
        const Gguf model(argv[1]);
        auto t0 = std::chrono::steady_clock::now();
        const TextEncoder encoder(model, kernels);
        std::printf("loaded the text encoder in %.2f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        bool ok = true;
        for (int a = 2; a < argc; a++) {
            const std::string dir = argv[a];
            std::printf("%s\n", dir.c_str());
            bool checked = false;
            const std::string voice = encoder.has(Condition::Caption) ? model.str("irodori-tts.caption.prefix") : "";
            const std::string style = encoder.has(Condition::Style) ? model.str("irodori-tts.style.prefix") : "";
            const std::pair<const char *, std::function<std::string(const std::string &)>> files[] = {
                {"text-cases.tsv", [](const std::string & t) { return normalize_text(t); }},
                {"untagged-cases.tsv", [](const std::string & t) { return strip_tags(t).value_or(""); }},
                {"join-cases.tsv", [](const std::string & t) {
                    const size_t split = t.find('\x1f');
                    if (split == t.npos) throw std::runtime_error("a continuation case needs two texts separated by 1f");
                    return join_texts(t.substr(0, split), t.substr(split + 1));
                }},
                {"caption-cases.tsv", [&](const std::string & c) { return caption_text(c, voice); }},
                {"style-cases.tsv", [&](const std::string & c) { return caption_text(c, style); }},
            };
            for (const auto & [file, normalize] : files) {
                if (!std::filesystem::exists(dir + "/" + file)) continue;
                if (std::string(file) == "caption-cases.tsv" && voice.empty()) continue;
                int total = 0;
                const int failed = check_cases(encoder, dir + "/" + file, normalize, total);
                std::printf("  %s: %d of %d cases match\n", file, total - failed, total);
                ok = ok && failed == 0;
                checked = true;
            }
            std::string text, normalized;
            const std::string meta = std::filesystem::exists(dir + "/meta.json") ? read_file(dir + "/meta.json") : "";
            if (json_string(meta, "text", text)) {
                const std::string ours = normalize_text(text);
                if (json_string(meta, "normalized_text", normalized)) {
                    std::printf("  normalized text: %s\n", ours == normalized ? "equal" : ("DIFFERS: " + ours + " / " + normalized).c_str());
                    ok = ok && ours == normalized;
                }
                // A continuation's model reads its original text and its text joined.
                std::string original;
                const bool continuation = std::filesystem::exists(dir + "/continuation_latent.npy") && json_string(meta, "original_text", original);
                const std::string conditioned = continuation ? join_texts(original, text) : normalize_text(text);
                if (std::filesystem::exists(dir + "/input_ids.npy")) {
                    const std::vector<int32_t> ids = encoder.ids(conditioned, encoder.max_tokens(), "the text"), official = read_ids(dir + "/input_ids.npy");
                    std::printf("  %sids (%zu): %s\n", continuation ? "joined " : "", ids.size(),
                                ids == official ? "equal" : ("DIFFER:" + show(ids) + " /" + show(official)).c_str());
                    ok = ok && ids == official;
                }
                if (continuation && std::filesystem::exists(dir + "/duration_ids.npy")) {
                    const bool equal = encoder.tokens(text) == read_ids(dir + "/duration_ids.npy");
                    std::printf("  the text's own ids: %s\n", equal ? "equal" : "DIFFER");
                    ok = ok && equal;
                }
                checked = true;
            }
            if (std::filesystem::exists(dir + "/input_ids.npy") && std::filesystem::exists(dir + "/text_state.npy")) {
                const std::vector<int32_t> ids = read_ids(dir + "/input_ids.npy");
                const Npy state = read_npy(dir + "/text_state.npy");
                const Npy layers = std::filesystem::exists(dir + "/text_layers.npy") ? read_npy(dir + "/text_layers.npy") : Npy{};
                double worst_layer = INFINITY;
                int worst_index = -1;
                std::vector<float> backbone;
                t0 = std::chrono::steady_clock::now();
                const std::vector<float> ours = encoder.encode(ids, Condition::Text, [&](int l, const std::vector<float> & h) {
                    backbone = h;
                    if (layers.data.empty()) return;
                    const double d = snr(h.data(), layers.data.data() + l * h.size(), h.size());
                    if (d < worst_layer) worst_layer = d, worst_index = l;
                });
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                if (ours.size() != state.data.size()) throw std::runtime_error("the text state is not as large as the official");
                const double ds = snr(ours.data(), state.data.data(), ours.size());
                std::printf("  %zu tokens encoded in %.3f s\n", ids.size(), seconds);
                if (worst_index >= 0) std::printf("  worst backbone layer %d: SNR %6.1f dB\n", worst_index, worst_layer);
                if (std::filesystem::exists(dir + "/text_backbone.npy")) {
                    const Npy official = read_npy(dir + "/text_backbone.npy");
                    std::printf("  backbone SNR %6.1f dB\n", snr(backbone.data(), official.data.data(), backbone.size()));
                }
                std::printf("  text state SNR %6.1f dB\n", ds);
                // speech.cpp's irodori-text-check bound: F32 weights gave 118 dB on its CPU, F16 weights with
                // half-precision activations 57 dB, and a wrong operation falls far below.
                ok = ok && ds > 30;
                checked = true;
            }
            // The text without its tags, and the voice and style captions, each tokenized from the request and encoded
            // from the official ids.
            struct Part {
                const char * name, * option;
                Condition condition;
            };
            for (const Part & part : {Part{"untagged", "", Condition::Text}, Part{"caption", "voice_caption", Condition::Caption},
                                      Part{"style", "instructions", Condition::Style}}) {
                const std::string base = dir + "/" + part.name;
                if (!std::filesystem::exists(base + "_ids.npy")) continue;
                const std::vector<int32_t> official_ids = read_ids(base + "_ids.npy");
                std::string source, original;
                if (part.condition == Condition::Text && json_string(meta, "text", source)) {
                    const bool continuation = std::filesystem::exists(dir + "/continuation_latent.npy") && json_string(meta, "original_text", original);
                    const std::optional<std::string> untagged = strip_tags(continuation ? join_texts(original, source) : normalize_text(source));
                    const std::vector<int32_t> ids = untagged ? encoder.ids(*untagged, encoder.max_tokens(), "the text") : std::vector<int32_t>();
                    std::printf("  untagged ids (%zu): %s\n", ids.size(), ids == official_ids ? "equal" : "DIFFER");
                    ok = ok && ids == official_ids;
                } else if (json_string(meta, part.option, source)) {
                    const std::string prefix = model.str(std::string("irodori-tts.") + part.name + ".prefix");
                    const std::vector<int32_t> ids = encoder.ids(caption_text(source, prefix), 1 << 20, part.name);
                    std::printf("  %s ids (%zu): %s\n", part.name, ids.size(), ids == official_ids ? "equal" : "DIFFER");
                    ok = ok && ids == official_ids;
                }
                const Npy official = read_npy(base + "_state.npy");
                const std::vector<float> ours = encoder.encode(official_ids, part.condition);
                if (ours.size() != official.data.size()) throw std::runtime_error(std::string("the ") + part.name + " state is not as large as the official");
                const double d = snr(ours.data(), official.data.data(), ours.size());
                std::printf("  %s state SNR %6.1f dB\n", part.name, d);
                ok = ok && d > 30;
                checked = true;
            }
            if (!checked) throw std::runtime_error(dir + " holds no text to check");
        }
        std::printf(ok ? "ok\n" : "FAILED\n");
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
