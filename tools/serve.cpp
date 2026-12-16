// The commands worker, say and serve.
//
//   irodori-cpu worker MODEL [--add-voice NAME=FILE]... [--low-memory] [--threads N] [--precision P[,PART=P]...] [request options]
//   irodori-cpu say MODEL --text TEXT -o OUT.wav [--voice FILE|none] [--low-memory] [--threads N] [--precision P] [request options]
//
// The worker reads JSON Lines on stdin and answers on stdout as speech.cpp's `speech worker` does for synthesis: a
// `ready` line, then for each {"type":"synthesize","id","text","voice",...options} its `chunk` lines (base64 of 16-bit
// little-endian mono samples at the model's rate) and one `end` or `error`. The options are speech.cpp's, by its names
// (src/options.cpp lists them); given as flags in kebab-case (--cfg-scale-text 4) they are the default of every
// request. The voice files are those `speech voice` writes. --precision chooses what the DiT's and the codec's matrix
// products multiply, f32|bf16|int8, int8 by default, then each part set apart (src/kernels.h's Precisions). MODEL is a .gguf file or a model's name, fetched the first time (tools/models.h).
// Messages about the run go to stderr.

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "error.h"
#include "models.h"
#include "serve.h"
#include "server.h"
#include "speaking.h"
#include "json.h"
#include "options.h"
#include "synthesizer.h"
#include "wav.h"

namespace irodori {

namespace {

constexpr size_t kChunkSamples = 48000;

std::vector<int16_t> pcm16(const float * samples, size_t n) {
    std::vector<int16_t> out(n);
    for (size_t i = 0; i < n; i++) out[i] = irodori::pcm16(samples[i]);
    return out;
}

CommandLine parse(int argc, char ** argv) {
    const bool server = std::string(argv[1]) == "serve";
    if (argc < 3) throw std::runtime_error(server ? "usage: irodori-cpu serve MODEL [MODEL] [options]" : "usage: irodori-cpu worker|say MODEL [options]");
    CommandLine o;
    o.model = argv[2];
    int i = 3;
    if (server && i < argc && argv[i][0] != '-') o.second_model = argv[i++];
    for (; i < argc; i++) {
        std::string a = argv[i], inline_value;
        bool has_inline = false;
        if (const size_t eq = a.find('='); a.rfind("--", 0) == 0 && eq != std::string::npos) {
            inline_value = a.substr(eq + 1);
            a = a.substr(0, eq);
            has_inline = true;
        }
        auto value = [&]() -> std::string {
            if (has_inline) return inline_value;
            if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
            return argv[++i];
        };
        if (server && a == "--host") {
            o.http.host = value();
            if (o.http.host.empty()) throw std::runtime_error("--host needs an address");
        } else if (server && a == "--port") {
            const auto v = value();
            const auto result = std::from_chars(v.data(), v.data() + v.size(), o.http.port);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || o.http.port < 0 || o.http.port > 65535) {
                throw std::runtime_error("--port takes an integer from 0 to 65535");
            }
        } else if (server && a == "--cors-origin") {
            o.http.origins.push_back(value());
            if (o.http.origins.back().empty()) throw std::runtime_error("--cors-origin needs an origin");
        } else if (server && a == "--api-key-file") {
            o.key_file = value();
            if (o.key_file.empty()) throw std::runtime_error("--api-key-file needs a file");
        } else if (server && a == "--api-key") {
            throw std::runtime_error("use --api-key-file or IRODORI_CPU_API_KEY");
        } else if (server && a == "--voices-dir") {
            o.voices_dir = value();
            if (o.voices_dir.empty()) throw std::runtime_error("--voices-dir needs a directory");
        } else if (server && a == "--model-alias") {
            const auto v = value();
            const size_t eq = v.find('=');
            if (eq == v.npos || !eq || eq + 1 == v.size()) throw std::runtime_error("--model-alias takes NAME=MODEL");
            if (!o.aliases.emplace(v.substr(0, eq), v.substr(eq + 1)).second) throw std::runtime_error("duplicate model alias");
        } else if (a == "--add-voice") {
            const std::string v = value();
            const size_t eq = v.find('=');
            if (eq == std::string::npos || eq == 0) throw std::runtime_error("--add-voice takes NAME=FILE");
            o.voices[v.substr(0, eq)] = v.substr(eq + 1);
        } else if (a == "--low-memory") {
            if (has_inline) throw std::runtime_error("--low-memory takes no value");
            o.low_memory = true;
        } else if (a == "--threads") {
            o.threads = std::stoi(value());
        } else if (a == "--precision") {
            o.precision = parse_precisions(value());
        } else if (!server && a == "--text") {
            o.text = value();
        } else if (!server && a == "-o") {
            o.out = value();
        } else if (a == "--voice" && std::string(argv[1]) == "say") {
            o.voice = value();
        } else if (a.rfind("--", 0) == 0) {
            std::string name = a.substr(2);
            std::replace(name.begin(), name.end(), '-', '_');
            // A boolean flag alone means true; whether it is a boolean is known once the model is read.
            const bool next_is_value = has_inline || (i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0);
            o.flags.push_back({name, next_is_value ? value() : ""});
        } else {
            throw std::runtime_error("unknown argument " + a);
        }
    }
    return o;
}

}  // namespace

Values flag_values(const CommandLine & o, const Options & options) {
    Values values;
    for (const auto & [name, text] : o.flags) {
        if (!options.known(name)) throw std::runtime_error("no option --" + name);
        const JsonScalar v = text.empty() && options.boolean(name) ? JsonScalar(true) : options.parse(name, text);
        options.check(name, v);
        values[name] = v;
    }
    return values;
}

namespace {

/** ,"stages":{"text":[seconds, multiply-adds],...}, for bench/'s shares of the peak. */
std::string stages_json(const StageCounts & s) {
    std::string out = ",\"stages\":{";
    for (int i = 0; i < kStages; i++) {
        char item[96];
        std::snprintf(item, sizeof item, "%s\"%s\":[%.4f,%.0f]", i ? "," : "", kStageNames[i], s.seconds[i], s.macs[i]);
        out += item;
    }
    return out + "}";
}

void say(const std::string & line) {
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string error_line(const std::string & id, const std::string & code, const std::string & option, const std::string & message) {
    return "{\"type\":\"error\"" + (id.empty() ? std::string() : ",\"id\":" + json_string(id)) + ",\"error\":{\"code\":\"" + code +
           "\",\"option\":" + (option.empty() ? std::string("null") : json_string(option)) + ",\"message\":" + json_string(message) + "}}";
}

int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model) {
    const Values defaults = flag_values(o, options);
    std::map<std::string, Voice> voices;
    voices["none"] = Voice{};
    for (const auto & [name, path] : o.voices) voices[name] = synth.load_voice(path);
    synth.release_speaker_encoder();
    std::string names;
    for (const auto & [name, voice] : voices) names += (names.empty() ? "" : ",") + json_string(name);
    say("{\"type\":\"ready\",\"protocol\":4,\"defaults\":" + values_json(defaults) + ",\"model\":{\"name\":" + json_string(model.str("general.name")) +
        ",\"sample_rate\":" + std::to_string(synth.sample_rate()) + ",\"voices\":[" + names + "],\"low_memory\":" +
        (synth.low_memory() ? "true" : "false") + "}}");
    std::random_device device;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::string id;
        try {
            const auto request = parse_flat_object(line);
            const auto member = [&](const char * key) -> const JsonScalar * {
                const auto it = request.find(key);
                return it == request.end() || std::holds_alternative<std::nullptr_t>(it->second) ? nullptr : &it->second;
            };
            const JsonScalar * id_value = member("id");
            if (!id_value || !std::holds_alternative<std::string>(*id_value)) throw RequestError("invalid_argument", "a request needs a string id", "id");
            id = std::get<std::string>(*id_value);
            const JsonScalar * type = member("type");
            if (!type || !std::holds_alternative<std::string>(*type)) throw RequestError("invalid_argument", "a request needs a type", "type");
            const std::string kind = std::get<std::string>(*type);
            if (kind == "cancel") continue;
            if (kind != "synthesize") {
                throw RequestError("unsupported",
                                   kind == "chunk" ? "irodori-cpu does not continue preceding speech" : "this worker answers synthesize alone", "type");
            }
            const JsonScalar * text = member("text");
            if (!text || !std::holds_alternative<std::string>(*text)) throw RequestError("invalid_argument", "a synthesis needs a text", "text");
            Values values = defaults;
            for (const auto & [key, value] : request) {
                if (key != "type" && key != "id" && key != "text") values[key] = value;
            }
            const auto voice = values.find("voice");
            if (voice == values.end() || !std::holds_alternative<std::string>(voice->second)) {
                throw RequestError("invalid_argument", "a synthesis needs a voice: none or one added", "voice");
            }
            const auto found = voices.find(std::get<std::string>(voice->second));
            if (found == voices.end()) throw RequestError("invalid_argument", "no voice named " + std::get<std::string>(voice->second) + " was added", "voice");
            const uint64_t drawn = ((uint64_t) device() << 32 | device()) & ((1ull << 53) - 1);
            const Request r = options.request(std::get<std::string>(*text), values, drawn);
            // The audio goes out as the codec decodes it, a second at most to a line.
            size_t seq = 0, sent = 0;
            const auto send = [&](const float * samples, int64_t n) {
                for (int64_t at = 0; at < n; at += (int64_t) kChunkSamples) {
                    const size_t m = std::min(kChunkSamples, (size_t) (n - at));
                    const std::vector<int16_t> pcm = pcm16(samples + at, m);
                    say("{\"type\":\"chunk\",\"id\":" + json_string(id) + ",\"seq\":" + std::to_string(seq++) + ",\"pcm\":\"" +
                        base64(reinterpret_cast<const uint8_t *>(pcm.data()), m * 2) + "\"}");
                    sent += m;
                }
            };
            const Spoken spoken = speak_text(synth, r, r.text, found->second, found->first == "none", Split::Refused, send);
            const Synthesizer::Result & result = spoken.totals;
            char times[160];
            std::snprintf(times, sizeof times, ",\"frames\":%d,\"text_seconds\":%.3f,\"sampling_seconds\":%.3f,\"codec_seconds\":%.3f", result.frames,
                          result.text_seconds, result.sampling_seconds, result.codec_seconds);
            say("{\"type\":\"end\",\"id\":" + json_string(id) + ",\"seed\":" + std::to_string(r.seed) + ",\"samples\":" + std::to_string(sent) +
                ",\"stop\":\"complete\"" + times + stages_json(result.stages) + "}");
        } catch (const RequestError & e) {
            say(error_line(id, e.code, e.option, e.what()));
        } catch (const std::exception & e) {
            say(error_line(id, "internal", "", e.what()));
        }
    }
    return 0;
}

int say_command(const CommandLine & o, Synthesizer & synth, const Options & options) {
    if (o.text.empty() || o.out.empty()) throw std::runtime_error("say needs --text and -o");
    const bool none = o.voice.empty() || o.voice == "none";
    const Voice voice = none ? Voice{} : synth.load_voice(o.voice);
    synth.release_speaker_encoder();
    const Request r = options.request(o.text, flag_values(o, options), 0);
    std::vector<float> samples;
    const Spoken spoken = speak_text(synth, r, o.text, voice, none, Split::Refused,
                                     [&](const float * s, int64_t n) { samples.insert(samples.end(), s, s + n); });
    const Synthesizer::Result & result = spoken.totals;
    write_wav(o.out, samples, synth.sample_rate());
    const double seconds = (double) samples.size() / synth.sample_rate();
    const double total = result.text_seconds + result.sampling_seconds + result.codec_seconds;
    std::fprintf(stderr, "%.2f s of speech, %d frames, %lld tokens: text %.3f s, sampling %.3f s, codec %.3f s, RTFx %.2f\n", seconds, result.frames,
                 (long long) result.tokens, result.text_seconds, result.sampling_seconds, result.codec_seconds, seconds / total);
    return 0;
}

}  // namespace

int serve(int argc, char ** argv) {
    const std::string command = argv[1];
    try {
        CommandLine o = parse(argc, argv);
        // Before the threads start, so that they share one arena that gives its freed memory back.
        if (o.low_memory) configure_low_memory_allocator();
        if (o.threads > 0) set_threads(o.threads);
        const char * why = nullptr;
        const Kernels kernels = select_kernels(o.precision, &why);
        std::fprintf(stderr, "kernels: %s (%s), %s, %d threads (%s)%s\n", kernels.name, why, precisions_name(o.precision).c_str(), threads(),
                     threads_reason().c_str(),
                     o.low_memory ? ", low-memory" : "");
        if (command == "serve") return run_server(o, kernels);
        const Gguf model(model_file(o.model));
        Synthesizer synth(model, kernels, o.precision, o.low_memory);
        const Options options(model, synth);
        return command == "worker" ? worker(o, synth, options, model) : say_command(o, synth, options);
    } catch (const std::exception & e) {
        const RequestError * request = dynamic_cast<const RequestError *>(&e);
        if (command == "worker") {
            say("{\"type\":\"fatal\",\"error\":{\"code\":\"" + (request ? request->code : std::string("model_file")) + "\",\"option\":" +
                (request ? json_string(request->option) : std::string("null")) + ",\"message\":" + json_string(e.what()) + "}}");
        } else {
            std::fprintf(stderr, "error: %s\n", e.what());
        }
        return 1;
    }
}

}  // namespace irodori
