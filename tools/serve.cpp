// The commands worker, say and serve.
//
//   irodori-cpu worker MODEL [--add-voice NAME=FILE]... [--low-memory] [--threads N] [--precision P[,PART=P]...] [request options]
//   irodori-cpu say MODEL --text TEXT -o OUT.wav [--voice FILE|none] [--low-memory] [--threads N] [--precision P] [request options]
//   irodori-cpu options MODEL [--json]
//
// The worker reads JSON Lines on stdin and answers on stdout as speech.cpp's `speech worker` does for synthesis: a
// `ready` line, then for each {"type":"synthesize","id","text","voice",...options} its `chunk` lines (base64 of 16-bit
// little-endian mono samples at the model's rate) and one `end` or `error`. The options are speech.cpp's, by its names
// (src/options.cpp lists them); given as flags in kebab-case (--cfg-scale-text 4) they are the default of every
// request. The voice files are those `speech voice` writes. --precision chooses what the DiT's and the codec's matrix
// products multiply, f32|bf16|int8, int8 by default, then each part set apart (src/kernels.h's Precisions). MODEL is a .gguf file or a model's name, fetched the first time (tools/models.h).
// `options` lists the options a request and the command line take, as the worker's `info` gives them. Messages about
// the run go to stderr.

#include <algorithm>
#include <charconv>
#include <condition_variable>
#include <deque>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "error.h"
#include "models.h"
#include "serve.h"
#include "server.h"
#include "speaking.h"
#include "json.h"
#include "options.h"
#include "parallel.h"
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
    if (argc < 3) throw std::runtime_error(server ? "usage: irodori-cpu serve MODEL [MODEL] [options]" : "usage: irodori-cpu worker|say|options MODEL [options]");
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
        } else if (a == "--parallel" && std::string(argv[1]) != "say") {
            const std::string v = value();
            const auto result = std::from_chars(v.data(), v.data() + v.size(), o.parallel);
            if (result.ec != std::errc{} || result.ptr != v.data() + v.size() || o.parallel < 1 || o.parallel > 256) {
                throw std::runtime_error("--parallel takes an integer from 1 to 256");
            }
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

std::mutex g_say;

void say(const std::string & line) {
    std::lock_guard<std::mutex> lock(g_say);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

std::string error_line(const std::string & id, const std::string & code, const std::string & option, const std::string & message) {
    return "{\"type\":\"error\"" + (id.empty() ? std::string() : ",\"id\":" + json_string(id)) + ",\"error\":{\"code\":\"" + code +
           "\",\"option\":" + (option.empty() ? std::string("null") : json_string(option)) + ",\"message\":" + json_string(message) + "}}";
}

/** A synthesis the worker has read and checked, for a lane to speak. */
struct Job {
    std::string id;
    Request request;
    const Voice * voice = nullptr;
    bool voice_none = false;
};

/** Speaks `job` on `synth` and writes its chunks and its end, or its error. */
void speak(Synthesizer & synth, const Job & job) {
    try {
        // The audio goes out as the codec decodes it, a second at most to a line.
        size_t seq = 0, sent = 0;
        const auto send = [&](const float * samples, int64_t n) {
            for (int64_t at = 0; at < n; at += (int64_t) kChunkSamples) {
                const size_t m = std::min(kChunkSamples, (size_t) (n - at));
                const std::vector<int16_t> pcm = pcm16(samples + at, m);
                say("{\"type\":\"chunk\",\"id\":" + json_string(job.id) + ",\"seq\":" + std::to_string(seq++) + ",\"pcm\":\"" +
                    base64(reinterpret_cast<const uint8_t *>(pcm.data()), m * 2) + "\"}");
                sent += m;
            }
        };
        const Request & r = job.request;
        const Spoken spoken = speak_text(synth, r, r.text, *job.voice, job.voice_none, Split::Refused, send);
        const Synthesizer::Result & result = spoken.totals;
        char times[160];
        std::snprintf(times, sizeof times, ",\"frames\":%d,\"text_seconds\":%.3f,\"sampling_seconds\":%.3f,\"codec_seconds\":%.3f", result.frames,
                      result.text_seconds, result.sampling_seconds, result.codec_seconds);
        say("{\"type\":\"end\",\"id\":" + json_string(job.id) + ",\"seed\":" + std::to_string(r.seed) + ",\"samples\":" + std::to_string(sent) +
            ",\"stop\":\"complete\"" + times + stages_json(result.stages) + "}");
    } catch (const RequestError & e) {
        say(error_line(job.id, e.code, e.option, e.what()));
    } catch (const std::exception & e) {
        say(error_line(job.id, "internal", "", e.what()));
    }
}

/**
 * The syntheses of --parallel N: N threads, each with a lane of the synthesizer and a group of the threads, take the
 * jobs in the order they came and answer as each ends.
 */
class Lanes {
public:
    Lanes(Synthesizer & base, int lanes, int threads) {
        for (int i = 0; i < lanes; i++) {
            synths_.push_back(i == 0 ? nullptr : std::make_unique<Synthesizer>(base));
            Synthesizer & synth = i == 0 ? base : *synths_.back();
            groups_.push_back(std::make_unique<ThreadGroup>(threads));
            threads_.emplace_back([this, &synth, group = groups_.back().get()] { run(synth, *group); });
        }
    }

    ~Lanes() {
        {
            std::lock_guard<std::mutex> lock(m_);
            closed_ = true;
        }
        ready_.notify_all();
        for (std::thread & t : threads_) t.join();
    }

    void push(Job job) {
        {
            std::lock_guard<std::mutex> lock(m_);
            jobs_.push_back(std::move(job));
        }
        ready_.notify_one();
    }

private:
    void run(Synthesizer & synth, ThreadGroup & group) {
        ThreadGroup::Use use(group);
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(m_);
                ready_.wait(lock, [&] { return closed_ || !jobs_.empty(); });
                if (jobs_.empty()) return;
                job = std::move(jobs_.front());
                jobs_.pop_front();
            }
            speak(synth, job);
        }
    }

    std::vector<std::unique_ptr<Synthesizer>> synths_;
    std::vector<std::unique_ptr<ThreadGroup>> groups_;
    std::vector<std::thread> threads_;
    std::mutex m_;
    std::condition_variable ready_;
    std::deque<Job> jobs_;
    bool closed_ = false;
};

int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model) {
    const Values defaults = flag_values(o, options);
    std::map<std::string, Voice> voices;
    voices["none"] = Voice{};
    for (const auto & [name, path] : o.voices) voices[name] = synth.load_voice(path);
    synth.release_speaker_encoder();
    std::string names;
    for (const auto & [name, voice] : voices) names += (names.empty() ? "" : ",") + json_string(name);
    const std::string information = ",\"defaults\":" + values_json(defaults) + ",\"model\":{\"name\":" + json_string(model.str("general.name")) +
                                    ",\"sample_rate\":" + std::to_string(synth.sample_rate()) + ",\"voices\":[" + names + "],\"low_memory\":" +
                                    (synth.low_memory() ? "true" : "false") + ",\"precision\":" + json_string(precisions_name(o.precision)) +
                                    ",\"parallel\":" + std::to_string(o.parallel) + ",\"options\":" + options.json() + "}";
    // With --parallel 1 the reading thread speaks each request itself, as before there were lanes.
    std::optional<Lanes> lanes;
    if (o.parallel > 1) lanes.emplace(synth, o.parallel, lane_threads(o.parallel));
    say("{\"type\":\"ready\",\"protocol\":4" + information + "}");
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
            if (kind == "info") {
                say("{\"type\":\"end\",\"id\":" + json_string(id) + information + "}");
                continue;
            }
            if (kind != "synthesize") {
                throw RequestError("unsupported",
                                   kind == "chunk" ? "irodori-cpu does not continue preceding speech" : "this worker answers synthesize and info", "type");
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
            Job job{id, options.request(std::get<std::string>(*text), values, drawn), &found->second, found->first == "none"};
            if (lanes) lanes->push(std::move(job));
            else speak(synth, job);
        } catch (const RequestError & e) {
            say(error_line(id, e.code, e.option, e.what()));
        } catch (const std::exception & e) {
            say(error_line(id, "internal", "", e.what()));
        }
    }
    return 0;
}

/** The command line's options after the requests', with the precision's parts. */
std::string command_line_json() {
    const Precisions run = CommandLine{}.precision;
    const std::string all = "[\"f32\",\"bf16\",\"int8\"]";
    const auto part = [&](const char * name, Precision p, const std::string & choices) {
        return std::string("{\"name\":\"") + name + "\",\"default\":\"" + precision_name(p) + "\",\"choices\":" + choices + "}";
    };
    return "[{\"name\":\"threads\",\"type\":\"int\",\"default\":" + std::to_string(threads()) + ",\"minimum\":1}," +
           "{\"name\":\"precision\",\"type\":\"string\",\"default\":" + json_string(precisions_name(run)) + ",\"choices\":" + all +
           ",\"parts\":[" + part("dit", run.dit, all) + "," + part("codec", run.codec, all) + "," +
           part("attention", run.attention, "[\"f32\",\"bf16\"]") + "]}," +
           "{\"name\":\"low_memory\",\"type\":\"bool\",\"default\":false},{\"name\":\"add_voice\",\"type\":\"string\"}]";
}

int options_command(const CommandLine & o, const Options & options, const Gguf & model) {
    bool as_json = false;
    for (const auto & [name, value] : o.flags) {
        if (name != "json" || !value.empty()) throw std::runtime_error("options takes MODEL and --json alone, not --" + name);
        as_json = true;
    }
    const std::string name = model.str("general.name");
    if (as_json) {
        std::printf("{\"model\":%s,\"options\":%s,\"command_line\":%s}\n", json_string(name).c_str(), options.json().c_str(),
                    command_line_json().c_str());
        return 0;
    }
    std::printf("%s takes these options in a request, and in worker and say as --name, with - for _:\n", name.c_str());
    for (const Options::Listed & l : options.list()) {
        std::string range;
        if (!l.choices.empty()) {
            for (size_t i = 0; i < l.choices.size(); i++) range += (i ? ", " : "") + l.choices[i];
        } else {
            // The table bounds a positive float by FLT_MIN and an unbounded one by FLT_MAX, which read better as words.
            const auto is = [](const std::string & bound, float v) { return !bound.empty() && (float) std::strtod(bound.c_str(), nullptr) == v; };
            const std::string least = is(l.minimum, FLT_MIN) ? "" : is(l.minimum, -FLT_MAX) ? "" : l.minimum;
            const std::string most = is(l.maximum, FLT_MAX) ? "" : l.maximum;
            const bool above = l.exclusive_minimum || is(l.minimum, FLT_MIN);
            if (!least.empty() && !most.empty()) range = least + " to " + most;
            else if (!most.empty()) range = "up to " + most;
            else if (above) range = "above " + (least.empty() ? std::string("0") : least);
            else if (!least.empty()) range = least + " or more";
        }
        std::printf("  %-26s %-6s %-14s %s\n", l.name.c_str(), l.type.c_str(), l.default_value.c_str(), range.c_str());
    }
    const Precisions run = CommandLine{}.precision;
    std::printf("and these on the command line:\n"
                "  --threads N                %d (%s)\n"
                "  --precision P[,PART=P]...  %s; P is f32, bf16 or int8, a PART dit, codec or attention (f32 or bf16)\n"
                "  --low-memory               builds each stage when it runs and frees it after\n"
                "  --add-voice NAME=FILE      a voice file the worker and serve take by NAME\n",
                threads(), threads_reason().c_str(), precisions_name(run).c_str());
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
        const std::string lanes =
            o.parallel > 1 ? ", " + std::to_string(o.parallel) + " syntheses at once on " + std::to_string(lane_threads(o.parallel)) + " threads each" : "";
        if (command != "options") {
            std::fprintf(stderr, "kernels: %s (%s), %s, %d threads (%s)%s%s\n", kernels.name, why, precisions_name(o.precision).c_str(), threads(),
                         threads_reason().c_str(), lanes.c_str(), o.low_memory ? ", low-memory" : "");
        }
        if (command == "serve") return run_server(o, kernels);
        const Gguf model(model_file(o.model));
        if (command == "options") {
            // A low-memory synthesizer packs nothing; the options need only the file's keys.
            const Synthesizer synth(model, kernels, o.precision, true);
            return options_command(o, Options(model, synth), model);
        }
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
