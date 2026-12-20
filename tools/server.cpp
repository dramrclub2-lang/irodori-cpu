#include "server.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <vector>

#include "error.h"
#include "models.h"
#include "parallel.h"
#include "speaking.h"
#include "speech-output.h"
#include "unicode.h"
#include "wav.h"

namespace irodori {
namespace {

std::string api_key(const std::string & path) {
    const char * env = std::getenv("IRODORI_CPU_API_KEY");
    if (!env && path.empty()) return {};
    std::string key;
    if (path.empty()) {
        key = env;
    } else {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("cannot open --api-key-file");
        key.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
        if (!key.empty() && key.back() == '\n') key.pop_back();
        if (!key.empty() && key.back() == '\r') key.pop_back();
    }
    if (key.empty() || key.size() > 4096 || std::any_of(key.begin(), key.end(), [](unsigned char c) { return c < 33 || c > 126; })) {
        throw std::runtime_error("the API key must be 1 to 4096 printable ASCII characters without spaces");
    }
    return key;
}

void register_voices(CommandLine & o) {
    namespace fs = std::filesystem;
    if (o.voices.count("none")) throw std::runtime_error("the voice name none is reserved");
    fs::path dir = o.voices_dir;
    if (dir.empty()) {
        const char * home = std::getenv("HOME");
        if (!home || !*home) return;
        dir = fs::path(home) / ".local/share/irodori-cpu/voices";
        if (!fs::exists(dir)) return;
    }
    for (const auto & entry : fs::directory_iterator(dir)) {
        const auto & file = entry.path();
        if (file.extension() == ".gguf" && entry.is_regular_file()) o.voices.emplace(file.filename().string(), file.string());
    }
}

struct Model {
    Gguf file;
    Synthesizer synth;
    Options options;
    Values defaults;
    std::string id;
    std::map<std::string, Voice> voices;
    std::vector<std::unique_ptr<Synthesizer>> lanes;  // --parallel's others, sharing synth's weights

    /** The synthesizer of slot `i` of the queue. */
    Synthesizer & lane(int i) { return i == 0 ? synth : *lanes[(size_t) i - 1]; }

    Model(const std::string & argument, const CommandLine & o, const Kernels & kernels)
        : file(model_file(argument)), synth(file, kernels, o.precision, o.low_memory, o.fast_path), options(file, synth),
          defaults(flag_values(o, options, true)), id(catalog_name(synth)) {
        if (synth.sample_rate() != 48000) throw std::runtime_error("serve takes a 48 kHz model");
        voices.emplace("none", Voice{});
        for (const auto & [name, path] : o.voices) voices.emplace(name, synth.load_voice(path));
        synth.release_speaker_encoder();
        for (int i = 1; i < o.parallel; i++) lanes.push_back(std::make_unique<Synthesizer>(synth));
    }
};

class Models {
public:
    Models(const CommandLine & o, const Kernels & kernels) {
        std::map<std::string, Model *> arguments;
        for (const auto & arg : {o.model, o.second_model}) {
            if (arg.empty()) continue;
            models_.emplace_back(std::make_unique<Model>(arg, o, kernels));
            Model * model = models_.back().get();
            if (!names_.emplace(model->id, model).second) throw std::runtime_error("duplicate model " + model->id);
            arguments[arg] = arguments[model->id] = arguments[model->file.str("general.name")] = model;
        }
        if (models_.empty()) throw std::runtime_error("serve needs a model");
        for (const auto & [alias, target] : o.aliases) {
            if (!arguments.count(target)) throw std::runtime_error("--model-alias names a model that was not loaded: " + target);
            if (alias.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-") != alias.npos) {
                throw std::runtime_error("use letters, numbers, dots, underscores or hyphens in a model alias");
            }
            if (arguments.count(alias)) throw std::runtime_error("duplicate model name " + alias);
            names_.emplace(alias, arguments.at(target));
        }
        for (const auto & m : models_) add(m->id);
        for (const auto & alias : o.aliases) add(alias.first);
        list_ = "{\"object\":\"list\",\"data\":[" + list_ + "]}";
        for (const auto & m : models_) names_.emplace(m->file.str("general.name"), m.get());
    }

    Model & get(const std::string & name) const {
        const auto it = names_.find(name);
        if (it == names_.end()) throw http::Error{404, "This model is not served here", "model", "model_not_found"};
        return *it->second;
    }
    const std::string & first() const { return models_.front()->id; }
    const std::string & list() const { return list_; }
    const std::string & info(const std::string & name) const {
        const auto it = descriptions_.find(name);
        return it != descriptions_.end() ? it->second : descriptions_.at(get(name).id);
    }

private:
    void add(const std::string & name) {
        const Model & m = get(name);
        std::string voices;
        for (const auto & v : m.voices) voices += (voices.empty() ? "" : ",") + json_string(v.first);
        const auto json = "{\"id\":" + json_string(name) + ",\"object\":\"model\",\"created\":" + std::to_string(created_) +
                          ",\"owned_by\":\"irodori-cpu\",\"model\":" + json_string(m.id) + ",\"voices\":[" + voices +
                          "],\"defaults\":" + values_json(m.defaults) + ",\"options\":" + m.options.json() + "}";
        descriptions_.emplace(name, json);
        list_ += (list_.empty() ? "" : ",") + json;
    }

    std::vector<std::unique_ptr<Model>> models_;
    std::map<std::string, Model *> names_;
    std::map<std::string, std::string> descriptions_;
    std::string list_;
    const std::time_t created_ = std::time(nullptr);
};

// Take a place as soon as the body arrives, so parsing a long input cannot let a shorter one overtake it.
/**
 * The syntheses waiting and running, in the order they came: the first `slots` run at once, each in a slot of its own
 * (--parallel), and the others wait.
 */
class SynthesisQueue {
public:
    explicit SynthesisQueue(int slots) : busy_((size_t) slots, false) {}

    class Turn {
    public:
        Turn(SynthesisQueue & queue, http::Reply & client) : queue_(queue), client_(client) {
            std::lock_guard<std::mutex> lock(queue_.mutex_);
            if (queue_.turns_.size() >= 32) throw http::Error{503, "The speech queue is full", "", "server_busy"};
            queue_.turns_.push_back(this);
        }
        Turn(const Turn &) = delete;
        Turn & operator=(const Turn &) = delete;
        ~Turn() {
            std::lock_guard<std::mutex> lock(queue_.mutex_);
            auto & turns = queue_.turns_;
            turns.erase(std::find(turns.begin(), turns.end(), this));
            if (slot_ >= 0) queue_.busy_[(size_t) slot_] = false;
            queue_.changed_.notify_all();
        }

        /** Waits until the turn is among the first `slots` and takes a free slot; false if the client went away. */
        bool wait() {
            std::unique_lock<std::mutex> lock(queue_.mutex_);
            const auto & turns = queue_.turns_;
            while ((size_t) (std::find(turns.begin(), turns.end(), this) - turns.begin()) >= queue_.busy_.size()) {
                if (client_.disconnected()) {
                    client_.close = true;
                    return false;
                }
                queue_.changed_.wait_for(lock, std::chrono::milliseconds(200));
            }
            // The turns before this one hold the other slots, so one is free.
            slot_ = (int) (std::find(queue_.busy_.begin(), queue_.busy_.end(), false) - queue_.busy_.begin());
            queue_.busy_[(size_t) slot_] = true;
            return true;
        }

        int slot() const { return slot_; }

    private:
        SynthesisQueue & queue_;
        http::Reply & client_;
        int slot_ = -1;
    };

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<Turn *> turns_;
    std::vector<bool> busy_;
};

/** The speech a request continues: "original_audio", a WAVE file as base64, or none. */
std::shared_ptr<const Preceding> original_audio(const std::string & text) {
    std::string bytes;
    try {
        bytes = base64_decode(text);
    } catch (const std::invalid_argument & e) {
        throw RequestError("invalid_argument", std::string("original_audio is not base64: ") + e.what() + "; give a WAVE file as base64", "original_audio");
    }
    if (bytes.size() < 12 || bytes.compare(0, 4, "RIFF") != 0 || bytes.compare(8, 4, "WAVE") != 0) {
        throw RequestError("invalid_argument", "original_audio is not a WAVE file; give one of 16-, 24- or 32-bit PCM or 32-bit float as base64", "original_audio");
    }
    auto preceding = std::make_shared<Preceding>();
    try {
        const Wav wav = parse_wav(bytes, "original_audio");
        preceding->samples = wav.mono();
        preceding->sample_rate = wav.sample_rate;
    } catch (const std::runtime_error & e) {
        throw RequestError("invalid_argument", e.what(), "original_audio");
    }
    return preceding;
}

std::string take(Values & fields, const std::string & key, const std::string & fallback) {
    auto item = fields.extract(key);
    if (!item || std::holds_alternative<std::nullptr_t>(item.mapped())) return fallback;
    if (auto * value = std::get_if<std::string>(&item.mapped())) return std::move(*value);
    throw RequestError("invalid_argument", key + " takes a string", key);
}

void speech(const std::string & body, http::Reply & reply, const Models & models, SynthesisQueue & queue,
            const std::vector<std::unique_ptr<ThreadGroup>> & groups) {
    SynthesisQueue::Turn turn(queue, reply);
    auto fields = parse_speech_object(body);
    Model & model = models.get(take(fields, "model", models.first()));
    const auto input = take(fields, "input", "");
    if (input.empty()) throw RequestError("invalid_argument", "A speech request needs input", "input");
    if (decode_utf8(input).size() > 4096) throw RequestError("out_of_range", "input takes at most 4096 characters", "input");
    const auto format = take(fields, "response_format", "mp3");
    const auto stream = take(fields, "stream_format", "audio");
    if (stream != "audio" && stream != "sse") throw RequestError("invalid_argument", "stream_format takes audio or sse", "stream_format");
    int rate = format == "pcm" ? 24000 : 48000;
    auto hz = fields.extract("sample_rate");
    if (hz && !std::holds_alternative<std::nullptr_t>(hz.mapped())) {
        if (format != "pcm") throw RequestError("invalid_argument", "Only pcm takes sample_rate", "sample_rate");
        const auto * n = std::get_if<double>(&hz.mapped());
        if (!n || (*n != 24000 && *n != 48000)) throw RequestError("invalid_argument", "sample_rate takes 24000 or 48000", "sample_rate");
        rate = (int) *n;
    }
    // The speech the input continues, whose words original_text gives.
    std::shared_ptr<const Preceding> preceding;
    if (fields.count("original_audio") && !std::holds_alternative<std::nullptr_t>(fields.at("original_audio"))) {
        const std::string audio = take(fields, "original_audio", "");
        if (!model.synth.continues()) throw RequestError("unsupported", "this model continues no speech; leave out original_audio", "original_audio");
        preceding = original_audio(audio);
    }
    fields.erase("original_audio");
    Values values = model.defaults;
    for (const auto & [name, value] : fields) {
        if (!model.options.known(name)) model.options.check(name, value);
        values[name] = value;
    }
    const auto voice = values.find("voice");
    if (voice == values.end() || !std::holds_alternative<std::string>(voice->second)) {
        throw RequestError("invalid_argument", "Give voice none or a registered voice", "voice");
    }
    const auto found = model.voices.find(std::get<std::string>(voice->second));
    if (found == model.voices.end()) throw RequestError("invalid_argument", "Unknown voice; choose a registered name or none", "voice");
    std::random_device device;
    const uint64_t seed = ((uint64_t) device() << 32 | device()) & ((1ull << 53) - 1);
    auto request = model.options.request(input, values, seed);
    request.preceding = preceding;
    request.native_rate = rate == 24000 && request.decoder == kFastDecoder;
    SpeechOutput output(reply, format, rate, stream == "sse", request.seed, request.native_rate);
    if (!turn.wait()) return;
    // With --parallel each slot runs on its own group of threads; alone, on the process's.
    std::optional<ThreadGroup::Use> use;
    if (!groups.empty()) use.emplace(*groups[(size_t) turn.slot()]);
    std::atomic<bool> stop{false};
    std::exception_ptr failure;
    request.cancelled = [&] {
        if (!stop && reply.disconnected()) stop = true;
        return stop.load();
    };
    // Codec callbacks are ordered, but may run on pool threads. Rethrow only after all of them have joined.
    const auto send = [&](const float * s, int64_t n) {
        if (stop) return;
        try {
            output.write(s, (size_t) n);
        } catch (...) {
            failure = std::current_exception();
            stop = true;
        }
    };
    try {
        speak_text(model.lane(turn.slot()), request, input, found->second, found->first == "none", Split::Sentences, send);
    } catch (const RequestError & e) {
        if (e.option == "text") throw RequestError(e.code, e.what(), "input");
        if (e.option == "audio") throw RequestError(e.code, e.what(), "original_audio");
        throw;
    }
    if (failure) std::rethrow_exception(failure);
    if (stop) {
        reply.close = true;
        return;
    }
    output.finish();
}

}  // namespace

int run_server(CommandLine & o, const Kernels & kernels) {
    o.http.key = api_key(o.key_file);
    register_voices(o);
    const Models models(o, kernels);
    SynthesisQueue queue(o.parallel);
    std::vector<std::unique_ptr<ThreadGroup>> groups;
    for (int i = 0; o.parallel > 1 && i < o.parallel; i++) groups.push_back(std::make_unique<ThreadGroup>(lane_threads(o.parallel)));
    http::listen(o.http, [&](const http::Request & r, http::Reply & reply) {
        const std::string prefix = "/v1/models/";
        if (r.path == "/v1/audio/speech") {
            if (r.method != "POST") {
                reply.headers += "Allow: POST, OPTIONS\r\n";
                throw http::Error{405, "Use POST for speech"};
            }
            speech(r.body, reply, models, queue, groups);
        } else if (r.path == "/health" || r.path == "/v1/models" || r.path.rfind(prefix, 0) == 0) {
            if (r.method != "GET") {
                reply.headers += "Allow: GET, OPTIONS\r\n";
                throw http::Error{405, "Use GET for this endpoint"};
            }
            if (r.path == "/health") reply.send(200, "{\"status\":\"ok\"}");
            else if (r.path == "/v1/models") reply.send(200, models.list());
            else reply.send(200, models.info(r.path.substr(prefix.size())));
        } else {
            throw http::Error{404, "Unknown endpoint"};
        }
    });
    return 0;
}

}  // namespace irodori
