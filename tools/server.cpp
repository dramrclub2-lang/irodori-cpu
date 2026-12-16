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
#include <random>
#include <vector>

#include "error.h"
#include "models.h"
#include "sentences.h"
#include "speech-output.h"
#include "unicode.h"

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

    Model(const std::string & argument, const CommandLine & o, const Kernels & kernels)
        : file(model_file(argument)), synth(file, kernels, o.precision, o.low_memory), options(file, synth),
          defaults(flag_values(o, options)), id(synth.meanflow() ? "irodori-tts-v5-mf" : "irodori-tts-v5") {
        if (synth.sample_rate() != 48000) throw std::runtime_error("serve takes a 48 kHz model");
        voices.emplace("none", Voice{});
        for (const auto & [name, path] : o.voices) voices.emplace(name, synth.load_voice(path));
        synth.release_speaker_encoder();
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
                          "],\"defaults\":" + values_json(m.defaults) + "}";
        descriptions_.emplace(name, json);
        list_ += (list_.empty() ? "" : ",") + json;
    }

    std::vector<std::unique_ptr<Model>> models_;
    std::map<std::string, Model *> names_;
    std::map<std::string, std::string> descriptions_;
    std::string list_;
    const std::time_t created_ = std::time(nullptr);
};

// Only synthesis waits its turn. Removing an abandoned waiter also frees its connection slot.
class SynthesisQueue {
public:
    void run(http::Reply & client, const std::function<void()> & synthesize) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (queue_.size() >= 32) throw http::Error{503, "The speech queue is full", "", "server_busy"};
        queue_.push_back(&client);
        while (queue_.front() != &client) {
            if (client.disconnected()) {
                queue_.erase(std::find(queue_.begin(), queue_.end(), &client));
                client.close = true;
                return;
            }
            changed_.wait_for(lock, std::chrono::milliseconds(200));
        }
        lock.unlock();
        try {
            synthesize();
        } catch (...) {
            release();
            throw;
        }
        release();
    }

private:
    void release() {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.pop_front();
        changed_.notify_all();
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<http::Reply *> queue_;
};

std::string take(Values & fields, const std::string & key, const std::string & fallback) {
    auto item = fields.extract(key);
    if (!item || std::holds_alternative<std::nullptr_t>(item.mapped())) return fallback;
    if (auto * value = std::get_if<std::string>(&item.mapped())) return std::move(*value);
    throw RequestError("invalid_argument", key + " takes a string", key);
}

void speech(const std::string & body, http::Reply & reply, const Models & models, SynthesisQueue & queue) {
    auto fields = parse_speech_object(body);
    Model & model = models.get(take(fields, "model", models.first()));
    const auto input = take(fields, "input", "");
    if (input.empty()) throw RequestError("invalid_argument", "A speech request needs input", "input");
    if (decode_utf8(input).size() > 4096) throw RequestError("out_of_range", "input takes at most 4096 characters", "input");
    const auto format = take(fields, "response_format", "wav");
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
    const auto sentences = split_sentences(input);
    if (sentences.size() > 1 && found->first == "none") {
        throw RequestError("invalid_argument", "Give a registered voice to speak several sentences in the same voice", "voice");
    }
    SpeechOutput output(reply, format, rate, stream == "sse", request.seed);
    queue.run(reply, [&] {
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
        for (const auto & sentence : sentences) {
            request.text = sentence;
            model.synth.synthesize(request, found->second, send);
            if (failure) std::rethrow_exception(failure);
            if (stop) {
                reply.close = true;
                return;
            }
        }
        output.finish();
    });
}

}  // namespace

int run_server(CommandLine & o, const Kernels & kernels) {
    o.http.key = api_key(o.key_file);
    register_voices(o);
    const Models models(o, kernels);
    SynthesisQueue queue;
    http::listen(o.http, [&](const http::Request & r, http::Reply & reply) {
        const std::string prefix = "/v1/models/";
        if (r.path == "/v1/audio/speech") {
            if (r.method != "POST") throw http::Error{405, "Use POST for speech"};
            speech(r.body, reply, models, queue);
        } else if (r.path == "/health" || r.path == "/v1/models" || r.path.rfind(prefix, 0) == 0) {
            if (r.method != "GET") throw http::Error{405, "Use GET for this endpoint"};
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
