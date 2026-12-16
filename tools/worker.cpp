// The worker reads JSON Lines on stdin and answers on stdout as speech.cpp's `speech worker` does for synthesis: a
// `ready` line, then for each {"type":"synthesize","id","text","voice",...options} its `chunk` lines (base64 of 16-bit
// little-endian mono samples at the model's rate) and one `end` or `error`. A continuation is the `chunk` lines of the
// speech it follows ({"type":"chunk","id","seq":0,1,...,"pcm"}), which may interleave with other requests' lines, then
// its synthesize with their "sample_rate" and the speech's words as original_text. With --parallel N, N lanes speak
// the requests and answer as each ends.

#include "worker.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "error.h"
#include "json.h"
#include "models.h"
#include "parallel.h"
#include "speaking.h"
#include "wav.h"

namespace irodori {

namespace {

std::mutex g_line;

}  // namespace

void write_line(const std::string & line) {
    std::lock_guard<std::mutex> lock(g_line);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

namespace {

constexpr size_t kChunkSamples = 48000;

std::vector<int16_t> pcm16(const float * samples, size_t n) {
    std::vector<int16_t> out(n);
    for (size_t i = 0; i < n; i++) out[i] = irodori::pcm16(samples[i]);
    return out;
}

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
                write_line("{\"type\":\"chunk\",\"id\":" + json_string(job.id) + ",\"seq\":" + std::to_string(seq++) + ",\"pcm\":\"" +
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
        write_line("{\"type\":\"end\",\"id\":" + json_string(job.id) + ",\"seed\":" + std::to_string(r.seed) + ",\"samples\":" + std::to_string(sent) +
            ",\"stop\":\"complete\"" + times + stages_json(result.stages) + "}");
    } catch (const RequestError & e) {
        write_line(error_line(job.id, e.code, e.option, e.what()));
    } catch (const std::exception & e) {
        write_line(error_line(job.id, "internal", "", e.what()));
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

/** The chunks of a request that has not had its synthesize, the speech it continues. */
struct Collecting {
    int64_t next_seq = 0;
    std::vector<int16_t> pcm;
};

/** A whole number from `least` to INT_MAX, or none. */
std::optional<int64_t> whole_number(const JsonScalar & v, int64_t least) {
    const double * d = std::get_if<double>(&v);
    if (!d || *d != std::floor(*d) || *d < (double) least || *d > (double) INT_MAX) return std::nullopt;
    return (int64_t) *d;
}

std::string excerpt(const JsonScalar & v) {
    if (const auto * s = std::get_if<std::string>(&v)) return json_string(s->size() > 40 ? s->substr(0, 40) + "..." : *s);
    if (const auto * b = std::get_if<bool>(&v)) return *b ? "true" : "false";
    if (const auto * d = std::get_if<double>(&v)) {
        char n[32];
        std::snprintf(n, sizeof n, "%g", *d);
        return n;
    }
    return "null";
}

/** Adds a chunk's audio to `c`, as speech.cpp's worker reads one, or throws RequestError naming the member at fault. */
void read_chunk(const std::map<std::string, JsonScalar> & message, Collecting & c) {
    for (const auto & [key, value] : message) {
        if (key != "type" && key != "id" && key != "seq" && key != "pcm") {
            throw RequestError("invalid_argument", "chunk has no member \"" + key + "\"; its members are type, id, seq and pcm", key);
        }
    }
    const auto seq = message.find("seq");
    if (seq == message.end()) throw RequestError("invalid_argument", "the message has no \"seq\", the chunk's number in its request", "seq");
    const std::optional<int64_t> n = whole_number(seq->second, 0);
    if (!n) throw RequestError("invalid_argument", "\"seq\" is " + excerpt(seq->second) + "; give the chunk's number in its request as a whole number from 0", "seq");
    if (*n != c.next_seq) {
        throw RequestError("invalid_argument", "the chunk's \"seq\" is " + std::to_string(*n) + " where " + std::to_string(c.next_seq) +
                                                   " comes next; send a request's chunks in order from 0",
                           "seq");
    }
    const auto pcm = message.find("pcm");
    const std::string * text = pcm == message.end() ? nullptr : std::get_if<std::string>(&pcm->second);
    if (!text) {
        throw RequestError("invalid_argument",
                           pcm == message.end() ? "the chunk has no \"pcm\", its audio as base64 of 16-bit little-endian samples"
                                                : "\"pcm\" is " + excerpt(pcm->second) + "; give it as a string",
                           "pcm");
    }
    std::string bytes;
    try {
        bytes = base64_decode(*text);
    } catch (const std::invalid_argument & e) {
        throw RequestError("invalid_argument", std::string("the chunk's \"pcm\" is not base64: ") + e.what(), "pcm");
    }
    if (bytes.size() % 2 != 0) throw RequestError("invalid_argument", "the chunk's \"pcm\" holds an odd number of bytes; it is 16-bit samples", "pcm");
    const size_t at = c.pcm.size();
    c.pcm.resize(at + bytes.size() / 2);
    for (size_t i = 0; i < bytes.size() / 2; i++) c.pcm[at + i] = (int16_t) (uint16_t) ((uint8_t) bytes[2 * i] | (uint8_t) bytes[2 * i + 1] << 8);
    c.next_seq++;
}

}  // namespace

int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model) {
    const Values defaults = flag_values(o, options, true);
    std::map<std::string, Voice> voices;
    voices["none"] = Voice{};
    for (const auto & [name, path] : o.voices) voices[name] = synth.load_voice(path);
    synth.release_speaker_encoder();
    std::string names;
    for (const auto & [name, voice] : voices) names += (names.empty() ? "" : ",") + json_string(name);
    const std::string information = ",\"defaults\":" + values_json(defaults) + ",\"model\":{\"name\":" + json_string(info_name(model, synth)) +
                                    ",\"sample_rate\":" + std::to_string(synth.sample_rate()) + ",\"voices\":[" + names + "],\"low_memory\":" +
                                    (synth.low_memory() ? "true" : "false") + ",\"precision\":" + json_string(precisions_name(o.precision)) +
                                    ",\"parallel\":" + std::to_string(o.parallel) + ",\"options\":" + options.json() + "}";
    // With --parallel 1 the reading thread speaks each request itself, as before there were lanes.
    std::optional<Lanes> lanes;
    if (o.parallel > 1) lanes.emplace(synth, o.parallel, lane_threads(o.parallel));
    write_line("{\"type\":\"ready\",\"protocol\":4" + information + "}");
    std::random_device device;
    // The requests collecting chunks, and the ids of those answered while they did, whose later chunks are dropped up
    // to their synthesize, which frees the id, or a chunk 0, which starts a new request under it.
    std::map<std::string, Collecting> collecting;
    std::set<std::string> dropping;
    for (std::string line; std::getline(std::cin, line);) {
        if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
        std::string id;
        bool named = true;  // whether an error names the request, which a line under an id in flight does not
        try {
            auto request = parse_flat_object(line);
            for (auto it = request.begin(); it != request.end();) {
                it = std::holds_alternative<std::nullptr_t>(it->second) ? request.erase(it) : std::next(it);
            }
            const auto member = [&](const char * key) -> const JsonScalar * {
                const auto it = request.find(key);
                return it == request.end() ? nullptr : &it->second;
            };
            const JsonScalar * id_value = member("id");
            if (!id_value || !std::holds_alternative<std::string>(*id_value)) throw RequestError("invalid_argument", "a request needs a string id", "id");
            id = std::get<std::string>(*id_value);
            const JsonScalar * type = member("type");
            if (!type || !std::holds_alternative<std::string>(*type)) throw RequestError("invalid_argument", "a request needs a type", "type");
            const std::string kind = std::get<std::string>(*type);
            if (kind == "cancel") {
                // A request collecting chunks ends at once; the others have had their answer, as requests run in turn.
                if (collecting.erase(id)) {
                    dropping.insert(id);
                    write_line("{\"type\":\"cancelled\",\"id\":" + json_string(id) + "}");
                }
                continue;
            }
            if (kind == "chunk") {
                if (dropping.count(id)) {
                    const JsonScalar * seq = member("seq");
                    if (!seq || whole_number(*seq, 0) != std::optional<int64_t>(0)) continue;
                    dropping.erase(id);
                }
                if (!synth.continues()) {
                    dropping.insert(id);
                    throw RequestError("unsupported", model.str("general.name") + " continues no speech, so it takes synthesize alone; chunk needs a model that continues audio",
                                       "type");
                }
                try {
                    read_chunk(request, collecting[id]);
                } catch (const RequestError &) {
                    collecting.erase(id);
                    dropping.insert(id);
                    throw;
                }
                continue;
            }
            if (collecting.count(id) && kind != "synthesize") {
                named = false;
                throw RequestError("invalid_argument", "a request under the id " + json_string(id) + " has not had its answer; give the " + kind +
                                                           " an id that no request in flight has",
                                   "id");
            }
            if (kind == "info") {
                write_line("{\"type\":\"end\",\"id\":" + json_string(id) + information + "}");
                continue;
            }
            if (kind != "synthesize") throw RequestError("unsupported", "this worker answers chunk, synthesize, info and cancel", "type");
            // A synthesize ends the chunks under its id: the speech it continues, or a refused request's, which it frees.
            if (dropping.erase(id)) continue;
            std::optional<Collecting> chunks;
            if (const auto it = collecting.find(id); it != collecting.end()) {
                chunks = std::move(it->second);
                collecting.erase(it);
            }
            int sample_rate = 0;
            if (const JsonScalar * rate = member("sample_rate")) {
                if (!chunks) {
                    throw RequestError("invalid_argument",
                                       "synthesize has \"sample_rate\", the rate of the chunks' audio, without chunks before it; send the speech it "
                                       "continues as chunk lines under its id, or leave out sample_rate",
                                       "sample_rate");
                }
                const std::optional<int64_t> n = whole_number(*rate, 1);
                if (!n) throw RequestError("invalid_argument", "\"sample_rate\" is " + excerpt(*rate) + "; give the rate of the chunks' audio in Hz as a whole number from 1", "sample_rate");
                sample_rate = (int) *n;
            } else if (chunks) {
                throw RequestError("invalid_argument", "the message has no \"sample_rate\", the rate of the chunks' audio in Hz", "sample_rate");
            }
            const JsonScalar * text = member("text");
            if (!text || !std::holds_alternative<std::string>(*text)) throw RequestError("invalid_argument", "a synthesis needs a text", "text");
            Values values = defaults;
            for (const auto & [key, value] : request) {
                if (key != "type" && key != "id" && key != "text" && key != "sample_rate") values[key] = value;
            }
            const auto voice = values.find("voice");
            if (voice == values.end() || !std::holds_alternative<std::string>(voice->second)) {
                throw RequestError("invalid_argument", "a synthesis needs a voice: none or one added", "voice");
            }
            const auto found = voices.find(std::get<std::string>(voice->second));
            if (found == voices.end()) throw RequestError("invalid_argument", "no voice named " + std::get<std::string>(voice->second) + " was added", "voice");
            const uint64_t drawn = ((uint64_t) device() << 32 | device()) & ((1ull << 53) - 1);
            Request r = options.request(std::get<std::string>(*text), values, drawn);
            // The audio of the chunks, where they hold some, is the speech the synthesis continues.
            if (chunks && !chunks->pcm.empty()) {
                auto preceding = std::make_shared<Preceding>();
                preceding->samples.resize(chunks->pcm.size());
                for (size_t i = 0; i < chunks->pcm.size(); i++) preceding->samples[i] = (float) chunks->pcm[i] / 32768.0f;
                preceding->sample_rate = sample_rate;
                r.preceding = std::move(preceding);
            }
            Job job{id, std::move(r), &found->second, found->first == "none"};
            if (lanes) lanes->push(std::move(job));
            else speak(synth, job);
        } catch (const RequestError & e) {
            write_line(error_line(named ? id : "", e.code, e.option, e.what()));
        } catch (const std::exception & e) {
            write_line(error_line(named ? id : "", "internal", "", e.what()));
        }
    }
    for (const auto & entry : collecting) {
        write_line(error_line(entry.first, "invalid_argument", "", "stdin closed before the request's synthesize line, so the speech its chunks begin was not made"));
    }
    return 0;
}

}  // namespace irodori
