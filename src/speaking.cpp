#include "speaking.h"

#include <cmath>
#include <optional>
#include <utility>
#include <vector>

#include "error.h"
#include "sentences.h"
#include "unicode.h"

namespace irodori {

namespace {

// read-aloud.py's --pause and --paragraph-pause, which the maintainer kept for the worker and serve over speech.cpp's
// 0.9 s topped up from each join's own silence (2026-12-16).
constexpr double kSentencePause = 0.3, kParagraphPause = 0.7;

bool too_long(const RequestError & e) { return e.code == "out_of_range" && e.option == "text"; }

std::string excerpt(const std::string & text) {
    const auto chars = decode_utf8(text);
    return chars.size() <= 24 ? text : encode_utf8({chars.begin(), chars.begin() + 24}) + "…";
}

/** The text's lines, without the spaces around them, those of nothing but spaces left out. */
std::vector<std::string> paragraphs(const std::string & text) {
    std::vector<std::string> out;
    size_t at = 0;
    while (at <= text.size()) {
        const size_t end = std::min(text.find_first_of("\r\n", at), text.size());
        const auto spans = cut_spans(text.substr(at, end - at), Cut::Words);
        if (!spans.empty()) out.push_back(text.substr(at + spans.front().first, spans.back().second - spans.front().first));
        at = end + 1;
    }
    return out;
}

/** The text in two at the comma nearest its middle, or at the space nearest it where it has no comma. */
std::optional<std::pair<std::string, std::string>> halves(const std::string & text) {
    for (const Cut cut : {Cut::Clauses, Cut::Words}) {
        const auto spans = cut_spans(text, cut);
        if (spans.size() < 2) continue;
        const double middle = (double) text.size() / 2;
        size_t best = 1;
        for (size_t k = 2; k < spans.size(); k++) {
            if (std::fabs((double) spans[k - 1].second - middle) < std::fabs((double) spans[best - 1].second - middle)) best = k;
        }
        return std::make_pair(text.substr(spans.front().first, spans[best - 1].second - spans.front().first),
                              text.substr(spans[best].first, spans.back().second - spans[best].first));
    }
    return std::nullopt;
}

class Speaker {
public:
    Speaker(Synthesizer & synth, const Request & base, const Voice & voice, bool voice_none, const Synthesizer::Audio & send)
        : synth_(synth), base_(base), voice_(voice), voice_none_(voice_none), send_(send) {}

    Spoken speak_text(const std::string & text, Split split) {
        if (split == Split::Refused && request(text) != Outcome::TooLong) return spoken_;
        std::vector<std::pair<std::string, double>> sentences;
        const std::vector<std::string> lines = paragraphs(text);
        for (const std::string & line : lines) {
            const std::vector<std::string> cut = cut_text(line, Cut::Sentences);
            for (size_t i = 0; i < cut.size(); i++) {
                sentences.push_back({cut[i], sentences.empty() ? 0.0 : i == 0 ? kParagraphPause : kSentencePause});
            }
        }
        if (sentences.empty()) sentences.push_back({text, 0.0});
        if (sentences.size() > 1) refuse_none();
        for (const auto & [sentence, pause] : sentences) {
            if (pause > 0) silence(pause);
            if (!speak(sentence)) break;
        }
        return spoken_;
    }

private:
    enum class Outcome { Spoken, TooLong, Stopped };

    /**
     * One request of `text`; TooLong where it is refused as too long before any of its audio. Only the first request
     * that speaks continues the base's preceding speech, as in speech.cpp's tools; the later ones are spoken on their own.
     */
    Outcome request(const std::string & text) {
        Request r = base_;
        r.text = text;
        if (spoken_.requests > 0) {
            r.preceding.reset();
            r.original_text.clear();
        }
        uint64_t received = 0;
        Synthesizer::Result result;
        try {
            result = synth_.synthesize(r, voice_, [&](const float * s, int64_t n) {
                received += (uint64_t) n;
                pass(s, n);
            });
        } catch (const RequestError & e) {
            if (!too_long(e) || received > 0) throw;
            refused_.emplace(e);
            return Outcome::TooLong;
        }
        add(result);
        if (base_.cancelled && base_.cancelled()) {
            spoken_.cancelled = true;
            return Outcome::Stopped;
        }
        return Outcome::Spoken;
    }

    /** `text` as one request, or in halves where it is too long; false once stopped. */
    bool speak(const std::string & text) {
        const Outcome o = request(text);
        if (o != Outcome::TooLong) return o == Outcome::Spoken;
        const auto h = halves(text);
        if (!h) {
            throw RequestError(refused_->code, "\"" + excerpt(text) + "\" has no comma or space to split it at, and is too long for one request: " + refused_->what(),
                               refused_->option);
        }
        refuse_none();
        return speak(h->first) && speak(h->second);
    }

    void refuse_none() const {
        if (voice_none_) {
            throw RequestError("invalid_argument",
                               "the text takes several requests, and in the voice none each would draw a voice of its own; give a voice", "voice");
        }
    }

    void pass(const float * s, int64_t n) {
        spoken_.samples += (uint64_t) n;
        if (send_) send_(s, n);
    }

    void silence(double seconds) {
        const std::vector<float> zeros((size_t) std::lround(seconds * synth_.output_rate(base_)), 0.0f);
        pass(zeros.data(), (int64_t) zeros.size());
    }

    void add(const Synthesizer::Result & r) {
        Synthesizer::Result & t = spoken_.totals;
        t.frames += r.frames;
        t.tokens += r.tokens;
        t.text_seconds += r.text_seconds;
        t.sampling_seconds += r.sampling_seconds;
        t.codec_seconds += r.codec_seconds;
        for (int i = 0; i < kStages; i++) {
            t.stages.seconds[i] += r.stages.seconds[i];
            t.stages.macs[i] += r.stages.macs[i];
        }
        spoken_.requests++;
    }

    Synthesizer & synth_;
    const Request & base_;
    const Voice & voice_;
    const bool voice_none_;
    const Synthesizer::Audio & send_;
    std::optional<RequestError> refused_;
    Spoken spoken_;
};

}  // namespace

Spoken speak_text(Synthesizer & synth, const Request & base, const std::string & text, const Voice & voice, bool voice_none, Split split,
                  const Synthesizer::Audio & send) {
    return Speaker(synth, base, voice, voice_none, send).speak_text(text, split);
}

}  // namespace irodori
