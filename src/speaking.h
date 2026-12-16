#pragma once

#include <cstdint>
#include <string>

#include "synthesizer.h"

namespace irodori {

/** How a text becomes requests. */
enum class Split {
    /** Each sentence is a request of its own: serve. */
    Sentences,
    /** The text is one request, split only when it is refused as too long: the worker and say, whose caller chose it. */
    Refused,
};

/** A text's speech: the requests' times and counts summed, its samples left to `send`. */
struct Spoken {
    Synthesizer::Result totals;
    uint64_t samples = 0;
    int requests = 0;
    bool cancelled = false;
};

/**
 * Speaks `text` with the options and seed of `base` (whose text it replaces) in `voice`, passing the audio to `send` in
 * order as it is decoded, request after request. Split, the text's paragraphs (its lines) are cut into sentences, and a
 * sentence refused as too long (out_of_range naming the text) before any of its audio is halved at the comma nearest
 * its middle, or the space where it has no comma, until each piece is taken; a piece with nowhere left to halve fails.
 * The sentences are joined with 0.3 s of silence and the paragraphs with 0.7 s, and the halves with none, as the
 * irodori-cpu skill's read-aloud.py joined them. Several requests in the voice `none` would each draw a voice of their
 * own, so they are refused, asking for a voice (ROADMAP.md 7). The first request continues the base's preceding
 * speech, and the later ones are spoken on their own. Stops once `base.cancelled` says so.
 */
Spoken speak_text(Synthesizer & synth, const Request & base, const std::string & text, const Voice & voice, bool voice_none, Split split,
                  const Synthesizer::Audio & send);

}  // namespace irodori
