#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace irodori {

/** Where a text is cut: after its sentences, after its clauses, or at its spaces. */
enum class Cut { Sentences, Clauses, Words };

/**
 * The pieces of `text`, as byte ranges [begin, end), cut after each end of a sentence (。｡！？． always; . ! ? where a
 * space or the end follows; a line break), or after each comma (、､，； always; , ; where a space or the end follows),
 * with the closing marks that follow them, or at each run of spaces; each without the spaces around it. v5's tags are
 * never cut: a cut inside [笑い] or between <whisper> and </whisper> moves past them.
 */
std::vector<std::pair<size_t, size_t>> cut_spans(const std::string & text, Cut cut);

/** The text of each of cut_spans(), or the text whole where it has one piece. */
std::vector<std::string> cut_text(const std::string & text, Cut cut);

inline std::vector<std::string> split_sentences(const std::string & text) { return cut_text(text, Cut::Sentences); }

}  // namespace irodori
