#include "sentences.h"

#include <string_view>

#include "unicode.h"

namespace irodori {

std::vector<std::pair<size_t, size_t>> cut_spans(const std::string & text, Cut how) {
    const auto chars = decode_utf8(text);
    std::vector<size_t> bytes(chars.size() + 1, 0);
    for (size_t i = 0; i < chars.size(); i++) bytes[i + 1] = bytes[i] + encode_utf8({chars[i]}).size();
    std::vector<std::pair<size_t, size_t>> pieces;
    size_t start = 0, depth = 0;
    auto cut = [&](size_t end) {
        while (start < end && python_space(chars[start])) start++;
        while (start < end && python_space(chars[end - 1])) end--;
        if (start < end) pieces.push_back({bytes[start], bytes[end]});
    };

    const std::u32string_view always = how == Cut::Sentences ? U"。｡！？．" : how == Cut::Clauses ? U"、､，；" : U"";
    const std::u32string_view before_space = how == Cut::Sentences ? U".!?" : how == Cut::Clauses ? U",;" : U"";
    constexpr std::u32string_view closing = U"」』）】〕〉》］｝｣”’\"')]}";
    bool punctuation = false, anywhere = false;
    for (size_t i = 0; i < chars.size();) {
        const uint32_t c = chars[i];
        if (always.find(c) != always.npos || before_space.find(c) != before_space.npos) {
            punctuation = true;
            anywhere |= always.find(c) != always.npos;
            i++;
            continue;
        }
        if (punctuation && closing.find(c) != closing.npos) {
            i++;
            continue;
        }
        // In <soft>はい。</soft> the cut belongs after the closing tag, including at nested depths.
        const bool closes = c == '<' && i + 1 < chars.size() && chars[i + 1] == '/';
        const bool ends = how == Cut::Words ? python_space(c)
                          : (punctuation && (anywhere || python_space(c))) || (how == Cut::Sentences && (c == '\n' || c == '\r'));
        if (depth == 0 && ends) {
            cut(i);
            start = i;
        }
        if (c == '[' || c == '<') {
            const uint32_t end = c == '[' ? ']' : '>';
            size_t j = i + 1;
            while (j < chars.size() && chars[j] != c && chars[j] != end) j++;
            if (j < chars.size() && chars[j] == end) {
                i = j + 1;
                if (closes && depth) {
                    depth--;
                    continue;
                }
                if (c == '<' && !closes) depth++;
                punctuation = anywhere = false;
                continue;
            }
        }
        punctuation = anywhere = false;
        i++;
    }
    cut(chars.size());
    return pieces;
}

std::vector<std::string> cut_text(const std::string & text, Cut cut) {
    const auto spans = cut_spans(text, cut);
    if (spans.size() < 2) return {text};
    std::vector<std::string> pieces;
    for (const auto & [begin, end] : spans) pieces.push_back(text.substr(begin, end - begin));
    return pieces;
}

}  // namespace irodori
