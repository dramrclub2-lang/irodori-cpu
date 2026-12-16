#include "sentences.h"

#include <string_view>

#include "unicode.h"

namespace irodori {

std::vector<std::string> split_sentences(const std::string & text) {
    const auto chars = decode_utf8(text);
    std::vector<std::string> pieces;
    size_t start = 0, depth = 0;
    auto cut = [&](size_t end) {
        while (start < end && python_space(chars[start])) start++;
        while (start < end && python_space(chars[end - 1])) end--;
        if (start < end) pieces.push_back(encode_utf8({chars.begin() + start, chars.begin() + end}));
    };

    constexpr std::u32string_view always = U"。｡！？．", before_space = U".!?";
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
        if (depth == 0 && ((punctuation && (anywhere || python_space(c))) || c == '\n' || c == '\r')) {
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
    if (pieces.size() < 2) return {text};
    return pieces;
}

}  // namespace irodori
