#include "json.h"

#include <cstdio>
#include <cstdlib>

#include "error.h"
#include "unicode.h"

namespace irodori {

namespace {

class Parser {
public:
    explicit Parser(const std::string & s, bool speech = false) : s_(s), speech_(speech) {}

    std::map<std::string, JsonScalar> object() {
        std::map<std::string, JsonScalar> out;
        expect('{');
        if (peek() == '}') {
            at_++;
            return end(out);
        }
        while (true) {
            key_ = string();
            expect(':');
            if (speech_ && out.count(key_)) fail("duplicate member");
            if (speech_ && key_ == "voice" && peek() == '{') {
                expect('{');
                if (string() != "id") fail("voice needs an id");
                expect(':');
                out[key_] = string();
                expect('}');
            } else {
                out[key_] = scalar();
            }
            key_.clear();
            const char c = next();
            if (c == '}') return end(out);
            if (c != ',') fail("expected , or }");
        }
    }

private:
    std::map<std::string, JsonScalar> end(std::map<std::string, JsonScalar> & out) {
        space();
        if (at_ != s_.size()) fail("text after the object");
        return std::move(out);
    }

    [[noreturn]] void fail(const char * what) const {
        if (speech_) throw RequestError("invalid_argument", std::string(what) + " at byte " + std::to_string(at_), key_);
        throw std::runtime_error(std::string("not a flat JSON object: ") + what + " at " + std::to_string(at_));
    }

    void space() {
        while (at_ < s_.size() && (s_[at_] == ' ' || s_[at_] == '\t' || s_[at_] == '\r' || s_[at_] == '\n')) at_++;
    }
    char peek() {
        space();
        if (at_ >= s_.size()) fail("the line ends");
        return s_[at_];
    }
    char next() {
        const char c = peek();
        at_++;
        return c;
    }
    void expect(char c) {
        if (next() != c) fail((std::string("expected ") + c).c_str());
    }

    JsonScalar scalar() {
        const char c = peek();
        if (c == '"') return string();
        if (c == '{' || c == '[') fail("a nested object or array");
        for (const char * word : {"true", "false", "null"}) {
            if (s_.compare(at_, std::char_traits<char>::length(word), word) == 0) {
                at_ += std::char_traits<char>::length(word);
                if (word[0] == 'n') return nullptr;
                return word[0] == 't';
            }
        }
        const size_t start = at_;
        auto digits = [&] {
            const size_t begin = at_;
            while (s_[at_] >= '0' && s_[at_] <= '9') at_++;
            if (at_ == begin) fail("expected a digit");
        };
        if (s_[at_] == '-') at_++;
        if (s_[at_] == '0') at_++;
        else digits();
        if (s_[at_] == '.') {
            at_++;
            digits();
        }
        if (s_[at_] == 'e' || s_[at_] == 'E') {
            at_++;
            if (s_[at_] == '+' || s_[at_] == '-') at_++;
            digits();
        }
        return std::strtod(s_.c_str() + start, nullptr);
    }

    void utf8(std::string & out, uint32_t cp) {
        if (cp < 0x80) {
            out += (char) cp;
        } else if (cp < 0x800) {
            out += (char) (0xc0 | (cp >> 6));
            out += (char) (0x80 | (cp & 0x3f));
        } else if (cp < 0x10000) {
            out += (char) (0xe0 | (cp >> 12));
            out += (char) (0x80 | ((cp >> 6) & 0x3f));
            out += (char) (0x80 | (cp & 0x3f));
        } else {
            out += (char) (0xf0 | (cp >> 18));
            out += (char) (0x80 | ((cp >> 12) & 0x3f));
            out += (char) (0x80 | ((cp >> 6) & 0x3f));
            out += (char) (0x80 | (cp & 0x3f));
        }
    }

    uint32_t hex4() {
        if (at_ + 4 > s_.size()) fail("a short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) {
            const char c = s_[at_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v += c - '0';
            else if (c >= 'a' && c <= 'f') v += c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v += c - 'A' + 10;
            else fail("expected a hex digit");
        }
        return v;
    }

    std::string string() {
        expect('"');
        std::string out;
        while (true) {
            if (at_ >= s_.size()) fail("an unterminated string");
            const char c = s_[at_++];
            if ((unsigned char) c < 0x20) fail("unescaped control character");
            if (c == '"') return out;
            if (c != '\\') {
                out += c;
                continue;
            }
            if (at_ >= s_.size()) fail("an unterminated escape");
            const char e = s_[at_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xd800 && cp < 0xdc00) {
                        if (s_.compare(at_, 2, "\\u") != 0) fail("missing low surrogate");
                        at_ += 2;
                        const uint32_t low = hex4();
                        if (low < 0xdc00 || low >= 0xe000) fail("invalid low surrogate");
                        cp = 0x10000 + ((cp - 0xd800) << 10) + (low - 0xdc00);
                    }
                    if (cp >= 0xdc00 && cp < 0xe000) fail("unpaired low surrogate");
                    utf8(out, cp);
                    break;
                }
                default: fail("an unknown escape");
            }
        }
    }

    const std::string & s_;
    bool speech_;
    std::string key_;
    size_t at_ = 0;
};

}  // namespace

std::map<std::string, JsonScalar> parse_flat_object(const std::string & line) { return Parser(line).object(); }

std::map<std::string, JsonScalar> parse_speech_object(const std::string & body) {
    try {
        decode_utf8(body);
    } catch (const std::runtime_error & e) {
        throw RequestError("invalid_argument", e.what(), "");
    }
    return Parser(body, true).object();
}

std::string json_string(const std::string & s) {
    std::string out = "\"";
    for (const char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if ((unsigned char) c < 0x20) {
                    char u[8];
                    std::snprintf(u, sizeof u, "\\u%04x", (unsigned) (unsigned char) c);
                    out += u;
                } else {
                    out += c;
                }
        }
    }
    return out + "\"";
}

std::string base64(const uint8_t * data, size_t n) {
    static const char * k = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((n + 2) / 3 * 4);
    for (size_t i = 0; i < n; i += 3) {
        const uint32_t v = (uint32_t) data[i] << 16 | (i + 1 < n ? (uint32_t) data[i + 1] << 8 : 0) | (i + 2 < n ? data[i + 2] : 0);
        out += k[(v >> 18) & 63];
        out += k[(v >> 12) & 63];
        out += i + 1 < n ? k[(v >> 6) & 63] : '=';
        out += i + 2 < n ? k[v & 63] : '=';
    }
    return out;
}

std::string base64_decode(const std::string & text) {
    if (text.size() % 4 != 0) throw std::invalid_argument("its length is not a multiple of 4");
    std::string out;
    out.reserve(text.size() / 4 * 3);
    for (size_t i = 0; i < text.size(); i += 4) {
        uint32_t v = 0;
        int pad = 0;
        for (size_t j = 0; j < 4; j++) {
            const char c = text[i + j];
            int d = c >= 'A' && c <= 'Z' ? c - 'A' : c >= 'a' && c <= 'z' ? c - 'a' + 26 : c >= '0' && c <= '9' ? c - '0' + 52 : c == '+' ? 62 : c == '/' ? 63 : -1;
            if (c == '=' && i + 4 == text.size() && j >= 2) {
                pad++;
                d = 0;
            } else if (d < 0 || pad > 0) {
                throw std::invalid_argument("it holds " + (c == '=' ? std::string("padding before its end") : "a character outside base64") + " at " +
                                            std::to_string(i + j));
            }
            v = v << 6 | (uint32_t) d;
        }
        out += (char) (v >> 16);
        if (pad < 2) out += (char) (v >> 8 & 0xFF);
        if (pad < 1) out += (char) (v & 0xFF);
    }
    return out;
}

}  // namespace irodori
