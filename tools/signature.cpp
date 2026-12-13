#include "signature.h"

#include <cstring>
#include <stdexcept>

#include "p256.h"
#include "sha256.h"
#include "sha512.h"

namespace irodori {

namespace {

constexpr const char * kKeyType = "ecdsa-sha2-nistp256";
constexpr const char * kBegin = "-----BEGIN SSH SIGNATURE-----";
constexpr const char * kEnd = "-----END SSH SIGNATURE-----";

[[noreturn]] void refuse(const std::string & why) {
    throw std::runtime_error(why);
}

int base64_value(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

// Strict base64: groups of four, padding only at the end, no bits left over.
std::string base64_decode(const std::string & text) {
    if (text.size() % 4 != 0) refuse("the base64 is not in groups of four characters");
    std::string out;
    for (size_t at = 0; at < text.size(); at += 4) {
        const bool last = at + 4 == text.size();
        const int pad = last ? (text[at + 3] == '=') + (text[at + 2] == '=') : 0;
        if (pad == 1 && text[at + 2] == '=') refuse("the base64 has padding in the middle");
        int v[4];
        for (int i = 0; i < 4 - pad; i++) {
            v[i] = base64_value(text[at + i]);
            if (v[i] < 0) refuse("the base64 has a character outside its alphabet");
        }
        out += (char) (v[0] << 2 | v[1] >> 4);
        if (pad == 2) {
            if (v[1] & 0xF) refuse("the base64 has bits left over");
            break;
        }
        out += (char) ((v[1] & 0xF) << 4 | v[2] >> 2);
        if (pad == 1) {
            if (v[2] & 0x3) refuse("the base64 has bits left over");
            break;
        }
        out += (char) ((v[2] & 0x3) << 6 | v[3]);
    }
    return out;
}

// RFC 4251's encoding: a uint32 is big-endian, a string its uint32 length and its bytes.
class Reader {
public:
    explicit Reader(const std::string & bytes) : bytes_(bytes) {}

    uint32_t u32() {
        if (bytes_.size() - at_ < 4) refuse("the signature ends early");
        uint32_t v = 0;
        for (int i = 0; i < 4; i++) v = v << 8 | (uint8_t) bytes_[at_++];
        return v;
    }

    std::string string() {
        const uint32_t n = u32();
        if (bytes_.size() - at_ < n) refuse("the signature ends early");
        const std::string s = bytes_.substr(at_, n);
        at_ += n;
        return s;
    }

    std::string raw(size_t n) {
        if (bytes_.size() - at_ < n) refuse("the signature ends early");
        const std::string s = bytes_.substr(at_, n);
        at_ += n;
        return s;
    }

    void done() const {
        if (at_ != bytes_.size()) refuse("the signature has bytes after its last field");
    }

private:
    const std::string & bytes_;
    size_t at_ = 0;
};

void put_string(std::string & out, const std::string & s) {
    for (int shift = 24; shift >= 0; shift -= 8) out += (char) (s.size() >> shift);
    out += s;
}

// An mpint (RFC 4251) that must be positive and fit 32 bytes, as 32 big-endian bytes.
void scalar(const std::string & mpint, uint8_t out[32]) {
    std::string v = mpint;
    if (!v.empty() && (v[0] & 0x80)) refuse("the signature has a negative number");
    if (!v.empty() && v[0] == 0) {
        if (v.size() == 1 || !(v[1] & 0x80)) refuse("the signature has a number with a needless leading zero");
        v.erase(0, 1);
    }
    if (v.size() > 32) refuse("the signature has a number too large for P-256");
    std::memset(out, 0, 32);
    std::memcpy(out + 32 - v.size(), v.data(), v.size());
}

}  // namespace

std::vector<SigningKey> parse_signing_keys(const std::string & text) {
    std::vector<SigningKey> keys;
    size_t at = 0;
    while (at < text.size()) {
        size_t end = text.find('\n', at);
        if (end == std::string::npos) end = text.size();
        const std::string line = text.substr(at, end - at);
        at = end + 1;
        if (line.empty() || line[0] == '#') continue;
        const size_t space = line.find(' ');
        const size_t space2 = space == std::string::npos ? space : line.find(' ', space + 1);
        if (space2 == std::string::npos || line.substr(0, space) != kKeyType) {
            refuse("a signing key's line is not \"ecdsa-sha2-nistp256 <base64> <name>\": " + line);
        }
        SigningKey key;
        key.blob = base64_decode(line.substr(space + 1, space2 - space - 1));
        key.name = line.substr(space2 + 1);
        Reader r(key.blob);
        const std::string type = r.string(), curve = r.string(), q = r.string();
        r.done();
        if (type != kKeyType || curve != "nistp256" || q.size() != 65 || q[0] != 4) refuse("the signing key " + key.name + " is not P-256");
        std::memcpy(key.point, q.data() + 1, 64);
        keys.push_back(key);
    }
    return keys;
}

std::string verify_signature(const std::string & message, const std::string & armored, const std::string & name_space,
                             const std::vector<SigningKey> & keys) {
    const size_t begin = armored.find(kBegin);
    const size_t end = armored.find(kEnd);
    if (begin == std::string::npos || end == std::string::npos || end < begin) refuse("it is not an SSH signature");
    std::string text;
    for (size_t i = begin + std::strlen(kBegin); i < end; i++) {
        if (armored[i] != '\n' && armored[i] != '\r') text += armored[i];
    }
    const std::string blob = base64_decode(text);

    Reader r(blob);
    if (r.raw(6) != "SSHSIG") refuse("it is not an SSH signature");
    if (r.u32() != 1) refuse("the SSH signature is of a version other than 1");
    const std::string public_key = r.string();
    const std::string signed_space = r.string();
    const std::string reserved = r.string();
    const std::string hash = r.string();
    const std::string signature = r.string();
    r.done();

    const SigningKey * key = nullptr;
    for (const SigningKey & k : keys) {
        if (k.blob == public_key) key = &k;
    }
    if (!key) refuse("it is signed by a key this irodori-cpu does not know");
    if (signed_space != name_space) refuse("it is signed for \"" + signed_space + "\", not \"" + name_space + "\"");
    if (!reserved.empty()) refuse("its reserved field is not empty");
    if (hash != "sha512") refuse("it hashes the message with " + hash + ", not sha512");

    Reader sr(signature);
    if (sr.string() != kKeyType) refuse("its signature is not ECDSA P-256");
    const std::string pair = sr.string();
    sr.done();
    Reader pr(pair);
    uint8_t rs[2][32];
    scalar(pr.string(), rs[0]);
    scalar(pr.string(), rs[1]);
    pr.done();

    Sha512 m;
    m.update(message.data(), message.size());
    const auto digest = m.digest();
    std::string data = "SSHSIG";
    put_string(data, name_space);
    put_string(data, reserved);
    put_string(data, hash);
    put_string(data, std::string(digest.begin(), digest.end()));
    Sha256 d;
    d.update(data.data(), data.size());
    const auto h = d.digest();
    if (!p256_verify(key->point, h.data(), rs[0], rs[1])) refuse("the signature does not match the message");
    return key->name;
}

}  // namespace irodori
