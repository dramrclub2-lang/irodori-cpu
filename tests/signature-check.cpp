// Checks what `update` verifies a release with: SHA-512 against Python's hashlib, ECDSA P-256 against Wycheproof's
// vectors and OpenSSL's verdicts on random signatures and changes of them, and SSH signatures made by ssh-keygen,
// which must hold only for a known key, the release namespace and SHA-512, and the message they were made of. The data
// comes from tests/make-signature-data.py.
//
// usage: signature-check tests/data/signature
//        signature-check --verify KEYS MESSAGE SIGNATURE   checks one signature as update does (sign.sh)

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "p256.h"
#include "release.h"
#include "sha256.h"
#include "sha512.h"
#include "signature.h"

using namespace irodori;

namespace {

int failed = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL  %s\n", what.c_str());
        failed++;
    }
}

std::string read(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

std::vector<uint8_t> unhex(const std::string & h) {
    std::vector<uint8_t> out;
    if (h == "-") return out;
    for (size_t i = 0; i + 1 < h.size(); i += 2) out.push_back((uint8_t) std::stoi(h.substr(i, 2), nullptr, 16));
    return out;
}

std::string hex(const uint8_t * p, size_t n) {
    static const char digits[] = "0123456789abcdef";
    std::string out;
    for (size_t i = 0; i < n; i++) {
        out += digits[p[i] >> 4];
        out += digits[p[i] & 0xF];
    }
    return out;
}

void sha512_vectors(const std::string & path) {
    std::istringstream lines(read(path));
    int n = 0;
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        size_t length;
        std::string expected;
        f >> length >> expected;
        std::string m(length, '\0');
        for (size_t i = 0; i < length; i++) m[i] = (char) ((7 * i + 3) & 0xFF);
        // Fed in uneven pieces, so that the buffering across blocks is checked too.
        Sha512 h;
        for (size_t at = 0, piece = 1; at < length; at += piece, piece = piece % 131 + 7) h.update(m.data() + at, std::min(piece, length - at));
        const auto d = h.digest();
        check(hex(d.data(), d.size()) == expected, "SHA-512 of " + std::to_string(length) + " bytes");
        n++;
    }
    std::printf("SHA-512: %d messages\n", n);
}

// Lines "valid|invalid X||Y message r||s"; a signature that is not 64 bytes is one P1363 cannot even carry.
void p256_vectors(const std::string & path, const char * source) {
    std::istringstream lines(read(path));
    int valid = 0, invalid = 0;
    for (std::string line; std::getline(lines, line);) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream f(line);
        std::string result, key, message, signature;
        f >> result >> key >> message >> signature;
        const std::vector<uint8_t> q = unhex(key), m = unhex(message), sig = unhex(signature);
        bool ok = false;
        if (sig.size() == 64) {
            Sha256 h;
            h.update(m.data(), m.size());
            const auto d = h.digest();
            ok = p256_verify(q.data(), d.data(), sig.data(), sig.data() + 32);
        }
        check(ok == (result == "valid"), std::string(source) + ": " + line.substr(0, 60) + "... is " + result);
        (result == "valid" ? valid : invalid)++;
    }
    std::printf("P-256, %s: %d valid and %d invalid signatures\n", source, valid, invalid);
}

void refused(const std::string & message, const std::string & armored, const std::string & name_space,
             const std::vector<SigningKey> & keys, const std::string & what) {
    try {
        verify_signature(message, armored, name_space, keys);
        check(false, what + " was accepted");
    } catch (const std::runtime_error & e) {
        std::printf("      %s: %s\n", what.c_str(), e.what());
    }
}

void ssh_signatures(const std::string & dir) {
    const std::vector<SigningKey> keys = parse_signing_keys(read(dir + "/keys.pub"));
    check(keys.size() == 2 && keys[0].name == "test-a" && keys[1].name == "test-b", "keys.pub gives test-a and test-b");
    const std::string s = dir + "/sshsig/";
    const std::string message = read(s + "message.txt");
    const std::string ns = kReleaseNamespace;
    try {
        check(verify_signature(message, read(s + "a.sig"), ns, keys) == "test-a", "a.sig is test-a's");
        check(verify_signature(message, read(s + "b.sig"), ns, keys) == "test-b", "b.sig is test-b's");
    } catch (const std::runtime_error & e) {
        check(false, std::string("a good signature was refused: ") + e.what());
    }
    std::printf("SSH signatures refused, and why:\n");
    refused(message + "x", read(s + "a.sig"), ns, keys, "a changed message");
    refused(message.substr(1), read(s + "a.sig"), ns, keys, "a shortened message");
    refused(message, read(s + "a.sig"), "file", keys, "another namespace asked for");
    refused(message, read(s + "namespace.sig"), ns, keys, "a signature in the namespace file");
    refused(message, read(s + "sha256.sig"), ns, keys, "a signature of SHA-256");
    refused(message, read(s + "unknown-key.sig"), ns, keys, "a signature by another key");
    refused(message, read(s + "a.sig"), ns, {keys[1]}, "a signature by a key not given");
    refused(message, read(s + "a.sig"), ns, {}, "no keys");
    refused(message, read(s + "trailing.sig"), ns, keys, "a signature with a byte after it");
    refused(message, read(s + "truncated.sig"), ns, keys, "a signature a byte short");
    const std::string a = read(s + "a.sig");
    refused(message, a.substr(0, a.size() / 2), ns, keys, "half of the armor");
    std::string flipped = a;
    flipped[a.find('\n') + 100] ^= 0x01;
    refused(message, flipped, ns, keys, "a character of the base64 changed");
    try {
        parse_signing_keys("ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIJ5rCXm3CbE1DsJtsr9k3wa4DS8PHOtwfzQlHTkpZJoM other\n");
        check(false, "an Ed25519 key was taken");
    } catch (const std::runtime_error &) {
    }
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc == 5 && std::string(argv[1]) == "--verify") {
        try {
            const std::string signer = verify_signature(read(argv[3]), read(argv[4]), kReleaseNamespace, parse_signing_keys(read(argv[2])));
            std::printf("signed with the key %s\n", signer.c_str());
            return 0;
        } catch (const std::exception & e) {
            std::printf("not signed: %s\n", e.what());
            return 1;
        }
    }
    if (argc != 2) {
        std::fprintf(stderr, "usage: signature-check tests/data/signature\n");
        return 2;
    }
    const std::string dir = argv[1];
    try {
        sha512_vectors(dir + "/sha512.txt");
        p256_vectors(dir + "/wycheproof-p256.txt", "Wycheproof");
        p256_vectors(dir + "/p256-openssl.txt", "OpenSSL");
        ssh_signatures(dir);
    } catch (const std::exception & e) {
        std::printf("FAIL  %s\n", e.what());
        failed++;
    }
    std::printf(failed ? "%d checks failed\n" : "all checks passed\n", failed);
    return failed ? 1 : 0;
}
