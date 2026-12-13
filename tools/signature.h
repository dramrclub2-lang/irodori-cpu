#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace irodori {

// An ECDSA P-256 key a release may be signed with.
struct SigningKey {
    std::string name;  // the comment of its line
    std::string blob;  // its SSH public key blob, which a signature names its key by
    uint8_t point[64];  // X then Y
};

// Lines of OpenSSH's public key format, "ecdsa-sha2-nistp256 <base64> <name>"; empty lines and lines starting with #
// are skipped. Any other key type is refused.
std::vector<SigningKey> parse_signing_keys(const std::string & text);

// Checks an SSH signature in the armor of `ssh-keygen -Y sign` (OpenSSH's PROTOCOL.sshsig) of `message` in
// `name_space`, made with SHA-512 by one of `keys`. Returns the key's name; throws std::runtime_error saying what did
// not hold.
std::string verify_signature(const std::string & message, const std::string & armored, const std::string & name_space,
                             const std::vector<SigningKey> & keys);

}  // namespace irodori
