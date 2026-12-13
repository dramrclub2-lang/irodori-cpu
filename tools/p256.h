#pragma once

#include <cstdint>

namespace irodori {

// ECDSA verification on NIST P-256 (FIPS 186-5, SEC 1 4.1.4) of a 32-byte hash, for the release signatures `update`
// checks. Every value is big-endian: the public key is X then Y, the signature r then s. It handles no secret, so it
// is not written to take the same time whatever its inputs.
bool p256_verify(const uint8_t public_key[64], const uint8_t hash[32], const uint8_t r[32], const uint8_t s[32]);

}  // namespace irodori
