#pragma once

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>

namespace irodori {

using JsonScalar = std::variant<std::nullptr_t, bool, double, std::string>;

/** A JSON object whose members are all scalars, as the worker's requests are; anything else throws. */
std::map<std::string, JsonScalar> parse_flat_object(const std::string & line);

/** Like the worker, with {"id": "name"} also accepted for voice. A refusal names the request member. */
std::map<std::string, JsonScalar> parse_speech_object(const std::string & body);

std::string json_string(const std::string & s);

std::string base64(const uint8_t * data, size_t n);

/** The bytes of standard base64 with its padding; anything else throws std::invalid_argument, saying what is wrong. */
std::string base64_decode(const std::string & text);

}  // namespace irodori
