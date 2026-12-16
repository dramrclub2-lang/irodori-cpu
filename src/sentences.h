#pragma once

#include <string>
#include <vector>

namespace irodori {

/** Split at speech.cpp's sentence boundaries outside annotations. Leave a single request unchanged. */
std::vector<std::string> split_sentences(const std::string & text);

}  // namespace irodori
