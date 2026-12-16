#pragma once

#include <string>

#include "gguf.h"
#include "options.h"
#include "server.h"
#include "synthesizer.h"

namespace irodori {

/** The worker command: requests as JSON Lines on stdin, answered on stdout as speech.cpp's `speech worker` answers. */
int worker(const CommandLine & o, Synthesizer & synth, const Options & options, const Gguf & model);

/** A line on stdout at once, whole among the lines of other threads, as the worker answers. */
void write_line(const std::string & line);

}  // namespace irodori
