#pragma once

namespace irodori {

// `irodori-cpu update [--check]`: the latest release, signed by a key this binary was built with, installed where
// install.sh put this binary.
int update(int argc, char ** argv);

}  // namespace irodori
