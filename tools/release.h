#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "signature.h"

namespace irodori {

// The namespace release signatures are made in: ssh-keygen -Y sign -n irodori-cpu-release.
constexpr const char * kReleaseNamespace = "irodori-cpu-release";

// Where releases are fetched from: <base>/v<version>/<file>, through curl allowed only `protocols` (its --proto).
struct ReleaseSource {
    std::string base;
    std::string protocols;
    std::vector<SigningKey> keys;
};

// Whether `s` is a release's version, digits in three dotted parts.
bool is_version(const std::string & s);

// Installs release `version` from `source` into root/<version> and links bin/irodori-cpu to its binary, then removes
// root's other versions. SHA256SUMS must be signed by one of the source's keys and list the archive with its SHA-256,
// and the unpacked binary must report the version. Any check that fails throws std::runtime_error before root's
// versions and the link change. Returns the name of the key that signed it.
std::string install_release(const ReleaseSource & source, const std::string & version, const std::filesystem::path & root,
                            const std::filesystem::path & bin);

}  // namespace irodori
