#pragma once

#include <string>
#include <vector>

#include "gguf.h"
#include "kernels.h"
#include "linear.h"

namespace irodori {

/**
 * A latent encoder of v5: a pre-norm transformer over a codec latent in patches of a few frames, the last padded with
 * zeros, its output normed. The speaker encoder ("speaker") reads a reference, the prefix encoder ("prefix") the speech
 * a continuation follows.
 */
class LatentEncoder {
public:
    LatentEncoder(const Gguf & model, const Kernels & kernels, const std::string & name);

    /** The normed states [patches, dim] of latent[frames, 32]. */
    std::vector<float> states(const std::vector<float> & latent) const;

    /** The speaker condition of the speaker encoder: the mean of the patches' states first, then each patch's, [1 + patches, dim]. */
    std::vector<float> encode(const std::vector<float> & latent) const;

    int64_t dim() const { return dim_; }
    int64_t patch_size() const { return patch_; }

private:
    const Gguf & m_;
    const Kernels & k_;
    std::string name_;
    Linears linears_;
    int64_t dim_, heads_, layers_, patch_, latent_dim_;
    float eps_, theta_;
};

}  // namespace irodori
