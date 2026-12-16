#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "gguf.h"
#include "duration.h"
#include "json.h"
#include "synthesizer.h"

namespace irodori {

using Values = std::map<std::string, JsonScalar>;

/**
 * The options of speech.cpp's vocabulary that an Irodori-TTS v5 model takes, as `speech worker` takes them: every model
 * takes the length, the voice and the tail; v5-Small alone the guidance; v5-Small and PDD the voice caption; a file with
 * distilled decoders of the codec the choice of one; with their types and ranges.
 */
class Options {
public:
    Options(const Gguf & model, const Synthesizer & synth);

    /**
     * Throws RequestError unless `name` is an option this model takes and `value` is of its type and in its range:
     * unsupported for an option the model does not take, invalid_argument for a value of another type or choice,
     * out_of_range for a number outside its range or a codec_decoder the file does not hold.
     */
    void check(const std::string & name, const JsonScalar & value) const;

    /**
     * The request of `text` with the options `values` (each checked), the model's defaults for the others, and `seed`
     * where none is given.
     */
    Request request(const std::string & text, const Values & values, uint64_t seed) const;

    /** Whether `name` is an option of speech.cpp's vocabulary that this runtime knows, which the model may still not take. */
    bool known(const std::string & name) const;

    /** Whether the option `name` is a boolean, which a command-line flag alone sets. */
    bool boolean(const std::string & name) const;

    /** A command-line flag's text as the value of the option `name`, by its type; a number is read whole. */
    JsonScalar parse(const std::string & name, const std::string & text) const;

    /** An option the model takes; a field it lacks is empty. The default and the bounds are JSON values. */
    struct Listed {
        std::string name, type, default_value, minimum, maximum;
        bool exclusive_minimum = false;
        std::vector<std::string> choices;
    };

    /** The options this model takes, in speech.cpp's order, with the model's defaults and its ranges. */
    std::vector<Listed> list() const;

    /**
     * list() as speech.cpp's model information gives it (src/api/info.cpp): a JSON array of each option's name, type
     * (string, int, float or bool), default, minimum or exclusive_minimum, maximum and choices.
     */
    std::string json() const;

private:
    enum class Type { String, Int, Float, Bool };
    struct Spec {
        Type type;
        double minimum, maximum;
        bool exclusive_minimum;
        std::vector<std::string> choices;
        bool taken = true;
    };

    const Synthesizer & synth_;
    std::map<std::string, Spec> specs_;
    std::vector<std::string> order_;
    Values defaults_;
    LengthLimits limits_;
};

/** `defaults` with the guidance's options among `values` set, unchecked. */
Guidance guidance_of(Guidance defaults, const Values & values);

std::string values_json(const Values & values);

}  // namespace irodori
