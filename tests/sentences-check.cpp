#include <cstdio>

#include "sentences.h"

int main() {
    int errors = 0;
    auto check = [&](const std::string & input, const std::vector<std::string> & want) {
        const auto got = irodori::split_sentences(input);
        if (got == want) return;
        errors++;
        std::fprintf(stderr, "wrong split of %s\n", input.c_str());
        for (const auto & s : got) std::fprintf(stderr, "  %s\n", s.c_str());
    };
    check("　「本当！？」はい｡\r\n\n いいえ．続き。", {"「本当！？」", "はい｡", "いいえ．", "続き。"});
    check("3.14?Yes. \"Ok?!\"　Next", {"3.14?Yes.", "\"Ok?!\"", "Next"});
    check("はい。 [笑い]そう？\n[静か。\nゆっくり]次。", {"はい。", "[笑い]そう？", "[静か。\nゆっくり]次。"});
    check("<soft>一。<fast>二！</fast>三。</soft>次。", {"<soft>一。<fast>二！</fast>三。</soft>", "次。"});
    check("「<whisper>一。二。</whisper>」 次。", {"「<whisper>一。二。</whisper>」", "次。"});
    check("  <slow>一。二</slow>です。  ", {"  <slow>一。二</slow>です。  "});
    check("　\n", {"　\n"});
    return errors ? 1 : 0;
}
