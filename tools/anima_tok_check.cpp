// anima_tok_check — print the Qwen3 and T5 token streams Anima conditioning is
// built from, for comparison against a reference tokenizer.
//
//   anima_tok_check <qwen3 tokenizer.json> <t5 tokenizer.json> <prompt>...
//
// Runs the production prepare_anima_text on each prompt (as the positive
// prompt, with an empty negative) and prints, per prompt, the Qwen3 ids and the
// T5 (id, weight) pairs, followed by the same for the empty negative.

#include "foxburrow/anima_text.hpp"
#include "foxburrow/pipeline.hpp"
#include "foxburrow/qwen3_tokenizer.hpp"
#include "foxburrow/t5_tokenizer.hpp"

#include <cstdio>
#include <string>

namespace {
void print(const foxburrow::PreparedAnimaPrompt& p) {
    std::printf("   qwen:");
    for (const auto id : p.qwen_ids) std::printf(" %lld", static_cast<long long>(id));
    std::printf("\n   t5:  ");
    for (std::size_t i = 0; i < p.t5_ids.size(); ++i)
        std::printf(" (%lld,%g)", static_cast<long long>(p.t5_ids[i]), p.t5_weights[i]);
    std::printf("\n");
}
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <qwen3 tokenizer.json> <t5 tokenizer.json> <prompt>...\n", argv[0]);
        return 2;
    }
    const auto qwen = foxburrow::Qwen3Tokenizer::load(argv[1]);
    const auto t5 = foxburrow::T5Tokenizer::load(argv[2]);
    for (int i = 3; i < argc; ++i) {
        foxburrow::GenerateParams req;
        req.positive_prompt = argv[i];
        req.negative_prompt = "";
        req.steps = 20;
        const auto text = foxburrow::prepare_anima_text(req, qwen, t5);
        std::printf("'%s'\n", argv[i]);
        print(text->prompts[text->positive]);
        std::printf("  (empty negative)\n");
        print(text->prompts[text->negative]);
    }
    return 0;
}
