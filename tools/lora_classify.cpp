// lora_classify — what the registry's classifier makes of safetensors headers,
// without a daemon, a registry or a GPU.
//
// For checking a change to the classifier against a whole library BEFORE a
// burrow runs it: the answers are compared with what the running engines
// report for the same files (`arch` in /api/v1/models). It calls the registry's
// own classify (classify_safetensors_header), so there is no second copy of
// the rules here to drift.
//
//   lora_classify <file.safetensors> [more files...]
//       reads each file's header.
//   lora_classify --headers < headers.jsonl
//       one JSON object per line: {"name": "<any label>", "header": {...}},
//       the header as it is in the file. (Tensor names and shapes are all the
//       classifier reads, so a header stripped to those gives the same answer;
//       that is how a library on another host is checked without copying it.)
//
// Output, one line per input, tab-separated:
//   name  kind  arch  reason  structure_error
// kind is what a burrow says of the file (model_kind_word): "lora", a family's
// word (its checkpoint or DiT) or "unknown"; arch is "-" when no test knows
// the file; structure_error, for a LoRA only, is why its modules do not fit
// together (adapter_structure_error, the burrow's classify answer), else "-".
//
// HOST-ONLY.

#include "foxburrow/lora_structure.hpp"
#include "foxburrow/model_registry.hpp"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// (a field with no tab or line break in it, so the row stays one row)
std::string field(std::string text) {
    for (char& ch : text) if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
    return text;
}

void print_row(const std::string& name, const foxburrow::Classification& c, const std::string& reason,
               const nlohmann::json& header) {
    const std::string arch = c.lora_arch ? std::string(foxburrow::family_to_string(*c.lora_arch)) : "-";
    std::string structure = "-";
    if (c.kind == foxburrow::ModelKind::LoRA)
        if (auto error = foxburrow::adapter_structure_error(header)) structure = *error;
    std::printf("%s\t%s\t%s\t%s\t%s\n", field(name).c_str(), foxburrow::model_kind_word(c.kind).c_str(),
                arch.c_str(), field(reason).c_str(), field(structure).c_str());
}

void print_failure(const std::string& name, const std::string& why) {
    std::printf("%s\terror\t-\t%s\n", name.c_str(), why.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: lora_classify <file.safetensors>...\n"
                             "       lora_classify --headers < headers.jsonl\n");
        return 2;
    }
    int failures = 0;
    if (std::string(argv[1]) == "--headers") {
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::string name = "?";
            try {
                const auto record = nlohmann::json::parse(line);
                name = record.at("name").get<std::string>();
                // (through the checked parse a burrow's classify call uses, so
                // the answer is a burrow's answer)
                std::string reason;
                const auto header = foxburrow::parse_safetensors_header_text(record.at("header").dump());
                const auto result = foxburrow::classify_safetensors_header(header, reason);
                print_row(name, result, reason, header);
            } catch (const std::exception& error) {
                print_failure(name, error.what());
                ++failures;
            }
        }
        return failures ? 1 : 0;
    }
    for (int i = 1; i < argc; ++i) {
        const std::string path = argv[i];
        try {
            std::string reason;
            const auto header = foxburrow::safetensors_file_header(path);
            print_row(path, foxburrow::classify_safetensors_header(header, reason), reason, header);
        } catch (const std::exception& error) {
            print_failure(path, error.what());
            ++failures;
        }
    }
    return failures ? 1 : 0;
}
