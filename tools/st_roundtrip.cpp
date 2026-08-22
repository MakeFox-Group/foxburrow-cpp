// st_roundtrip — acceptance for the safetensors WRITER.
//
// The writer exists so promoted fp8 weights can be cached in the SAME container
// the loaders already read. That claim is only worth anything if the tree's own
// reader accepts what the writer emits, so this writes a file and reads it back
// through SafetensorsFile — not through a second copy of the parsing logic,
// which would only prove the writer agrees with itself.
//
// HOST-ONLY: no CUDA context, no checkpoint, no network. Built as part of the
// default target so it cannot rot silently.

#include "foxburrow/safetensors.hpp"
#include "foxburrow/safetensors_writer.hpp"

#include <torch/types.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>

namespace {

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("%-58s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

}  // namespace

// argv[1] = --keep: leave the written file in place and print its path, so an
// INDEPENDENT parser can check it against the published spec. A reader and a
// writer that were written together will agree with each other about a format
// they both get wrong; only an outside parse rules that out.
int main(int argc, char** argv) {
    const bool keep = argc > 1 && std::string(argv[1]) == "--keep";
    const auto dir = std::filesystem::temp_directory_path() / "fb_st_roundtrip";
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const auto path = dir / "rt.safetensors";

    // One tensor of every dtype the fp8 cache actually stores, plus the awkward
    // shapes: a 1-element scale, a 1-D residual, a 2-D weight, and a 0-element
    // tensor (a pruned row does produce one).
    std::map<std::string, torch::Tensor> in;
    in["blk.w_fp8"]  = torch::randn({64, 32}).to(torch::kFloat8_e4m3fn);
    in["blk.w_bf16"] = torch::randn({8, 8}).to(torch::kBFloat16);
    in["blk.scale"]  = torch::full({1}, 0.0173, torch::kFloat);
    in["blk.resid"]  = torch::randn({64}).to(torch::kBFloat16);
    in["blk.empty"]  = torch::zeros({0}, torch::kFloat);
    // A name with characters that must survive JSON escaping.
    in["odd\"name\\with\ttabs"] = torch::ones({2, 3}, torch::kFloat);

    const std::map<std::string, std::string> meta = {
        {"fb_key", "sha256:deadbeef"},
        {"fb_policy", "pc=0,ffn=0"},
    };

    try {
        foxburrow::safetensors_write(path, in, meta);
    } catch (const std::exception& e) {
        std::printf("write threw: %s\n", e.what());
        return 1;
    }
    check(std::filesystem::exists(path), "file created");
    check(!std::filesystem::exists(std::filesystem::path(path.string() + ".tmp")),
          "no .tmp left behind");
    // The BLOB START must be 8-aligned (8-byte length prefix + padded header);
    // the total file size need not be, so checking that would be wrong. Read the
    // prefix back and verify the alignment that the format actually requires.
    {
        std::ifstream in(path, std::ios::binary);
        unsigned char len[8] = {};
        in.read(reinterpret_cast<char*>(len), 8);
        std::uint64_t n = 0;
        for (int i = 7; i >= 0; --i) n = (n << 8) | len[i];
        check(in.good() && (8 + n) % 8 == 0, "blob start is 8-byte aligned");
        check(8 + n <= std::filesystem::file_size(path), "header fits in the file");
    }

    auto fp = foxburrow::SafetensorsFile::open(path);
    auto& f = *fp;

    check(f.keys().size() == in.size(), "key count matches");

    for (const auto& [name, want] : in) {
        const auto e = f.get(name);
        if (!e) { check(false, "entry present: " + name); continue; }
        const bool dt = e->dtype == foxburrow::torch_dtype_to_safetensors(want.scalar_type());
        check(dt, "dtype round-trips: " + name);
        bool shape_ok = static_cast<int64_t>(e->shape.size()) == want.dim();
        for (std::size_t i = 0; shape_ok && i < e->shape.size(); ++i)
            shape_ok = e->shape[i] == want.size(static_cast<int64_t>(i));
        check(shape_ok, "shape round-trips: " + name);

        // Bytes, compared as raw storage so fp8 is compared exactly rather than
        // through a lossy widen-and-compare.
        const auto got = f.materialize(name).contiguous();
        const auto a = want.contiguous();
        bool same = got.nbytes() == a.nbytes();
        if (same && a.nbytes() > 0)
            same = std::memcmp(got.const_data_ptr(), a.const_data_ptr(), a.nbytes()) == 0;
        check(same, "bytes round-trip: " + name);
    }

    const auto md = f.metadata();
    check(md.count("fb_key") && md.at("fb_key") == "sha256:deadbeef", "metadata fb_key");
    check(md.count("fb_policy") && md.at("fb_policy") == "pc=0,ffn=0", "metadata fb_policy");

    if (keep) std::printf("\nkept: %s\n", path.string().c_str());
    else      std::filesystem::remove_all(dir, ec);
    std::printf("\n%s\n", g_fail == 0 ? "st_roundtrip: PASS" : "st_roundtrip: FAIL");
    return g_fail == 0 ? 0 : 1;
}
