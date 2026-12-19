// gemma4_vision_check — the vision tower against transformers' own
// (tools/llm/gemma4_vision_reference.py), image by image:
//   - preprocessing from PIL's decoded pixels (the resize and patching alone)
//     and from our own decode (the whole path), against the processor's
//     pixel values;
//   - layers 0, 13 and 26 and the final encodings, each as the relative error
//     against the fp32 reference beside the reference's own bf16 error.
//
//   gemma4_vision_check <model dir> <cuda index> <reference dir>
//
// Ours is right when its error matches the bf16 reference's: both are the
// rounding of the same bf16 computation.

#include "foxburrow/card_lock.hpp"
#include "foxburrow/gemma4_vision.hpp"
#include "foxburrow/image_io.hpp"

#include <c10/cuda/CUDAGuard.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

using namespace foxburrow::gemma4;

namespace {

torch::Tensor read_f32(const std::filesystem::path& path, std::vector<std::int64_t> shape) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::int64_t n = 1;
    for (const auto s : shape) n *= s;
    auto t = torch::empty(shape, torch::kFloat32);
    in.read(reinterpret_cast<char*>(t.data_ptr<float>()), static_cast<std::streamsize>(n * 4));
    if (in.gcount() != n * 4) throw std::runtime_error("short read of " + path.string());
    return t;
}

// ||a - ref|| / ||ref||, and the lowest per-row cosine similarity.
std::pair<double, double> error(const torch::Tensor& a, const torch::Tensor& ref) {
    const auto af = a.to(torch::kCPU, torch::kFloat32), rf = ref.to(torch::kCPU, torch::kFloat32);
    const double rel = at::linalg_vector_norm(af - rf).item<double>() / at::linalg_vector_norm(rf).item<double>();
    const double cos = torch::cosine_similarity(af, rf, 1).min().item<double>();
    return {rel, cos};
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: gemma4_vision_check <model dir> <cuda index> <reference dir>\n";
        return 2;
    }
    const std::filesystem::path dir = argv[1], refs = argv[3];
    const torch::Device device(torch::kCUDA, static_cast<c10::DeviceIndex>(std::stoi(argv[2])));
    foxburrow::hold_card_for_tool(device.index());   // (one process per card, before its first context)
    c10::cuda::CUDAGuard guard(device);

    std::vector<std::filesystem::path> shards;
    {
        std::ifstream index(dir / "model.safetensors.index.json");
        const auto map = nlohmann::json::parse(index).at("weight_map");
        std::set<std::string> names;
        for (const auto& [k, v] : map.items()) names.insert(v.get<std::string>());
        for (const auto& n : names) shards.push_back(dir / n);
    }
    const auto w = load_gemma4_vision(shards, device);
    std::cout << "tower: " << w.layers.size() << " layers, " << static_cast<double>(w.device_bytes()) / (1u << 20) << " MiB\n";

    bool ok = true;
    int images = 0;
    for (int n = 0;; ++n, ++images) {
        const auto meta_path = refs / (std::to_string(n) + ".json");
        if (!std::filesystem::exists(meta_path)) break;
        const auto meta = nlohmann::json::parse(std::ifstream(meta_path));
        const std::int64_t H = meta["height"], W = meta["width"], P = meta["patches"], T = meta["tokens"];
        const auto prefix = refs / std::to_string(n);
        std::cout << "image " << n << ": " << meta["image"].get<std::string>() << " " << W << "x" << H << ", " << P
                  << " patches, " << T << " tokens\n";

        // Preprocessing: from PIL's pixels, then from our decode.
        std::ifstream rgb_in(prefix.string() + ".rgb.u8", std::ios::binary);
        std::vector<char> rgb_bytes((std::istreambuf_iterator<char>(rgb_in)), std::istreambuf_iterator<char>());
        const auto pil_rgb = torch::from_blob(rgb_bytes.data(), {H, W, 3}, torch::kByte).clone();
        const auto ref_pixels = read_f32(prefix.string() + ".pixels.f32", {P, 768});
        const auto from_pil = preprocess_image(pil_rgb);
        std::ifstream file_in(meta["image"].get<std::string>(), std::ios::binary);
        std::vector<std::uint8_t> file((std::istreambuf_iterator<char>(file_in)), std::istreambuf_iterator<char>());
        const auto ours_rgb = decode_image_for_vision(file.data(), file.size());
        const auto from_ours = preprocess_image(ours_rgb);
        const bool shape_ok = from_pil.patches.size(0) == P && from_pil.tokens() == T;
        const auto pil_diff = shape_ok ? (from_pil.patches - ref_pixels).abs().max().item<double>() : -1;
        const auto own_diff = shape_ok ? (from_ours.patches - ref_pixels).abs().max().item<double>() * 255 : -1;
        const auto decode_diff = (ours_rgb.to(torch::kInt16) - pil_rgb.to(torch::kInt16)).abs();
        std::cout << "  pixels from PIL's decode: max |diff| " << pil_diff << (pil_diff == 0 ? " (identical)" : "")
                  << "\n  our decode vs PIL: max " << decode_diff.max().item<int>() << " levels, mean "
                  << decode_diff.to(torch::kFloat32).mean().item<double>() << "; after resize max " << own_diff << " levels\n";
        // Our decode must give PIL's pixels exactly, and so the same patches.
        ok = ok && shape_ok && pil_diff == 0 && decode_diff.max().item<int>() == 0 && own_diff == 0;

        // Unplanned attention: a tool has no burrow arena to plan against. The
        // planned path (the burrow's embed job) is checked through the burrow.
        std::vector<torch::Tensor> trace;
        const auto t0 = std::chrono::steady_clock::now();
        const auto ours = encode_image(w, from_pil, &trace, false);
        torch::cuda::synchronize(device.index());
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        for (const int L : {0, 13, 26}) {
            const auto r32 = read_f32(prefix.string() + ".layer" + std::to_string(L) + ".ref32.f32", {P, 1152});
            const auto r16 = read_f32(prefix.string() + ".layer" + std::to_string(L) + ".ref16.f32", {P, 1152});
            const auto [ours_rel, ours_cos] = error(trace[static_cast<std::size_t>(L)], r32);
            const auto [ref_rel, ref_cos] = error(r16, r32);
            std::cout << "  layer " << L << ": ours " << ours_rel << " (min cos " << ours_cos << "), HF bf16 " << ref_rel
                      << " (min cos " << ref_cos << ")\n";
        }
        const auto r32 = read_f32(prefix.string() + ".ref32.f32", {T, 1152});
        const auto r16 = read_f32(prefix.string() + ".ref16.f32", {T, 1152});
        const auto [ours_rel, ours_cos] = error(ours, r32);
        const auto [ref_rel, ref_cos] = error(r16, r32);
        const auto [own_rel, own_cos] = error(encode_image(w, from_ours, nullptr, false), r32);
        std::cout << "  encodings: ours " << ours_rel << " (min cos " << ours_cos << "), HF bf16 " << ref_rel << " (min cos "
                  << ref_cos << "); from our own decode " << own_rel << " (min cos " << own_cos << "); " << ms << " ms\n";
        // Within twice HF's own bf16 error of the fp32 result.
        ok = ok && ours_rel <= 2 * ref_rel + 1e-3;
    }
    if (images == 0) {
        std::cout << "no reference images in " << refs << "\n";
        return 1;
    }
    std::cout << images << " images: " << (ok ? "vision tower matches the reference\n" : "VISION TOWER DIFFERS\n");
    return ok ? 0 : 1;
}
