// Smoke test for foxburrow::load_pth_state_dict.
//   ./test_pth <path/to/file.pth>
// Prints number of keys, dtype/shape of a few well-known RealESRGAN tensors,
// and the absolute mean of conv_first.weight as a sanity hash.

#include "foxburrow/pth_loader.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: test_pth <file.pth>\n";
        return 2;
    }
    auto sd = foxburrow::load_pth_state_dict(argv[1]);
    std::cout << "loaded " << sd.size() << " tensors\n";

    for (const char* k : {"conv_first.weight",
                          "conv_last.weight",
                          "body.0.rdb1.conv1.weight",
                          "body.22.rdb3.conv5.weight"}) {
        auto it = sd.find(k);
        if (it == sd.end()) {
            std::cout << "  " << k << ": MISSING\n";
            continue;
        }
        const auto& t = it->second;
        std::string shape = "[";
        for (auto i = 0; i < t.dim(); ++i) {
            if (i) shape += ",";
            shape += std::to_string(t.size(i));
        }
        shape += "]";
        std::cout << "  " << k << ": dtype=" << t.scalar_type()
                  << " shape=" << shape;
        if (std::string(k) == "conv_first.weight") {
            std::cout << " |w|.mean=" << t.abs().mean().item<double>();
        }
        std::cout << "\n";
    }
    return 0;
}
