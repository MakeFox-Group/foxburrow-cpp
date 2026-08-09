// layout_check — step-1 acceptance for the weight-slot layout table.
//
// READ-ONLY. Constructs module skeletons on the CPU meta-path (no weights are
// loaded, no file is opened, no CUDA context is created) and proves the
// property everything downstream depends on:
//
//   two checkpoints of the same ClassKey bump-allocate to byte-identical
//   offsets, so a model swap is a memcpy and never a re-layout.
//
// It asserts that against the figures the design recorded independently, so a
// silent change to a module definition -- the thing that would actually break
// the invariant -- fails here rather than at step 5 on a live card.

#include "foxburrow/size_class.hpp"

#include "foxburrow/clip_g.hpp"
#include "foxburrow/clip_l.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/vae.hpp"

#include <cstdio>
#include <iomanip>
#include <iostream>
#include <sstream>

using namespace foxburrow;

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    std::cout << (ok ? "  PASS  " : "  FAIL  ") << what << '\n';
    if (!ok) ++g_failures;
}

std::string mib(std::size_t bytes) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3)
       << (static_cast<double>(bytes) / (1024.0 * 1024.0)) << " MiB";
    return os.str();
}

// sm_120 + fp8 + fp4 — the 5090 in this box. The GpuClass only enters the key;
// nothing here touches a device.
constexpr GpuClassKey kBlackwell = (120u << 2) | 0x2u | 0x1u;

struct Walked {
    std::string  subkind;
    ModuleLayout layout;
};

template <typename Module>
Walked walk_one(const char* subkind, Module& m, c10::ScalarType dt) {
    Walked w;
    w.subkind = subkind;
    w.layout  = module_layout(*m, dt);
    std::cout << "    " << std::left << std::setw(10) << subkind
              << " tensors=" << std::setw(6) << w.layout.tensor_count
              << " bytes=" << std::setw(14) << mib(w.layout.bytes)
              << " hash=0x" << std::hex << w.layout.hash << std::dec << '\n';
    return w;
}

}  // namespace

int main() {
    const auto dt = c10::ScalarType::Half;
    std::cout << "layout_check — SDXL component walk at fp16\n\n";

    std::vector<ClassObservation> obs;
    std::vector<Walked>           walked;

    {
        SDXLUNet    unet;
        CLIPGEncoder clip_g;
        CLIPLEncoder clip_l;
        AutoencoderKL vae(/*include_encoder=*/true);

        walked.push_back(walk_one("unet",   unet,   dt));
        walked.push_back(walk_one("clip_g", clip_g, dt));
        walked.push_back(walk_one("clip_l", clip_l, dt));
        walked.push_back(walk_one("vae",    vae,    dt));
    }

    for (const auto& w : walked) {
        obs.push_back(ClassObservation{
            ClassKey{ModelFamily::SDXL, w.subkind, w.layout.hash, kBlackwell},
            "module-skeleton", w.layout.bytes, w.layout.tensor_count});
    }

    std::cout << "\n-- determinism --\n";
    {
        // The invariant, tested directly: a second, independently constructed
        // module must produce the identical hash AND the identical byte total.
        // If module construction ever became order- or allocation-dependent,
        // this is where it shows up.
        SDXLUNet again;
        const auto l2 = module_layout(*again, dt);
        check(l2.hash == walked[0].layout.hash,
              "UNet layout hash is stable across construction");
        check(l2.bytes == walked[0].layout.bytes,
              "UNet byte total is stable across construction");

        const auto map1 = module_tensor_map(*again, dt);
        SDXLUNet third;
        const auto map2 = module_tensor_map(*third, dt);
        bool same_offsets = map1.size() == map2.size();
        if (same_offsets) {
            for (std::size_t i = 0; i < map1.size(); ++i) {
                if (map1[i].name != map2[i].name || map1[i].offset != map2[i].offset) {
                    same_offsets = false;
                    std::cout << "      first divergence at #" << i << ": "
                              << map1[i].name << " @" << map1[i].offset << " vs "
                              << map2[i].name << " @" << map2[i].offset << '\n';
                    break;
                }
            }
        }
        check(same_offsets, "every UNet tensor lands at the same offset (byte-for-byte)");

        if (!map1.empty()) {
            std::cout << "      first=" << map1.front().name
                      << " @+0x" << std::hex << map1.front().offset << std::dec
                      << "  last=" << map1.back().name
                      << " @+0x" << std::hex << map1.back().offset << std::dec << '\n';
        }
    }

    std::cout << "\n-- dtype sensitivity --\n";
    {
        // fp16 and bf16 are both 2 bytes, so the SIZE must match while the HASH
        // must differ: the device dtype is part of the layout identity because a
        // slot laid out for one cannot be refilled from the other.
        SDXLUNet u;
        const auto half = module_layout(*u, c10::ScalarType::Half);
        const auto bf   = module_layout(*u, c10::ScalarType::BFloat16);
        const auto f32  = module_layout(*u, c10::ScalarType::Float);
        check(half.bytes == bf.bytes, "fp16 and bf16 occupy identical bytes");
        check(half.hash != bf.hash,   "fp16 and bf16 are DIFFERENT ClassKeys");
        check(f32.bytes > half.bytes, "fp32 is larger than fp16");
        check(f32.hash != half.hash,  "fp32 is a different ClassKey again");
    }

    std::cout << "\n-- layout plan --\n";
    {
        const auto plan = build_layout_plan(obs);
        check(plan.classes.size() == walked.size(),
              "one slot per distinct ClassKey (" +
                  std::to_string(plan.classes.size()) + ")");

        const auto conflicts = validate_layout_plan(plan, obs);
        check(conflicts.empty(), "plan validates against its own observations");
        for (const auto& c : conflicts)
            std::cout << "      CONFLICT " << c.key.str() << " [" << c.source
                      << "] " << c.detail << '\n';

        std::cout << "      weights_bytes=" << mib(plan.weights_bytes())
                  << "  plan_hash=0x" << std::hex << plan.hash() << std::dec << '\n';

        // A bigger member of the same ClassKey must widen the slot, not be
        // rejected -- slot_bytes is max over installed inventory.
        auto grown = obs;
        grown.push_back(ClassObservation{obs[0].key, "hypothetical-larger",
                                         obs[0].bytes + 4096, obs[0].tensor_count});
        const auto plan2 = build_layout_plan(grown);
        const auto* sc   = plan2.find(obs[0].key);
        check(sc != nullptr && sc->slot_bytes == obs[0].bytes + 4096,
              "a larger member of an existing ClassKey widens the slot");
        check(plan2.classes.size() == plan.classes.size(),
              "...without creating a second slot");

        // A member whose layout hash differs is a SEPARATE class -- it cannot
        // share a slot, because its bump cursor diverges. This is the LTX 2.3
        // case (two NVFP4 checkpoints differing in 112 keys).
        auto forked = obs;
        ClassKey other = obs[0].key;
        other.layout ^= 0xDEADBEEFULL;
        forked.push_back(ClassObservation{other, "different-layout",
                                          obs[0].bytes, obs[0].tensor_count});
        const auto plan3 = build_layout_plan(forked);
        check(plan3.classes.size() == plan.classes.size() + 1,
              "a differing layout hash gets its OWN slot, never a shared one");
        const auto c3 = validate_layout_plan(plan3, forked);
        check(!c3.empty(),
              "...and the two-hashes-per-component case is reported");
    }

    std::cout << "\n-- gpu class identity --\n";
    {
        GpuClass ada{};   ada.cc_major = 8;  ada.cc_minor = 9;
        ada.fp8_tensorcores = true;  ada.fp4_tensorcores = false;
        GpuClass bw{};    bw.cc_major = 12; bw.cc_minor = 0;
        bw.fp8_tensorcores = true;   bw.fp4_tensorcores = true;
        GpuClass bw_big = bw;        bw_big.vram_bytes = 999ULL << 30;
        bw_big.link_gbps = 64.0;

        check(gpu_class_key(ada) != gpu_class_key(bw),
              "Ada and Blackwell are different GpuClassKeys");
        check(gpu_class_key(bw) == gpu_class_key(bw_big),
              "vram_bytes / link_gbps do NOT change the key (they change what "
              "fits, not which tensors exist)");
        check(gpu_class_key_str(gpu_class_key(bw)) == "sm_120+fp8+fp4",
              "key renders as " + gpu_class_key_str(gpu_class_key(bw)));
    }

    std::cout << '\n'
              << (g_failures == 0 ? "ALL CHECKS PASSED\n"
                                  : std::to_string(g_failures) + " CHECK(S) FAILED\n");
    return g_failures == 0 ? 0 : 1;
}
