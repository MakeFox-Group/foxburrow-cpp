#include "foxburrow/config.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
class ConfigFixture {
public:
    ConfigFixture() {
        auto serial = std::chrono::steady_clock::now().time_since_epoch().count();
        do {
            dir_ = std::filesystem::temp_directory_path() / ("foxburrow-config-" + std::to_string(serial++));
        } while (!std::filesystem::create_directory(dir_));
    }
    ~ConfigFixture() { std::error_code ec; std::filesystem::remove_all(dir_, ec); }
    foxburrow::Config parse(const std::string& text) const {
        const auto path = dir_ / "settings.ini";
        { std::ofstream out(path); out << "[cache-1]\nsize_gib=32\ndefault=true\n" << text; }
        return foxburrow::load_config_from_ini(path);
    }
    void rejects(const std::string& text, const std::string& key, const std::string& value = "") const {
        try {
            static_cast<void>(parse(text));
        } catch (const std::runtime_error& error) {
            const std::string message = error.what();
            if (message.find(key) == std::string::npos || message.find(value) == std::string::npos)
                throw std::runtime_error("unhelpful configuration error: " + message);
            return;
        }
        throw std::runtime_error("accepted invalid configuration: " + text);
    }
private:
    std::filesystem::path dir_;
};
void require(bool condition, const std::string& reason) {
    if (!condition) throw std::runtime_error(reason);
}
}  // namespace

// `--capabilities <ini>...`: what this build derives from each configuration, per card (the section's uuid
// and label, then its capabilities as the wire spells them), the known capabilities, and the error a bad
// capability word gets: the side of a comparison with what a burrow running an older build advertises.
int print_capabilities(int argc, char** argv) {
    std::cout << "known: " << foxburrow::to_wire_list(foxburrow::known_capabilities(), " ") << '\n';
    try {
        ConfigFixture fixture;
        static_cast<void>(fixture.parse("[GPU-fixture]\nallow_capabilities=no_such_capability"));
        std::cout << "bad word: accepted\n";
    } catch (const std::exception& error) {
        std::cout << "bad word: " << error.what() << '\n';
    }
    for (int i = 2; i < argc; ++i) {
        const auto config = foxburrow::load_config_from_ini(argv[i]);
        for (const auto& gpu : config.gpus)
            std::cout << argv[i] << " " << gpu.uuid << " (" << gpu.name << ")" << (gpu.enabled ? "" : " disabled")
                      << ": " << foxburrow::to_wire_list(gpu.capabilities_derived, " ") << '\n';
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--capabilities") {
        try {
            return print_capabilities(argc, argv);
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    try {
        ConfigFixture fixture;
        for (const std::string value : {"true", "yes", "1", "on", "TRUE", "YeS", " On "}) {
            require(fixture.parse("[sdxl]\nfp8=" + value).sdxl.fp8, "true alias rejected");
            require(fixture.parse("[scheduler]\ncold_claim_refuse=" + value).scheduler.cold_claim_refuse,
                    "scheduler boolean bypassed aliases");
        }
        for (const std::string value : {"false", "no", "0", "off", "FALSE", "OfF"})
            require(!fixture.parse("[anima]\nfp8=" + value).anima.fp8, "false alias rejected");
        for (const std::string value : {"tru", "2", "falsey", "", "yes no"}) {
            fixture.rejects("[sdxl]\nfp8=" + value, "[sdxl] fp8", value);
            fixture.rejects("[scheduler]\nuse_predicted_free_ms=" + value, "[scheduler] use_predicted_free_ms", value);
        }
        for (const std::string value : {"32garbage", "32.5", "0x10", "", "2147483648", "-2147483649"}) {
            fixture.rejects("[server]\nport=" + value, "[server] port", value);
            fixture.rejects("[GPU-fixture]\nbatch_max=" + value, "[GPU-fixture] batch_max", value);
            fixture.rejects("[defaults]\nmax_parallel=ltx:" + value, "[defaults] max_parallel ltx", value);
        }
        require(fixture.parse("[server]\nport=+15888 # comment").server.port == 15888, "valid integer failed");
        require(fixture.parse("[caches]\nfp8_disk_cache_gib=-1").caches.fp8_disk_cache_gib == -1,
                "documented negative sentinel rejected");
        require(fixture.parse("[server]\napi_token=\"#opaque; secret\"").server.api_token == "#opaque; secret",
                "opaque string semantics changed");
        const std::vector<std::pair<std::string, std::string>> doubles = {
            {"ltx", "sched_base_shift"}, {"ltx", "sched_max_shift"}, {"ltx", "sched_terminal"}, {"ltx", "eta"},
            {"ltx", "fbcache_threshold"}, {"anima", "fp8_act_headroom"}, {"sdxl", "fp8_act_headroom"},
            {"minimax_h3", "fbcache_threshold"}, {"anima", "fbcache_threshold"},
            {"defaults", "defrag_fragmentation_threshold"}, {"defaults", "frag_min_teardown_interval_s"},
            {"caches", "sdxl_baked_evict_priority"}, {"type-sdxl", "evict_priority"},
            {"scheduler", "urgency_premium_budget_ms"}, {"scheduler", "urgency_free_budget_ms"},
        };
        for (const auto& [section, key] : doubles) {
            for (const std::string value : {"nan", "-nan", "inf", "-infinity", "1e9999", "1.0junk", ""})
                fixture.rejects("[" + section + "]\n" + key + "=" + value, "[" + section + "] " + key, value);
        }
        for (const std::string value : {"-0.1", "1", "1.1"})
            fixture.rejects("[ltx]\nsched_terminal=" + value, "[ltx] sched_terminal");
        fixture.rejects("[ltx]\nsched_base_shift=3\nsched_max_shift=2", "[ltx] sched_max_shift");
        fixture.rejects("[ltx]\neta=-0.1", "[ltx] eta");
        fixture.rejects("[ltx]\nfbcache_taylor_order=3", "[ltx] fbcache_taylor_order");
        fixture.rejects("[ltx]\nfbcache_warmup=-1", "[ltx] fbcache_warmup");
        fixture.rejects("[anima]\nfbcache_max_consec_skips=-1", "[anima] fbcache_max_consec_skips");
        fixture.rejects("[scheduler]\nurgency_premium_budget_ms=-1", "[scheduler] urgency_premium_budget_ms");
        for (const std::string value : {"0", "-1", "1e100", "1e-100"})
            fixture.rejects("[sdxl]\nfp8_act_headroom=" + value, "[sdxl] fp8_act_headroom");
        require(fixture.parse("[ltx]\nsched_terminal=0\neta=1").ltx.eta == 1, "valid LTX boundary failed");
        require(fixture.parse("[ltx]\nsched_terminal=0.999999").ltx.sched_terminal < 1, "valid terminal rejected");
        // (a retired no-effect knob is warned by name and ignored, never a parse failure)
        (void)fixture.parse("[defaults]\ndefrag_fragmentation_threshold=0");
        if (argc > 1) {
            const auto example = foxburrow::load_config_from_ini(argv[1]);
            require(!example.caches.pools.empty(), "example has no active pools");
            std::set<std::string> types;
            for (const auto& pool : example.caches.pools)
                for (const auto& type : pool.types)
                    require(types.insert(type.name()).second, "example maps a type twice");
            require(types.size() == foxburrow::ModelType::all().size(), "example omits a type");
        }
        std::cout << "configuration regression checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
