#include "foxburrow/config.hpp"
#include "foxburrow/file_publish.hpp"

#include <spdlog/sinks/ringbuffer_sink.h>
#include <spdlog/spdlog.h>

#include <sys/file.h>

#include <cerrno>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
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
    std::filesystem::path file(const std::string& name) const { return dir_ / name; }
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
        // max_parallel's words are parsed once (plan DESIGN 9.2 §3): a word naming nothing is refused, "tags" is
        // the tag key, a family and a group are their keys.
        fixture.rejects("[defaults]\nmax_parallel=sdxll:1", "[defaults] max_parallel 'sdxll'");
        {
            const auto limits = fixture.parse("[defaults]\nmax_parallel=tags:0, sdxl:3, video:1, image_families:1")
                                    .defaults.max_parallel;
            using foxburrow::ParallelGroup;
            using foxburrow::ParallelKey;
            require(limits.size() == 4 && limits.at(ParallelKey::group_of(ParallelGroup::Tag)) == 0
                        && limits.at(ParallelKey::of(foxburrow::ModelFamily::SDXL)) == 3
                        && limits.at(ParallelKey::group_of(ParallelGroup::Video)) == 1
                        && limits.at(ParallelKey::group_of(ParallelGroup::ImageFamilies)) == 1,
                    "max_parallel keys not parsed to their ParallelKeys");
        }
        require(fixture.parse("[caches]\nfp8_disk_cache_gib=-1").caches.fp8_disk_cache_gib == -1,
                "documented negative sentinel rejected");
        require(fixture.parse("[server]\napi_token=\"#opaque; secret\"").server.api_token == "#opaque; secret",
                "opaque string semantics changed");
        const std::vector<std::pair<std::string, std::string>> doubles = {
            {"ltx", "sched_base_shift"}, {"ltx", "sched_max_shift"}, {"ltx", "sched_terminal"}, {"ltx", "eta"},
            {"ltx", "fbcache_threshold"}, {"anima", "fp8_act_headroom"}, {"sdxl", "fp8_act_headroom"},
            {"minimax_h3", "fbcache_threshold"}, {"anima", "fbcache_threshold"},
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
        // (a retired no-effect knob is warned by name and ignored, never a parse failure, whatever its value)
        (void)fixture.parse("[defaults]\ndefrag_fragmentation_threshold=0");
        (void)fixture.parse("[defaults]\ndefrag_fragmentation_threshold=nan");
        // Unread keys are said by file and line, and only they: a misspelt key, one in the wrong section, one before
        // any section; a key the loader reads, a retired knob (said by name already) and a retired section are not.
        {
            const auto said = std::make_shared<spdlog::sinks::ringbuffer_sink_mt>(64);
            const auto before = spdlog::default_logger();
            spdlog::set_default_logger(std::make_shared<spdlog::logger>("config-check", said));
            (void)fixture.parse("[server]\nport=15888\nlog_keep_gb=4\n[defaults]\nlog_level=info\n"
                                "defrag_fragmentation_threshold=0\n[type-vlm]\nevict_priority=1\n");
            spdlog::set_default_logger(before);
            std::string unread;
            for (const auto& line : said->last_formatted())
                if (line.find("is never read") != std::string::npos) unread += line;
            require(unread.find("settings.ini:6: [server] log_keep_gb") != std::string::npos, "misspelt key not said");
            require(unread.find("settings.ini:8: [defaults] log_level") != std::string::npos, "misplaced key not said");
            require(unread.find("[server] port is never read") == std::string::npos &&
                        unread.find("[defaults] defrag_fragmentation_threshold is never read") == std::string::npos &&
                        unread.find("[type-vlm] evict_priority is never read") == std::string::npos,
                    "a key that is read, retired or in a retired section was said as unread: " + unread);
            const auto path = fixture.file("preamble.ini");
            { std::ofstream out(path); out << "stray=1\n[cache-1]\nsize_gib=32\ndefault=true\n"; }
            spdlog::set_default_logger(std::make_shared<spdlog::logger>("config-check", said));
            (void)foxburrow::load_config_from_ini(path);
            spdlog::set_default_logger(before);
            bool preamble = false;
            for (const auto& line : said->last_formatted())
                preamble |= line.find("preamble.ini:1: (before any [section]) stray is never read") != std::string::npos;
            require(preamble, "a key before any section not said");
        }
        // FileLock: exclusive excludes a second taker (EWOULDBLOCK) until released; shared takers coexist;
        // current() turns false once the file is removed under the holder.
        {
            const auto path = fixture.file("check.lock");
            {
                foxburrow::FileLock first(path, LOCK_EX | LOCK_NB);
                require(first.held() && first.current(), "exclusive lock not taken");
                const foxburrow::FileLock second(path, LOCK_EX | LOCK_NB);
                require(!second.held() && second.error() == EWOULDBLOCK, "a second exclusive lock was not refused");
                const foxburrow::FileLock shared(path, LOCK_SH | LOCK_NB);
                require(!shared.held(), "a shared lock was taken under an exclusive one");
                require((std::filesystem::status(path).permissions() & std::filesystem::perms::others_read) !=
                            std::filesystem::perms::none,
                        "a lock file is not readable by every user");
                const foxburrow::FileLock moved(std::move(first));
                require(!first.held() && moved.held(), "a moved lock did not move");
                std::filesystem::remove(path);
                require(!moved.current(), "a removed lock file still reads as current");
            }
            const foxburrow::FileLock a(path, LOCK_SH | LOCK_NB), b(path, LOCK_SH | LOCK_NB);
            require(a.held() && b.held(), "shared locks do not coexist");
            const foxburrow::FileLock after(path, LOCK_EX | LOCK_NB);
            require(!after.held(), "an exclusive lock was taken under shared ones");
        }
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
