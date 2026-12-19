// log_sink_check — the segment sink's rotation (plan 8.4 T2 and T4), on a temporary directory with no daemon.
//
// Opens the log as the daemon does (log::open on an INI with log_keep_gib = 1: 32 MiB segments), writes a
// raw stderr line, then spdlog lines until the sink has rotated twice, then raw stderr lines by fprintf,
// std::cerr and write(2), and checks:
//   T4  the raw stderr written after a rotation is in the live segment, and the one written before it is in
//       the first (fd 2 followed the rotation, as libtorch's and the driver's writes must);
//   T2  each closed segment ends "[log] segment continues in <the next one>", and each later one's header
//       names the one before it (previous=...); status says no line lost and no rotation failed.
// The results are said on the output the check started with (fds 1 and 2 belong to the log once it opens).
// HOST-ONLY: no CUDA, a few seconds, about 70 MiB in the temporary directory (removed at the end).

#include "foxburrow/log_sink.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

int out_fd = -1;
int failures = 0;

void say(const std::string& line) {
    const std::string text = line + "\n";
    (void)::write(out_fd, text.data(), text.size());
}

void expect(bool ok, const std::string& what) {
    if (!ok) ++failures;
    say(std::string(ok ? "ok   " : "FAIL ") + what);
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

int main() {
    out_fd = ::dup(STDOUT_FILENO);
    if (out_fd < 0) return 2;

    char tmpl[] = "/tmp/log_sink_check.XXXXXX";
    const char* made = ::mkdtemp(tmpl);
    if (made == nullptr) {
        say("cannot make a temporary directory");
        return 2;
    }
    const std::filesystem::path root = made;
    const auto dir = root / "logs";
    const auto ini = root / "check.ini";
    std::ofstream(ini) << "[server]\nlog_dir = " << dir.string() << "\nlog_keep_gib = 1\nlog_level = info\n";

    try {
        foxburrow::log::open(ini);
    } catch (const std::exception& e) {
        say(std::string("log::open: ") + e.what());
        std::filesystem::remove_all(root);
        return 2;
    }

    std::fprintf(stderr, "T4-before-rotation\n");
    std::fflush(stderr);

    // Until the second rotation: 32 MiB segments, so a little over 64 MiB of lines.
    const std::string payload(4000, 'x');
    for (int i = 0; foxburrow::log::status_json().value("segments", 0) < 3 && i < 40000; ++i)
        spdlog::info("[check] line {} {}", i, payload);

    std::fprintf(stderr, "T4-after-fprintf\n");
    std::fflush(stderr);
    std::cerr << "T4-after-cerr" << std::endl;
    const std::string raw = "T4-after-write\n";
    (void)::write(STDERR_FILENO, raw.data(), raw.size());
    const auto status = foxburrow::log::status_json();
    spdlog::default_logger()->flush();

    std::vector<std::filesystem::path> segments;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const auto name = entry.path().filename().string();
        if (name.starts_with("foxburrowd-") && name.ends_with(".log") && !entry.is_symlink()) segments.push_back(entry.path());
    }
    std::sort(segments.begin(), segments.end());
    expect(segments.size() >= 3, "at least three segments (" + std::to_string(segments.size()) + ")");
    if (segments.size() >= 3) {
        const auto live = std::filesystem::canonical(dir / "foxburrowd.log");
        expect(live == std::filesystem::canonical(segments.back()), "the symlink names the last segment");
        const auto first = read_file(segments.front());
        const auto last = read_file(segments.back());
        // T4
        expect(first.find("T4-before-rotation") != std::string::npos, "T4: stderr before the rotation is in the first segment");
        for (const char* marker : {"T4-after-fprintf", "T4-after-cerr", "T4-after-write"}) {
            expect(last.find(marker) != std::string::npos, std::string("T4: ") + marker + " is in the live segment");
            for (std::size_t i = 0; i + 1 < segments.size(); ++i)
                expect(read_file(segments[i]).find(marker) == std::string::npos,
                       std::string("T4: ") + marker + " is not in " + segments[i].filename().string());
        }
        // T2
        for (std::size_t i = 0; i + 1 < segments.size(); ++i) {
            const auto text = read_file(segments[i]);
            const auto tail = text.substr(text.size() > 4096 ? text.size() - 4096 : 0);
            const auto footer = "[log] segment continues in " + segments[i + 1].filename().string();
            expect(tail.find(footer) != std::string::npos, "T2: " + segments[i].filename().string() + " ends with its footer");
            const auto next = read_file(segments[i + 1]);
            const auto head = next.substr(0, 4096);
            expect(head.find("previous=" + segments[i].filename().string()) != std::string::npos,
                   "T2: " + segments[i + 1].filename().string() + "'s header names the one before it");
        }
    }
    expect(status.value("lost_lines", -1) == 0, "status: lost_lines 0");
    expect(status.value("rotation_failures", -1) == 0, "status: rotation_failures 0");
    expect(status.value("footer_failures", -1) == 0, "status: footer_failures 0");

    std::filesystem::remove_all(root);
    say("log_sink_check: " + std::string(failures ? "FAILED" : "passed") + " (" + std::to_string(failures) + " failed)");
    return failures ? 1 : 0;
}
