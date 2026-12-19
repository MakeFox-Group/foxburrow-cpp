// log_sink_check — the segment sink's rotation (plan 8.4 T2 and T4), on a temporary directory with no daemon.
//
// Opens the log as the daemon does (log::open on an INI with log_keep_gib = 1: 32 MiB segments) and writes
// spdlog lines through two rotations, with raw stderr lines (fprintf, std::cerr, write(2)) before the first,
// between the two, and after the second. Checks:
//   T4  each raw line is in the segment that was live when it was written and in no other (fd 2 followed
//       EACH rotation, as libtorch's and the driver's writes must: one rotation's move cannot hide another's);
//   T2  each closed segment's last line is "[log] segment continues in <the next one>", the live one has no
//       such line, the first header says previous=none and each later one names the one before it; status
//       says no line lost, no rotation failed, no footer failed.
// The results are said on the output the check started with (fds 1 and 2 belong to the log once it opens).
// HOST-ONLY: no CUDA, a few seconds, about 70 MiB in the temporary directory: removed when every check
// passed, kept (and its path said) when one failed.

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

    // Raw stderr three ways, each line naming the segment it must land in (1-based).
    const auto raw_lines = [](int segment) {
        const auto tag = "T4-segment-" + std::to_string(segment);
        std::fprintf(stderr, "%s-fprintf\n", tag.c_str());
        std::fflush(stderr);
        std::cerr << tag << "-cerr" << std::endl;
        const std::string raw = tag + "-write\n";
        (void)::write(STDERR_FILENO, raw.data(), raw.size());
    };
    // 32 MiB segments: lines until the live segment is the `segment`th.
    const std::string payload(4000, 'x');
    int line = 0;
    const auto write_until = [&](int segment) {
        for (; foxburrow::log::status_json().value("segments", 0) < segment && line < 40000; ++line)
            spdlog::info("[check] line {} {}", line, payload);
    };
    raw_lines(1);
    write_until(2);
    raw_lines(2);
    write_until(3);
    raw_lines(3);
    const auto status = foxburrow::log::status_json();

    try {
        std::vector<std::filesystem::path> segments;
        for (const auto& entry : std::filesystem::directory_iterator(dir)) {
            const auto name = entry.path().filename().string();
            // (the symlink is foxburrowd.log: no "foxburrowd-" prefix)
            if (name.starts_with("foxburrowd-") && name.ends_with(".log")) segments.push_back(entry.path());
        }
        std::sort(segments.begin(), segments.end());
        expect(segments.size() == 3, "three segments (" + std::to_string(segments.size()) + ")");
        if (segments.size() == 3) {
            const auto live = std::filesystem::canonical(dir / "foxburrowd.log");
            expect(live == std::filesystem::canonical(segments.back()), "the symlink names the last segment");
            std::vector<std::string> texts;
            for (const auto& segment : segments) texts.push_back(read_file(segment));
            // T4: each raw line in its own segment and no other.
            for (int written = 1; written <= 3; ++written)
                for (const char* how : {"fprintf", "cerr", "write"}) {
                    const auto marker = "T4-segment-" + std::to_string(written) + "-" + how;
                    for (int in = 1; in <= 3; ++in) {
                        const bool found = texts[in - 1].find(marker + "\n") != std::string::npos;
                        const char* verdict = in == written ? " is in " : " is not in ";
                        const auto segment = segments[in - 1].filename().string();
                        expect(found == (in == written), "T4: " + marker + verdict + segment);
                    }
                }
            // T2: footers are each closed segment's last line, and only there; headers chain.
            const std::string footer_word = "[log] segment continues in ";
            for (std::size_t i = 0; i < segments.size(); ++i) {
                const auto& text = texts[i];
                const auto name = segments[i].filename().string();
                const auto end = text.size() && text.back() == '\n' ? text.size() - 1 : text.size();
                const auto last_line = text.substr(text.rfind('\n', end ? end - 1 : 0) + 1);
                if (i + 1 < segments.size())
                    expect(last_line.find(footer_word + segments[i + 1].filename().string()) != std::string::npos,
                           "T2: " + name + "'s last line is its footer");
                else
                    expect(text.find(footer_word) == std::string::npos, "T2: the live " + name + " has no footer");
                const auto first_line = text.substr(0, text.find('\n'));
                const auto previous = i == 0 ? std::string("none") : segments[i - 1].filename().string();
                expect(first_line.find("previous=" + previous + " ") != std::string::npos,
                       "T2: " + name + "'s header says previous=" + previous);
            }
        }
        expect(status.value("lost_lines", -1) == 0, "status: lost_lines 0");
        expect(status.value("rotation_failures", -1) == 0, "status: rotation_failures 0");
        expect(status.value("footer_failures", -1) == 0, "status: footer_failures 0");

    } catch (const std::exception& e) {
        expect(false, std::string("reading the segments: ") + e.what());
    }

    if (failures)
        say("the segments are kept in " + root.string());
    else
        std::filesystem::remove_all(root);
    say("log_sink_check: " + std::string(failures ? "FAILED" : "passed") + " (" + std::to_string(failures) +
        " failed)");
    return failures ? 1 : 0;
}
