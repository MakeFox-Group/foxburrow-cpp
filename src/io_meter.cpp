#include "foxburrow/io_meter.hpp"

#include <array>

namespace foxburrow {
namespace {

struct Cell {
    std::atomic<std::int64_t>  us{0};
    std::atomic<std::uint64_t> bytes{0};
    std::atomic<std::uint64_t> calls{0};
};
std::array<Cell, static_cast<std::size_t>(IoPhase::kCount)>& cells() {
    static std::array<Cell, static_cast<std::size_t>(IoPhase::kCount)> c;
    return c;
}

double gib(std::uint64_t b) { return b / (1024.0 * 1024.0 * 1024.0); }

std::string one(const char* name, const IoPhaseTotals& t) {
    const double s = t.us / 1e6;
    char buf[192];
    // Rate is the honest summary of a phase: seconds alone say nothing without
    // the bytes that bought them.
    std::snprintf(buf, sizeof(buf), "%s=%.1fs/%.1fGiB(%.2fGiB/s,n=%llu)",
                  name, s, gib(t.bytes),
                  s > 0.0 ? gib(t.bytes) / s : 0.0,
                  static_cast<unsigned long long>(t.calls));
    return std::string(buf);
}

}  // namespace

void io_meter_add(IoPhase p, std::int64_t us, std::uint64_t bytes) noexcept {
    auto& c = cells()[static_cast<std::size_t>(p)];
    c.us.fetch_add(us, std::memory_order_relaxed);
    c.bytes.fetch_add(bytes, std::memory_order_relaxed);
    c.calls.fetch_add(1, std::memory_order_relaxed);
}

IoPhaseTotals io_meter_get(IoPhase p) noexcept {
    auto& c = cells()[static_cast<std::size_t>(p)];
    IoPhaseTotals t;
    t.us    = c.us.load(std::memory_order_relaxed);
    t.bytes = c.bytes.load(std::memory_order_relaxed);
    t.calls = c.calls.load(std::memory_order_relaxed);
    return t;
}

std::string io_meter_report() {
    return "[io] " + one("disk", io_meter_get(IoPhase::Disk))
         + " "     + one("pin",  io_meter_get(IoPhase::Pin))
         + " "     + one("h2d",  io_meter_get(IoPhase::H2D))
         + " "     + one("d2h",  io_meter_get(IoPhase::D2H));
}

}  // namespace foxburrow
