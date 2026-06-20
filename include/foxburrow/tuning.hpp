#pragma once

// tuning.hpp — the FOUR knob-authority classes (spec §D / §18). Every tunable in
// the scheduler belongs to exactly ONE class; the class encodes WHO may set it
// and the guardrail that a stale or bad value can never break correctness (it
// can only cost performance). This is the type-level half; the concrete knob
// instances + their cross-knob ordering lints live in tuning_manifest.hpp.
//
//   OPERATOR           — a plain operator-set value (justified; the genuine
//                        handful). Correctness is fenced by physics elsewhere.
//   DERIVED            — auto-computed from cost/bandwidth/physics; NEVER
//                        hand-set; recomputed live by its source.
//   DERIVED-MULTIPLIER — operator owns a DIMENSIONLESS multiplier only; the
//                        VALUE it scales (the derived source) self-tunes. There
//                        is NO [lo,hi] clamp on the multiplier value itself —
//                        ordering lints (e.g. m_defer > m_ceil >= 1) constrain
//                        it, not a range clamp.
//   CLAMP-ENDPOINT     — operator-facing scalar with a hard [lo,hi] clamp so a
//                        stale/bad value cannot escape a safe range.
//   COMPILE-CONSTANT   — fixed in the binary (caps, thresholds); not operator-
//                        facing, not self-tuning.

#include <algorithm>
#include <cstdint>

namespace foxburrow::tuning {

enum class Authority : std::uint8_t {
    Operator = 0,
    Derived = 1,
    DerivedMultiplier = 2,
    ClampEndpoint = 3,
    CompileConstant = 4,
};

// OPERATOR — a plain operator-set value. The justification lives in the manifest.
template <class T>
struct Operator {
    static constexpr Authority authority = Authority::Operator;
    T value{};
    constexpr T get() const noexcept { return value; }
};

// DERIVED — recomputed live from physics; never operator-set.
template <class T>
struct Derived {
    static constexpr Authority authority = Authority::Derived;
    T value{};
    constexpr T get() const noexcept { return value; }
    constexpr void recompute(T from_source) noexcept { value = from_source; }
};

// DERIVED-MULTIPLIER — operator owns the dimensionless multiplier; the scaled
// quantity is whatever derived source is passed at read time. No value clamp.
struct DerivedMultiplier {
    static constexpr Authority authority = Authority::DerivedMultiplier;
    double multiplier = 1.0;
    constexpr double get(double derived_source) const noexcept {
        return multiplier * derived_source;
    }
};

// CLAMP-ENDPOINT — operator value fenced to [lo, hi]; get() always returns a
// safe value even if the stored value drifted out of range.
template <class T>
struct ClampEndpoint {
    static constexpr Authority authority = Authority::ClampEndpoint;
    T value{};
    T lo{};
    T hi{};
    constexpr T get() const noexcept { return std::clamp(value, lo, hi); }
    constexpr bool in_range() const noexcept { return value >= lo && value <= hi; }
};

// COMPILE-CONSTANT — fixed in the binary.
template <class T>
struct CompileConstant {
    static constexpr Authority authority = Authority::CompileConstant;
    T value{};
    constexpr T get() const noexcept { return value; }
};

// ---- cross-knob ordering lint helpers (used by tuning_manifest.hpp) --------
// These express the correctness-bearing inequalities as constexpr predicates so
// the manifest can static_assert them at build time (a violating profile fails
// the build rather than shipping a foot-gun).

// m_defer > m_ceil >= 1 (spec R-AK §D.0.7): a terminal deadline can never fire
// before the cold-load-ceiling deadline ("terminal-before-cold-finishes" is
// unrepresentable).
constexpr bool lint_defer_ceil(double m_defer, double m_ceil) noexcept {
    return m_ceil >= 1.0 && m_defer > m_ceil;
}

// consumer_gain_budget contractivity: update_sensitivity * sum(actuation_gain)
// < 1 (spec AJ §4.2c): the shared-demand loop is strictly contractive, so it
// cannot ring all consumers in phase. hi <= 1 is the COMPILE-CONSTANT ceiling.
constexpr bool lint_gain_contractive(double loop_gain) noexcept {
    return loop_gain < 1.0;
}

}  // namespace foxburrow::tuning
