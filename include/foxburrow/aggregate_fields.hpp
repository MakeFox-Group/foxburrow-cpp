#pragma once
// The number of fields of an aggregate, at compile time (C++20). An aggregate is initialised from N values
// that convert to anything; the largest N that compiles is its field count (Boost.PFR's technique,
// boost.org/doc/libs/release/doc/html/boost_pfr/how_it_works.html). Used to prove that a hand list names
// every field of a struct (the GenerateParams plan registry, stage_resource_plan.cpp). Holds on every
// compiler of the fleet (GCC 15 and 16; C++26 reflection would need GCC 16, design P1a).

#include <cstddef>
#include <type_traits>
#include <utility>

namespace foxburrow {
namespace aggregate_detail {
struct AnyField {
    std::size_t index;
    template <class T> constexpr operator T&() const&& noexcept;    // (declared only: never evaluated)
    template <class T> constexpr operator T&&() const&& noexcept;
};
template <class T, std::size_t... I>
constexpr bool initializable(std::index_sequence<I...>) { return requires { T{AnyField{I}...}; }; }
template <class T, std::size_t N>
constexpr std::size_t count_from() {
    if constexpr (initializable<T>(std::make_index_sequence<N + 1>{})) return count_from<T, N + 1>();
    else return N;
}
}  // namespace aggregate_detail

template <class T>
    requires std::is_aggregate_v<T>
inline constexpr std::size_t aggregate_fields = aggregate_detail::count_from<T, 0>();
}  // namespace foxburrow
