#pragma once

// SizeExpr: the plan system's expression engine (design-unified-plan-system-2026-12-16.md §5.1).
//
// A plan template's sizes, counts and costs are expressions over the job's symbols (latent height, frames,
// text tokens, steps...). Expressions live in an ExprPool: hash-consed, append-only nodes whose operands
// always come before them, so one forward pass over the pool evaluates every node exactly once (the
// evaluation order IS the storage order). Correctness never depends on simplification: normalisation exists
// for compactness and for recognising equal guards.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

namespace foxburrow::plan {

// An index into an ExprPool. 0 is never a node (kNoExpr): a Dim with no expression is a constant.
using ExprId = std::uint32_t;
inline constexpr ExprId kNoExpr = 0;

enum class ExprOp : std::uint8_t {
    Const,      // k
    Symbol,     // symbols[k]
    Add,        // operands summed (n-ary, flattened, constants folded, like terms combined)
    Mul,        // operands multiplied (n-ary, flattened, constants folded into one leading Const)
    FloorDiv,   // floor(a / b), b > 0 checked at evaluation
    Mod,        // a mod b, in [0, b), b > 0 checked at evaluation
    Min,
    Max,
    Atom,       // a trace result filled by the evaluator after the replay (Peak, Pool, Slot, Workspace)
};

// What an Atom stands for (§5.4): results of replaying a body's events, or a library operator's workspace.
// Funding: an operator use's PreparedUse::funding at the evaluated geometry (body = the use).
enum class AtomKind : std::uint8_t { Peak, Pool, Slot, Workspace, Funding };
struct AtomRef {
    AtomKind kind;
    std::uint32_t body = 0;    // Peak/Pool/Slot: the body; Workspace: the operator use
    std::uint32_t index = 0;   // Slot: which slot
    bool operator==(const AtomRef&) const = default;
};

// A symbol as the family declares it (§7): bounds and a modular fact. S3: every symbol is at least 2.
struct SymbolInfo {
    std::string name;
    std::int64_t lo = 2;
    std::int64_t hi = INT64_C(1) << 40;
    std::int64_t modulus = 1;   // value = residue (mod modulus)
    std::int64_t residue = 0;
};

enum class Relation : std::uint8_t { EQ, NE, LT, LE, GT, GE };
// A recorded condition: lhs REL rhs.
struct Guard {
    ExprId lhs = kNoExpr, rhs = kNoExpr;
    Relation rel = Relation::EQ;
    bool operator==(const Guard&) const = default;
};
enum class Truth : std::uint8_t { False, True, Unknown };

class ExprPool {
public:
    struct Node {
        ExprOp op;
        bool has_atom;           // depends on an Atom (evaluated after the replay)
        std::uint32_t first;     // operands: args_[first, first + count)
        std::uint32_t count;
        std::int64_t k;          // Const value, Symbol index, Atom index
    };

    ExprPool();

    // Leaves.
    ExprId constant(std::int64_t value);
    ExprId symbol(std::uint32_t index);
    std::uint32_t add_symbol(SymbolInfo info);
    ExprId atom(AtomRef ref);

    // Builders; each returns a normalised, hash-consed node (folding constants where every operand is one).
    ExprId add(ExprId a, ExprId b);
    ExprId sub(ExprId a, ExprId b);
    ExprId mul(ExprId a, ExprId b);
    ExprId floordiv(ExprId a, ExprId b);
    ExprId ceildiv(ExprId a, ExprId b);              // floor((a + b - 1) / b), b > 0
    ExprId mod(ExprId a, ExprId b);
    ExprId align_up(ExprId a, std::int64_t to);      // ceildiv(a, to) * to
    ExprId min(ExprId a, ExprId b);
    ExprId max(ExprId a, ExprId b);

    // Introspection.
    std::size_t size() const noexcept { return nodes_.size(); }
    const Node& node(ExprId id) const { return nodes_.at(id); }
    std::span<const ExprId> operands(ExprId id) const;
    bool is_const(ExprId id) const { return nodes_.at(id).op == ExprOp::Const; }
    std::int64_t const_value(ExprId id) const;
    // The constant an expression adds to its variable part: a sum's constant operand (a sum folds its
    // constants into one), a constant's own value, 0 for anything else.
    std::int64_t constant_term(ExprId id) const;
    const std::vector<SymbolInfo>& symbols() const noexcept { return symbols_; }
    const std::vector<AtomRef>& atoms() const noexcept { return atoms_; }
    std::string to_string(ExprId id) const;
    // `roots` as text, every operator node that two or more places of them read written once, under a name
    // ("e17": its id), its definition before its first use. Written in full at every place, a shared
    // sub-expression makes the text exponential in the depth (one H3 guard was 2.2 GB).
    struct SharedText {
        std::string definitions;          // "e17 = ...; e20 = ..." (empty when nothing is shared)
        std::vector<std::string> roots;   // parallel to the roots asked
    };
    SharedText to_shared_text(std::span<const ExprId> roots) const;

    // Evaluation: forward passes over `nodes` (ascending ids, a closure: every operand of a listed node listed
    // or evaluated before -- closure()), node i's value in values[i] (sized size() by the caller, 0 where not
    // evaluated). Phase 1 evaluates the listed nodes that do not depend on an Atom, with the bindings, which
    // the CALLER checks first (check_bindings: one value per symbol, each within its facts); phase 2 passes the atoms' values and evaluates the listed nodes that do.
    // Overflow, a zero or negative divisor, and a symbol outside its declared bounds or modulus throw.
    void evaluate(std::span<const std::int64_t> symbol_values, std::vector<std::int64_t>& values,
                  std::span<const ExprId> nodes) const;
    // The same, for a caller that reads only some of the nodes (a template evaluated at a count where part of
    // its program does not run): a node whose evaluation throws a domain or overflow error gets the value 0
    // and is listed in `failed` with the error's text, and the rest are evaluated. The caller refuses if
    // anything it reads depends on a failed node (depends_on_failed).
    struct FailedNode { ExprId node; std::string why; };
    void evaluate(std::span<const std::int64_t> symbol_values, std::vector<std::int64_t>& values,
                  std::span<const ExprId> nodes, std::vector<FailedNode>& failed) const;
    // Per node: whether it is one of `failed` or reads one, however deep.
    std::vector<std::uint8_t> depends_on_failed(const std::vector<FailedNode>& failed) const;
    // (phase 2; a node that fails is given 0 and listed, as in the evaluate above)
    void evaluate_atoms(std::span<const std::int64_t> atom_values, std::vector<std::int64_t>& values,
                        std::span<const ExprId> nodes, std::vector<FailedNode>& failed) const;
    // Every node `roots` read, transitively, ascending (node 0 and kNoExpr left out); `skip` (when given, sized
    // size()) marks nodes already listed elsewhere, left out with their operands' walk continuing.
    std::vector<ExprId> closure(std::span<const ExprId> roots, const std::vector<std::uint8_t>* skip = nullptr) const;
    // Checks the bindings against the symbols' declared facts; returns the first violation or "".
    std::string check_bindings(std::span<const std::int64_t> symbol_values) const;

    // The analyzer (§5.1): proves a relation always true or always false from the symbols' bounds and
    // modular facts (interval arithmetic and modular sets); Unknown otherwise.
    Truth prove(const Guard& guard) const;
    // Evaluates a guard on evaluated node values.
    static bool holds(const Guard& guard, std::span<const std::int64_t> values);

    struct Range { std::int64_t lo, hi; };
    Range range(ExprId id) const;       // interval of the node over the symbols' bounds (saturating)
    struct Modular { std::int64_t modulus, residue; };   // modulus 0: exactly `residue`; 1: nothing known
    Modular modular(ExprId id) const;

    // Serialisation support (§8): raw node and operand arrays, rebuilt by `restore`.
    const std::vector<Node>& raw_nodes() const noexcept { return nodes_; }
    const std::vector<ExprId>& raw_args() const noexcept { return args_; }
    void restore(std::vector<SymbolInfo> symbols, std::vector<AtomRef> atoms, std::vector<Node> nodes,
                 std::vector<ExprId> args);

private:
    struct Key {
        ExprOp op;
        std::int64_t k;
        std::vector<ExprId> operands;
        bool operator==(const Key&) const = default;
    };
    struct KeyHash { std::size_t operator()(const Key&) const noexcept; };

    ExprId intern(ExprOp op, std::int64_t k, std::vector<ExprId> operands);
    ExprId build_add(std::vector<ExprId> terms);
    ExprId build_mul(std::vector<ExprId> factors);
    // A term as (coefficient, the rest): 6*x -> (6, x); x -> (1, x); a Const -> (c, kNoExpr).
    std::pair<std::int64_t, ExprId> split_coefficient(ExprId id);
    std::optional<std::pair<ExprId, std::int64_t>> divide_terms(ExprId a, std::int64_t d);

    std::vector<Node> nodes_;
    std::vector<ExprId> args_;
    std::vector<SymbolInfo> symbols_;
    std::vector<AtomRef> atoms_;
    // (open addressing: interning runs for every allocation and size a trace records, and the node-based
    //  std::unordered_map's pointer chasing was 2.3% of a burrow's CPU in a plan round, glucose 12-17; the
    //  atoms by index, where a linear search made the compiler's atom lookups quadratic, 0.9%)
    struct AtomHash { std::size_t operator()(const AtomRef&) const noexcept; };
    boost::unordered_flat_map<AtomRef, std::uint32_t, AtomHash> atom_index_;
    boost::unordered_flat_map<Key, ExprId, KeyHash> interned_;
    mutable std::vector<Range> ranges_;        // analyzer caches, grown lazily
    mutable std::vector<Modular> modulars_;
};

// Checked 64-bit arithmetic used by the evaluator (and by Dim outside a trace).
std::int64_t checked_add(std::int64_t a, std::int64_t b);
std::int64_t checked_mul(std::int64_t a, std::int64_t b);
std::int64_t floor_div(std::int64_t a, std::int64_t b);   // b > 0
std::int64_t floor_mod(std::int64_t a, std::int64_t b);   // b > 0, result in [0, b)

const char* relation_name(Relation rel) noexcept;

}  // namespace foxburrow::plan
