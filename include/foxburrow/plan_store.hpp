#pragma once

// Templates kept on disk (to-do plan 2026-12-18, "DESIGN 2.3").
//
// <[dirs] cache>/plans/<build id>/
//   k/<sha256(key text)>.key   a KEY FILE: the key's text, its exact-only verdict, and per variant the name of
//                              its body and its verification state (R3). Small; rewritten as verification grows.
//   v/<sha256(body)>.var       a VARIANT BODY: one compiled variant, written once and never again, named by
//                              the SHA-256 of its payload (two keys with the same program share one body).
//   lock                       held shared by every process using the directory; a build directory whose lock
//                              can be taken is another build's leftover and is removed at startup.
//   gc.lock                    shared around a body-and-key write and around a load; exclusive for a sweep.
// Both kinds: a 4-byte magic (FBPK, FBPV), the format number and the payload length (8 bytes each), the
// payload (varints; signed values zigzag; doubles 8 bytes), the payload's SHA-256. A file that fails any
// check is logged with its consequence, removed, and what it held is traced again: never a wrong plan.
//
// The BUILD ID names the directory: a SHA-256 over the ELF build ids of every ELF file mapped into the
// process at startup (the binary and every library; a file with no build id note is hashed whole and
// named in the log), their paths, the CUDA runtime, driver API, cuDNN and cuBLASLt versions, and the
// kernel driver's version line. File times and inodes are not part of it: the same bytes keep the store,
// other bytes under the same name do not.
//
// What is stored: every template's variants and state, and a discarded template's verdict. Nothing per job
// is ever in a variant (components, transfers and prepared models are attached after the cache:
// plan_cache.cpp plans_of refuses a trace that carries one). Library operators are never stored: they are
// prepared again from the evaluated geometry, for the asking card. Exact-tier plans are not stored (they
// have no compiled program to prepare operators from).
//
// The budget ([caches] plan_disk_cache_gib). A sweep (at startup, and when a write takes the store past the
// budget) removes every body no key names; then, while the store is past the budget, the least recently used
// keys (a load or a write is a use) and with them the bodies no other key names. A removed key is written
// again at its next change if it is still in memory, and traced again otherwise.

#include "foxburrow/plan_template.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace foxburrow::plan::store {

// A variant's serving proof (9f (B)): its regions' runs (shadow or served) across every key it answered, on this
// build's store -- runs that walked the program, those defective (a conflict, a loss, an unplanned put-back, a held
// range, a failed region, past the declared terms: plan::run_defective) and the largest residual run-only peak of a
// clean run.
// `revoked`: a served run was defective, so the variant is back in shadow for this build. Kept with the variant,
// never in memory alone.
struct VariantProof {
    std::uint64_t runs = 0, defective = 0;
    std::uint64_t residual_max = 0;   // bytes
    bool revoked = false;
    // E38: runs of an answer R3's gap left to its run (plan_stage: "template+run-verify") that did not verify it --
    // the run did not match its plan in full. Any: the variant's gaps are traced again, as before E38.
    std::uint64_t run_misses = 0;
};
struct StoredVariant {
    std::shared_ptr<const PlanVariant> variant;
    std::vector<std::uint8_t> division_seen;
    std::vector<std::uint16_t> class_seen;
    std::vector<std::set<std::int64_t>> verified;
    std::string created_by;   // why the variant was made (VariantState::created_by)
    VariantProof proof = {};
};
struct StoredKey {
    bool exact_only = false;
    std::string reason;
    std::vector<StoredVariant> variants;
};

// Once at startup. `budget_gib`: [caches] plan_disk_cache_gib (-1 off, 0 no limit, N GiB). An empty
// directory or -1: templates are kept in memory only, said in the log.
void configure(const std::filesystem::path& cache_directory, int budget_gib);

// The key's stored state, read the first time the key is asked for.
std::optional<StoredKey> load(const std::string& key);
// Written in the background (the latest state per key wins).
void save(const std::string& key, StoredKey state);
// 9f (B): one region run added to the proof of a stored variant (named by its body's digest) of a key whose entry
// is not in memory. Applied by the writer, never on the caller's thread: to the key's queued state when one waits,
// else to its key file alone (no body read).
void add_proof_run(const std::string& key, const std::string& digest, bool defective, std::uint64_t residual,
                   bool revoke);
// One run added to a proof (the one rule, the store's queue and the cache's entries alike): counted, a defective
// one counted as such, a clean one's residual into the bound; `revoke` revokes it (9f (B): a served run defective or
// past its funding).
void add_run(VariantProof& proof, bool defective, std::uint64_t residual, bool revoke);
// The lock a load holds from reading a key file to taking in its queued proof runs: a caller that decides "this
// key's entry is not in memory, so its run goes to the queue" holds it across the decision and the queueing, so no
// load falls between them (plan::note_variant_run). Striped by the key. Never held while taking a template entry's
// lock (a load takes it under its entry's lock: the order is entry, then this).
std::unique_lock<std::mutex> proof_lock(const std::string& key);

// One key file (k/<digest>.key) with the bodies it names (beside it, in ../v): its key and state. Throws
// naming what does not read, a body included. (plan_eval_bench's reader; load is the one that repairs.)
std::pair<std::string, StoredKey> read_file(const std::filesystem::path& path);

// The serialised form of one variant, and back (a body's payload; also the tests' round trip).
std::string encode_variant(const PlanVariant& variant);
// A proof through a key file's variant record and back, as the store writes and reads it (the tests' round trip;
// throws as the key file's reader refuses a proof that cannot be).
VariantProof proof_round_trip(const VariantProof& proof);
std::shared_ptr<PlanVariant> decode_variant(const std::string& bytes);
// A file's frame around a payload, and back (the tests'): `magic` is 4 characters. unframe throws naming
// what is wrong (magic, format, length, checksum).
// (`digest`: frame, the payload's SHA-256 where the caller has it already; unframe, where to put it)
std::string frame(std::string_view magic, const std::string& payload, const std::string* digest = nullptr);
std::string unframe(std::string_view magic, const std::string& file, std::string* digest = nullptr);

}  // namespace foxburrow::plan::store
