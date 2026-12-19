#pragma once

#include "foxburrow/stage_op.hpp"

#include <cstddef>
#include <filesystem>
#include <optional>
#include <string>

namespace foxburrow {

// Install before the first CUDA library initialization. Callbacks record only
// native handles; all CUDA enumeration/loading happens outside callbacks.
void install_native_module_inventory();

// Explicit INI diagnostic only: bounded concurrent-kernel activity collection.
// Enable before CUDA boot so its fixed native storage enters boot accounting.
// Finish after workers drain; writes cumulative per-device/kernel TSV totals.
void start_native_kernel_profile(const std::string& path);
void finish_native_kernel_profile() noexcept;

// CPU-only telemetry. Reports changes since its preceding observation; never
// queries driver memory or affects stage admission.
void report_native_module_inventory() noexcept;

// LAZY NATIVE CODE (owner, 2026-12-08: "It should only load kernels it needs,
// when it needs them"). The driver loads a kernel's code on its first launch on
// a card, outside the arena, and keeps it until the process ends. Booting with
// every registered kernel loaded cost each card ~822 MiB (2026-09-14 to 12-08),
// almost all of it for kernels that card never ran. Now:
//  - seal_native_code_baseline: at the boot seal, what the driver holds on the
//    card outside the arena is the baseline.
//  - native_code_forecast: a stage of an op this card has not yet run in this
//    process is planned with the code that op's first run loaded on this card
//    model before (the table), as external bytes, so admission keeps that room
//    free for the load. An op never measured is planned with the largest first
//    run measured on the model.
//  - account_native_code: when a stage's claim ends, what the driver holds
//    beyond the baseline and the charge so far is charged to the arena for good
//    (VmmSpace::charge_native), before the claim's room is let go. A first run's
//    growth is recorded in the table. A charge is given back only once three
//    readings in a row agree the memory is gone (a reading can catch a
//    physical page between its creation and its count).
void configure_native_code_table(const std::filesystem::path& file);
void seal_native_code_baseline(int device);
// (the table keys each op by its word, op_tag: the spelling the measurement file keeps across builds)
std::size_t native_code_forecast(int device, const StageOp& op);
// `record_first_run`: the stage had the card to itself, so what it added is its
// own and may be recorded as its op's first run (stages that ran only).
void account_native_code(int device, const StageOp& op, bool record_first_run);
// What the driver holds on `device` that the arena neither allocated nor
// charged (nullopt: no steady reading). An NVENC session is measured by it.
std::optional<std::size_t> native_untracked_bytes(int device);
// Another figure measured per card model, in the same table: `key` names it
// (e.g. an NVENC session's bytes per million pixels). The largest seen is kept.
void record_native_measure(int device, const std::string& key, std::size_t value);
std::optional<std::size_t> native_measure(int device, const std::string& key);

// Boot-owned native handle used only for immutable algorithm metadata queries.
// Its storage is measured with the rest of the card's native boot resources.
void initialize_planning_blaslt(int device);

} // namespace foxburrow
