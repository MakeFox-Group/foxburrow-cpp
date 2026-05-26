#!/bin/bash
# 1.9 — Every Model exposes VRAM cost and system-RAM cost as properties.
# Spec §1: "Model::vram_cost_weights, Model::sys_ram_cost".
# Verify by grep against the canonical Model header.
source "$(dirname "$0")/../lib_common.sh"

M="$REPO_ROOT/include/foxburrow/model.hpp"
require_file "$M"
require_grep "vram_cost_weights" "$M"
require_grep "sys_ram_cost" "$M"

pass "Model::vram_cost_weights + Model::sys_ram_cost declared in model.hpp"
