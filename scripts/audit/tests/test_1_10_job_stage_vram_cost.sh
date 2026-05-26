#!/bin/bash
# 1.10 — Job + Stage expose expected_vram_cost(Gpu) as a property.
source "$(dirname "$0")/../lib_common.sh"

require_grep "expected_vram_cost" "$REPO_ROOT/include/foxburrow/job.hpp"
require_grep "expected_vram_cost" "$REPO_ROOT/include/foxburrow/stage.hpp"

pass "expected_vram_cost(Gpu) declared on both Job and Stage"
