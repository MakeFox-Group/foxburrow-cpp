#!/bin/bash
# 2.1 — Formula-derived activation bytes (cost_model::sdxl_unet_activation_bytes,
# cost_model::sdxl_vae_decode_activation_bytes, etc).
source "$(dirname "$0")/../lib_common.sh"

H="$REPO_ROOT/include/foxburrow/cost_model.hpp"
S="$REPO_ROOT/src/cost_model.cpp"
require_file "$H"; require_file "$S"
for fn in sdxl_unet_activation_bytes sdxl_vae_decode_activation_bytes \
          clip_text_encode_activation_bytes; do
    grep -qE "${fn}\\b" "$H" "$S" || flunk "cost-model formula '$fn' missing"
done
require_grep "bytes_per_pixel" "$S"
# resolve_activation_bytes / MeasurementStore were removed: init() had no caller,
# so the measured branch never ran and the formula branch was always taken. The
# formulas themselves (asserted above) are what this test is actually about.
require_grep "scalar_type_size" "$H"
pass "all spec'd activation-byte formulas declared in cost_model"
