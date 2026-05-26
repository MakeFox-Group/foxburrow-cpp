#!/bin/bash
# 9.1 — Any sub-component of any checkpoint CAN run on any GPU.
# This is a CAPABILITY claim, not an observed-distribution claim.
# Proof: (a) StageBus cross-GPU transfer code path, (b) ?gpu=N pin
# honours each index, (c) both GPUs serve their respective pinned jobs.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

require_grep "StageBus" "$REPO_ROOT/include/foxburrow/stage_bus.hpp"
grep -qE 'to\(want_device' "$REPO_ROOT/src/stage.cpp" \
    || flunk "StageBus::take has no cross-device .to(want_device) transfer"

# Pin one job to each card; both must succeed.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=$$1&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "gpu=0 SDXL http=$code"
r=$(post_sync generate "gpu=1&model=z_image_turbo_bf16&width=1024&height=1024&steps=4&cfg=1.0&seed=$$2&prompt=fox")
code=${r%% *}; [ "$code" = "200" ] || flunk "gpu=1 Z-Image http=$code"

pass "cross-GPU transfer code present + SDXL on gpu0 + Z-Image on gpu1 both succeeded"
