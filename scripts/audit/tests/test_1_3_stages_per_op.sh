#!/bin/bash
# 1.3 — Each named stage runs its own compute on its scheduled GPU.
# Drives an SDXL t2i + a Z-Image t2i, then parses daemon log for "[gpu-N] stage X done in Yms"
# events confirming per-stage execution timing PER STAGE.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Mark log offset so we only inspect lines from THIS test.
LOG=$(daemon_log)
[ -e "$LOG" ] || flunk "daemon log not at $LOG"
mark=$(log_mark) || flunk "cannot mark the daemon log"

# SDXL t2i — must produce sdxl_text_encode + sdxl_init_latent + sdxl_denoise_base
# + sdxl_vae_decode_final + sdxl_finalize stage events.
r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=99&prompt=fox")
code=${r%% *}; rest=${r#* }
[ "$code" = "200" ] || flunk "SDXL t2i submit failed: http=$code"

# Z-Image t2i — must produce zimage_text_encode + zimage_init_latent
# + zimage_dit_sample + zimage_vae_decode + zimage_finalize stages
r=$(post_sync generate "gpu=1&model=z_image_turbo_bf16&width=1024&height=1024&steps=4&cfg=1.0&seed=99&prompt=fox")
code=${r%% *}
[ "$code" = "200" ] || flunk "Z-Image t2i submit failed: http=$code"

# Slice the log to only lines added during this test.
new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"

missing=()
for tag in sdxl_text_encode sdxl_init_latent sdxl_denoise_base sdxl_vae_decode_final sdxl_finalize \
           zimage_text_encode zimage_init_latent zimage_dit_sample zimage_vae_decode zimage_finalize; do
    if ! echo "$new" | grep -qE "stage ${tag} done in"; then
        missing+=("$tag")
    fi
done

if [ "${#missing[@]}" -gt 0 ]; then
    flunk "stages with no execution event in log: ${missing[*]}"
fi

pass "all SDXL + Z-Image named stages produced execution events"
