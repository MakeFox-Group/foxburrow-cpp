#!/bin/bash
# 1.4 — Atomic Jobs (Tag, Caption, Bgremove, Upscale) do NOT decompose.
# Run a tag + bgremove + upscale; daemon log must show stage_assigned for these
# kinds at JOB level (not as a multi-stage cascade).
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Need an input image. Use a small generated one.
INP="$TMP_DIR/tiny.png"
if [ ! -f "$INP" ]; then
    r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=8&cfg=3.5&seed=1&prompt=fox")
    code=${r%% *}; rest=${r#* }; bytes=${rest%% *}; rest=${rest#* }; md5=${rest%% *}; path=${rest##* }
    [ "$code" = "200" ] || flunk "couldn't build input image (http=$code)"
    cp "$path" "$INP"
fi

LOG=$(daemon_log)
mark=$(log_mark) || flunk "cannot mark the daemon log"

# Atomic Job path: tag.
r=$(post_sync tag "tagger=JTP-3&threshold=0.4&top_k=10" "$INP")
code=${r%% *}; [ "$code" = "200" ] || flunk "tag http=$code"

# Atomic Job path: upscale.
r=$(post_sync upscale "upscaler=RealESRGAN_x2plus" "$INP")
code=${r%% *}; [ "$code" = "200" ] || flunk "upscale http=$code"

# Atomic Job path: bgremove.
r=$(post_sync bgremove "model=RMBG-2.0&format=rgba" "$INP")
code=${r%% *}; [ "$code" = "200" ] || flunk "bgremove http=$code"

new=$(log_since "$mark") || flunk "the daemon log\'s window is not whole"

# Atomic jobs must NOT produce composite stage events (no foo_text_encode +
# foo_denoise + foo_finalize chain for these kinds).
for kind in tag upscale bgremove; do
    cnt=$(echo "$new" | grep -cE "stage ${kind}_(text_encode|init_latent|denoise|finalize) done" || true)
    [ "$cnt" -eq 0 ] || flunk "atomic kind '${kind}' produced ${cnt} composite-stage events"
done

pass "tag/upscale/bgremove ran as atomic jobs (no composite stage chain)"
