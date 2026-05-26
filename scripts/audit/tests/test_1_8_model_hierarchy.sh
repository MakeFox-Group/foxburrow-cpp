#!/bin/bash
# 1.8 — Model typed hierarchy: every named subclass header present.
source "$(dirname "$0")/../lib_common.sh"

INC="$REPO_ROOT/include/foxburrow"
missing=()
# Headers explicitly named in spec §1 line 64-66 (or their canonical files).
for f in unet.hpp vae.hpp clip_l.hpp clip_g.hpp qwen3_encoder.hpp \
         flux2_dit.hpp s3_dit.hpp birefnet.hpp realesrgan.hpp \
         tagger.hpp; do
    [ -f "$INC/$f" ] || missing+=("$f")
done
# JoyCapDit + LoRA may live under different filenames; allow grep fallback.
grep -rl "class JoyCap" "$INC" >/dev/null 2>&1 || \
    grep -rl "joy_caption" "$INC" >/dev/null 2>&1 || missing+=("joy_caption")
grep -rl "apply_lora\|class LoRA" "$REPO_ROOT/src" "$INC" >/dev/null 2>&1 || missing+=("LoRA")

[ "${#missing[@]}" -eq 0 ] || flunk "missing model headers: ${missing[*]}"

pass "all spec'd Model subclasses present (UNet/VAE/CLIP-L/G/Qwen3/Flux2DiT/S3DiT/BiRefNet/RealESRGAN/Tagger/JoyCap/LoRA)"
