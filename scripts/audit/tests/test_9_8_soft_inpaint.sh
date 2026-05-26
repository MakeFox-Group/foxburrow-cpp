#!/bin/bash
# 9.8 — SDXL inpainting + soft_inpainting actually engaged.
# Behavioural: send the same img2img twice with sharp vs gradient mask;
# soft path must differ from binary when mask is non-binary.
source "$(dirname "$0")/../lib_common.sh"
ensure_daemon

# Need a baseline image.
BASE_IMG="$TMP_DIR/inpaint_base.png"
if [ ! -f "$BASE_IMG" ]; then
    r=$(post_sync generate "gpu=0&model=xavier_v10&width=512&height=512&steps=12&cfg=5.5&seed=98&sampler=dpmpp_2m_sde&scheduler=karras&prompt=red%20fox%20on%20grass")
    code=${r%% *}; [ "$code" = "200" ] || flunk "base image gen http=$code"
    cp "${r##* }" "$BASE_IMG"
fi

# Gradient mask (so soft formula doesn't degenerate to binary).
GRAD_MASK="$TMP_DIR/grad_mask.png"
python3 - <<PYEOF
import zlib, struct, math
W = H = 512; cx, cy = W/2, H/2; R = 128.0; W_edge = 48.0
pixels = bytearray()
for y in range(H):
    row = bytearray([0])
    for x in range(W):
        d = math.sqrt((x - cx)**2 + (y - cy)**2)
        if d <= R: v = 255
        elif d >= R + W_edge: v = 0
        else: v = int(round(255 * (1 - (d - R) / W_edge)))
        row.append(v)
    pixels.extend(row)
def chunk(t,d): return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t+d) & 0xFFFFFFFF)
open("${GRAD_MASK}","wb").write(b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 0, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(bytes(pixels), 9))
    + chunk(b"IEND", b""))
PYEOF
B64=$(base64 -w0 < "$GRAD_MASK" | tr '+/' '-_')

# Binary blend.
r=$(post_sync img2img "model=xavier_v10&width=512&height=512&steps=12&cfg=5.5&seed=98&sampler=dpmpp_2m_sde&scheduler=karras&prompt=a%20cyberpunk%20wolf%20helmet&denoising_strength=0.85&inpaint_full_res=0&mask_blur=0&inpaint_fill=0&mask_b64=${B64}" "$BASE_IMG")
code=${r%% *}; bytes=$(echo $r | awk '{print $2}'); md5_bin=$(echo $r | awk '{print $3}')
[ "$code" = "200" ] || flunk "binary inpaint http=$code"

# Soft blend (same seed/params, +soft_inpainting=1).
r=$(post_sync img2img "model=xavier_v10&width=512&height=512&steps=12&cfg=5.5&seed=98&sampler=dpmpp_2m_sde&scheduler=karras&prompt=a%20cyberpunk%20wolf%20helmet&denoising_strength=0.85&inpaint_full_res=0&mask_blur=0&inpaint_fill=0&soft_inpainting=1&soft_mask_blend_power=1.0&soft_mask_blend_scale=1.0&soft_inpaint_detail_preservation=4.0&mask_b64=${B64}" "$BASE_IMG")
code=${r%% *}; md5_soft=$(echo $r | awk '{print $3}')
[ "$code" = "200" ] || flunk "soft inpaint http=$code"

[ "$md5_bin" != "$md5_soft" ] || flunk "soft_inpainting=1 produced IDENTICAL md5 to soft=0 → soft path not engaged"
pass "inpaint engaged; binary md5=$md5_bin / soft md5=$md5_soft (DIFFER)"
