#pragma once

#include "foxburrow/plan_dim.hpp"

#include <torch/torch.h>

namespace foxburrow {

// ---------------------------------------------------------------------------
// Inpaint primitives shared by every family's pipeline.
//
// These lived as static/anonymous-namespace helpers inside pipeline.cpp (SDXL) and
// were re-pasted into anima_pipeline.cpp purely because internal linkage made the
// originals un-callable from another TU. That drift was not free: the two mask
// feathers silently diverged (see mask_feather below), and the soft-inpaint blend
// ended up with three copies of a formula that already had one documented
// KEEP-vs-REPAINT exponent bug in its history. Anything a second family needs
// belongs HERE, with external linkage, not copied.
// ---------------------------------------------------------------------------

// Separable Gaussian feather of a [1,C,H,W] float mask/image.
//
// `sigma` IS the user's mask_blur — do NOT pre-scale it at the call site. This
// matches A1111/Forge (processing.py), which passes mask_blur straight to
// cv2.GaussianBlur: kernel = 2*int(2.5*sigma+0.5)+1, true normalised Gaussian,
// reflect-101 edges (== PyTorch 'reflect'). For very large sigma (masking.fill's
// 256/64 radii) it downsamples first so the kernel stays small — PIL's GaussianBlur
// is itself a box approximation, so this is visually equivalent and avoids a
// >1000-tap convolution. The radius is clamped to the extent so a large radius on a
// narrow tensor can't crash reflection_pad2d.
//
// NOTE: the Anima copy this replaces used sigma = mask_blur*0.5, radius = ceil(3*sigma)
// and REPLICATE padding — the PIL *fill* convention, not the mask-blur one. For the
// default mask_blur=10 that is sigma 5 vs 10: a visibly weaker feather than SDXL gave
// for the identical user parameter. This (SDXL/A1111) convention is the correct one.
torch::Tensor mask_feather(const torch::Tensor& m, double sigma);
// CPU/Meta implementation with explicit tensor storage and no opaque native
// convolution workspace; use directly when tracing CPU preparation.
torch::Tensor mask_feather_cpu(const torch::Tensor& m, double sigma);

// PIL Image.getbbox() + pad clamp on a [1,1,H,W] float mask (1=repaint). thr matches
// uint8 non-zero (round(v*255) >= 1). x2/y2 EXCLUSIVE (PIL). false on an all-black mask.
// (A1111 masking.py get_crop_region_v2)
bool crop_region(const torch::Tensor& mask, int pad, int W, int H,
                 int& x1, int& y1, int& x2, int& y2);

// Port of A1111 masking.expand_crop_region — grow the crop box to the processing aspect
// ratio (verbatim integer logic; diff>0 in the taken branch so C++ trunc == Python //).
void expand_region(int& x1, int& y1, int& x2, int& y2,
                   int proc_w, int proc_h, int img_w, int img_h);

// Fill the masked (repaint) region by propagating surrounding colours inward via a
// normalised push-pull pyramid (avg-pool the premultiplied image + coverage down to ~1px
// so a large hole's centre is always covered, then pull back up restoring known pixels).
//
// clamp01: clamp the result to [0,1]. SDXL passes TRUE — its image is [0,1]. Anima passes
// FALSE because its image is in [-1,1], where a [0,1] clamp would destroy the signal. This
// is the ONLY difference between the two copies this replaces; note it is "no clamp", NOT
// a [-1,1] clamp.
torch::Tensor masking_fill(const torch::Tensor& img, const torch::Tensor& mask01,
                           bool clamp01);

// The per-step inpaint composite applied to each x0 prediction: lock the KEEP region to
// the clean original latent, let the masked region take the freshly-denoised estimate.
//
//   denoised : this step's x0 estimate.
//   z0       : the clean original latent (SDXL init_latent / Anima inpaint_z0).
//   keep     : the KEEP mask (1 = keep original). NOTE repaint = 1 - keep.
//   soft     : false = binary blend; true = Forge soft_inpainting's magnitude-preserving
//              latent_blend with modified_nmask = repaint^(sigma^power * scale).
//
// The KEEP-vs-REPAINT direction is the subtle part and has bitten this code before:
// Forge's self.nmask is the REPAINT mask, foxburrow's is the KEEP mask, so the exponent
// must be applied to (1 - keep). Exponentiating KEEP instead gives an init weight of
// (1-p)^e rather than Forge's 1-p^e. That bug is why this formula must live in exactly
// ONE place — it previously had three copies (one of them dead and never fixed).
torch::Tensor apply_inpaint_blend(const torch::Tensor& denoised,
                                  const torch::Tensor& z0,
                                  const torch::Tensor& keep,
                                  double sigma,
                                  bool soft,
                                  double power,
                                  double scale,
                                  double detail);

// Inpaint "only masked" (inpaint_full_res): the request inpaints a padded box of the mask, upscaled to the
// canvas, and the decode pastes it back into the source. Off with hires (the hires pass replaces it). One
// test for every family's preparation, decode and planner.
struct GenerateParams;
bool inpaint_only_masked(const GenerateParams& req);

// The "only masked" box in the canvas the decode pastes into (its left and top edge, its height and width).
// A plan's trace gives symbols (the box follows the mask's content, so a template serves every box); a run
// gives the prepared box's numbers.
struct InpaintBox { plan::Dim x1, y1, height, width; };
InpaintBox inpaint_box(int x1, int y1, int x2, int y2);
// The full-res paste-back (Forge apply_overlay; the one copy for SDXL, MOSS and Anima): `decoded` resized to the
// box (bicubic, clamped to [lo, hi]) and copied into a clone of `original` at the box.
torch::Tensor paste_inpaint_box(const torch::Tensor& original, const torch::Tensor& decoded, const InpaintBox& box,
                                double lo, double hi);
// The overlay composite: `original` where the overlay is 0, `image` where it is 1.
torch::Tensor blend_inpaint_overlay(const torch::Tensor& original, const torch::Tensor& image,
                                    const torch::Tensor& overlay);

}  // namespace foxburrow
