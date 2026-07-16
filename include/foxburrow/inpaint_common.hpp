#pragma once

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

}  // namespace foxburrow
