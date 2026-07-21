#include "foxburrow/ltx_preprocess.hpp"

#include <spdlog/spdlog.h>

#include <cmath>
#include <cstring>
#include <vector>

#if defined(FOXBURROW_HAVE_X264) && defined(FOXBURROW_HAVE_OPENH264)
extern "C" {
#include <x264.h>
}
#include <wels/codec_api.h>
#define FOXBURROW_LTX_PREPROCESS 1
#endif

namespace foxburrow {
namespace {

#ifdef FOXBURROW_LTX_PREPROCESS

// BT.601 limited range, which is what swscale picks by default converting
// rgb24 -> yuv420p at these sizes -- the same path PyAV's
// VideoFrame.from_ndarray(...).reformat("yuv420p") takes in the reference.
// The round-trip has to use one matrix in both directions or the guide comes
// back with a colour cast, which the model would then animate.
inline std::uint8_t clamp_u8(int v) { return static_cast<std::uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v)); }

void rgb_to_yuv420(const std::uint8_t* rgb, int w, int h,
                   std::vector<std::uint8_t>& y,
                   std::vector<std::uint8_t>& u,
                   std::vector<std::uint8_t>& v) {
    const int cw = w / 2, ch = h / 2;
    y.assign(static_cast<std::size_t>(w) * h, 0);
    u.assign(static_cast<std::size_t>(cw) * ch, 0);
    v.assign(static_cast<std::size_t>(cw) * ch, 0);

    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            const std::uint8_t* p = rgb + (static_cast<std::size_t>(j) * w + i) * 3;
            const double R = p[0], G = p[1], B = p[2];
            const double Y = 0.257 * R + 0.504 * G + 0.098 * B + 16.0;
            y[static_cast<std::size_t>(j) * w + i] = clamp_u8(static_cast<int>(std::lround(Y)));
        }
    }
    // Chroma is box-averaged over each 2x2 block before subsampling, matching
    // swscale's default for this conversion. This halving of chroma resolution
    // is most of what the round-trip actually does to a clean illustration.
    for (int j = 0; j < ch; ++j) {
        for (int i = 0; i < cw; ++i) {
            double sr = 0, sg = 0, sb = 0;
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    const std::uint8_t* p =
                        rgb + ((static_cast<std::size_t>(j) * 2 + dy) * w + (i * 2 + dx)) * 3;
                    sr += p[0]; sg += p[1]; sb += p[2];
                }
            }
            sr /= 4.0; sg /= 4.0; sb /= 4.0;
            const double U = -0.148 * sr - 0.291 * sg + 0.439 * sb + 128.0;
            const double V =  0.439 * sr - 0.368 * sg - 0.071 * sb + 128.0;
            u[static_cast<std::size_t>(j) * cw + i] = clamp_u8(static_cast<int>(std::lround(U)));
            v[static_cast<std::size_t>(j) * cw + i] = clamp_u8(static_cast<int>(std::lround(V)));
        }
    }
}

void yuv420_to_rgb(const std::uint8_t* y, int ys,
                   const std::uint8_t* u, int us,
                   const std::uint8_t* v, int vs,
                   int w, int h, std::uint8_t* rgb) {
    for (int j = 0; j < h; ++j) {
        for (int i = 0; i < w; ++i) {
            const double Y = static_cast<double>(y[static_cast<std::size_t>(j) * ys + i]) - 16.0;
            const double U = static_cast<double>(u[static_cast<std::size_t>(j / 2) * us + i / 2]) - 128.0;
            const double V = static_cast<double>(v[static_cast<std::size_t>(j / 2) * vs + i / 2]) - 128.0;
            std::uint8_t* p = rgb + (static_cast<std::size_t>(j) * w + i) * 3;
            p[0] = clamp_u8(static_cast<int>(std::lround(1.164 * Y + 1.596 * V)));
            p[1] = clamp_u8(static_cast<int>(std::lround(1.164 * Y - 0.813 * V - 0.391 * U)));
            p[2] = clamp_u8(static_cast<int>(std::lround(1.164 * Y + 2.018 * U)));
        }
    }
}

#endif  // FOXBURROW_LTX_PREPROCESS

}  // namespace

bool ltx_preprocess_available() {
#ifdef FOXBURROW_LTX_PREPROCESS
    return true;
#else
    return false;
#endif
}

torch::Tensor ltx_preprocess(const torch::Tensor& hwc_u8, int crf) {
    if (crf <= 0) return hwc_u8;
#ifndef FOXBURROW_LTX_PREPROCESS
    static bool warned = false;
    if (!warned) {
        warned = true;
        spdlog::warn("[ltx] LTXVPreprocess skipped — built without x264/openh264. "
                     "The guide frame stays pristine, which is NOT what the reference "
                     "workflow feeds the model (it round-trips it through H.264 at crf {}).",
                     crf);
    }
    return hwc_u8;
#else
    TORCH_CHECK(hwc_u8.dim() == 3 && hwc_u8.size(2) == 3, "ltx-preprocess: expected [H,W,3] u8");
    auto src = hwc_u8.to(torch::kCPU).contiguous();
    // The reference crops to even dimensions before encoding; ours are /32 so
    // this is a no-op, but keep it so an odd input cannot break the encoder.
    const int h = static_cast<int>(src.size(0)) / 2 * 2;
    const int w = static_cast<int>(src.size(1)) / 2 * 2;
    if (h != src.size(0) || w != src.size(1)) src = src.narrow(0, 0, h).narrow(1, 0, w).contiguous();

    std::vector<std::uint8_t> yb, ub, vb;
    rgb_to_yuv420(src.data_ptr<std::uint8_t>(), w, h, yb, ub, vb);

    // ---- encode one frame with libx264 (crf, preset veryfast) --------------
    x264_param_t param;
    if (x264_param_default_preset(&param, "veryfast", nullptr) < 0) return hwc_u8;
    param.i_csp        = X264_CSP_I420;
    param.i_width      = w;
    param.i_height     = h;
    param.i_fps_num    = 1;
    param.i_fps_den    = 1;
    param.i_keyint_max = 1;             // single frame: it must be an IDR
    param.b_repeat_headers = 1;
    param.b_annexb     = 1;
    param.i_log_level  = X264_LOG_NONE;
    param.rc.i_rc_method = X264_RC_CRF;
    param.rc.f_rf_constant = static_cast<float>(crf);
    if (x264_param_apply_profile(&param, "high") < 0) return hwc_u8;

    x264_t* enc = x264_encoder_open(&param);
    if (!enc) { spdlog::warn("[ltx] x264_encoder_open failed; guide left pristine"); return hwc_u8; }

    x264_picture_t pic_in, pic_out;
    x264_picture_init(&pic_out);
    if (x264_picture_alloc(&pic_in, X264_CSP_I420, w, h) < 0) {
        x264_encoder_close(enc); return hwc_u8;
    }
    for (int j = 0; j < h; ++j)
        std::memcpy(pic_in.img.plane[0] + j * pic_in.img.i_stride[0], yb.data() + static_cast<std::size_t>(j) * w, w);
    for (int j = 0; j < h / 2; ++j) {
        std::memcpy(pic_in.img.plane[1] + j * pic_in.img.i_stride[1], ub.data() + static_cast<std::size_t>(j) * (w / 2), w / 2);
        std::memcpy(pic_in.img.plane[2] + j * pic_in.img.i_stride[2], vb.data() + static_cast<std::size_t>(j) * (w / 2), w / 2);
    }
    pic_in.i_pts = 0;

    std::vector<std::uint8_t> bitstream;
    x264_nal_t* nals = nullptr; int nnal = 0;
    int sz = x264_encoder_encode(enc, &nals, &nnal, &pic_in, &pic_out);
    if (sz > 0) bitstream.insert(bitstream.end(), nals[0].p_payload, nals[0].p_payload + sz);
    // Drain: with keyint 1 the frame is usually emitted immediately, but the
    // encoder may still hold it, exactly as the reference's second mux call.
    while (x264_encoder_delayed_frames(enc)) {
        sz = x264_encoder_encode(enc, &nals, &nnal, nullptr, &pic_out);
        if (sz > 0) bitstream.insert(bitstream.end(), nals[0].p_payload, nals[0].p_payload + sz);
    }
    x264_picture_clean(&pic_in);
    x264_encoder_close(enc);
    if (bitstream.empty()) { spdlog::warn("[ltx] x264 produced no bitstream"); return hwc_u8; }

    // ---- decode it back ----------------------------------------------------
    // H.264 decoding is normative, so openh264 returns the same pixels ffmpeg's
    // decoder would; only the ENCODER had to be libx264 to match the reference.
    ISVCDecoder* dec = nullptr;
    if (WelsCreateDecoder(&dec) != 0 || !dec) return hwc_u8;
    SDecodingParam dp{};
    dp.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_AVC;
    if (dec->Initialize(&dp) != 0) { WelsDestroyDecoder(dec); return hwc_u8; }

    std::uint8_t* planes[3] = {nullptr, nullptr, nullptr};
    SBufferInfo info{};
    std::memset(&info, 0, sizeof(info));
    dec->DecodeFrameNoDelay(bitstream.data(), static_cast<int>(bitstream.size()), planes, &info);

    torch::Tensor out = hwc_u8;
    if (info.iBufferStatus == 1 && planes[0]) {
        const int dw = info.UsrData.sSystemBuffer.iWidth;
        const int dh = info.UsrData.sSystemBuffer.iHeight;
        if (dw == w && dh == h) {
            out = torch::empty({h, w, 3}, torch::TensorOptions().dtype(torch::kUInt8));
            yuv420_to_rgb(planes[0], info.UsrData.sSystemBuffer.iStride[0],
                          planes[1], info.UsrData.sSystemBuffer.iStride[1],
                          planes[2], info.UsrData.sSystemBuffer.iStride[1],
                          w, h, out.data_ptr<std::uint8_t>());
        } else {
            spdlog::warn("[ltx] preprocess decode size {}x{} != {}x{}", dw, dh, w, h);
        }
    } else {
        spdlog::warn("[ltx] preprocess decode produced no frame; guide left pristine");
    }
    dec->Uninitialize();
    WelsDestroyDecoder(dec);
    return out;
#endif
}

}  // namespace foxburrow
