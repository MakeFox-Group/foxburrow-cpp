#pragma once

#include "foxburrow/host_block_source.hpp"
#include "foxburrow/content_digest.hpp"
#include "foxburrow/unet.hpp"
#include "foxburrow/runtime_tuning.hpp"

namespace foxburrow {

std::shared_ptr<const HostBlockManifest> describe_sdxl_unet_host_blocks(
    const FileContentIdentity& source, c10::ScalarType dtype, const SdxlTuning& tuning);
SDXLUNet make_sdxl_unet_shape(const HostBlockManifest& manifest, c10::ScalarType dtype,
                            const SdxlTuning& tuning);

// The provider belongs to this attempt, never to a cached UNet shell. The
// scoped binding supplies a cold materialisation without retaining the source
// after the stage releases its prepared ownership.
class SdxlHostBlockScope {
public:
    explicit SdxlHostBlockScope(std::shared_ptr<HostBlockSource> source);
    ~SdxlHostBlockScope();
    static std::shared_ptr<HostBlockSource> current();
private:
    std::shared_ptr<HostBlockSource> previous_;
};

} // namespace foxburrow
