#!/bin/bash
# 1.2 — Job + Stage are distinct typed hierarchies (not unified base).
# Verify by header file presence + class declarations.
source "$(dirname "$0")/../lib_common.sh"

J="$REPO_ROOT/include/foxburrow/job.hpp"
S="$REPO_ROOT/include/foxburrow/stage.hpp"
require_file "$J"
require_file "$S"

# Job subclasses required by spec
for name in TagJob CaptionJob BgremoveJob UpscaleJob GenerateJob; do
    grep -q "class ${name}\b" "$J" || flunk "Job subclass $name missing from job.hpp"
done

# Stage subclasses required by spec
SD="$REPO_ROOT/src/stage_decomposers.cpp"
require_file "$SD"
for name in SdxlTextEncodeStage SdxlInitLatentStage SdxlDenoiseBaseStage \
            SdxlEsrganStage SdxlVaeEncodeHiresStage SdxlDenoiseHiresStage \
            SdxlVaeDecodeFinalStage ZImageTextEncodeStage ZImageDitSampleStage \
            ZImageVaeDecodeStage Flux2TextEncodeStage Flux2DitSampleStage \
            Flux2VaeDecodeStage; do
    grep -q "${name}" "$SD" || flunk "Stage subclass ${name} not referenced in stage_decomposers.cpp"
done

# Confirm Job and Stage are NOT sharing a common ancestor (separate hierarchies)
if grep -q "class Job.*:.*public Stage\|class Stage.*:.*public Job\|: public Schedulable" "$J" "$S"; then
    flunk "Job and Stage unexpectedly share a unified base class"
fi

pass "Job + Stage distinct hierarchies present with all spec'd subclasses"
