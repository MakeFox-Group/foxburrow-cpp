// lora_structure_check — adapter_structure_error (src/lora_structure.cpp) against the rules it was ported from,
// the bot's FoxLoraUploadValidation (bot git 78bdf4fa, removed by plan 8.5 R2).
//
// Each case's expected answer is what that C# validator answered for the same header, written as a complete
// safetensors file and run through its InspectAsync (2026-12-19): every verdict here is the old rules' own,
// and every message is theirs but the three marked, where the port names the module (or refuses cleanly where
// the old code threw). Each header goes through parse_safetensors_header_text, as the classify call's does.
// The cases after the table are the port's own: a long name is cut, and a key that is only a suffix is no
// module (the old rules made one with an empty name, which no loader could apply).
//
// HOST-ONLY: no CUDA, no files. Exit 0 when every case answers as expected.

#include "foxburrow/lora_structure.hpp"
#include "foxburrow/model_registry.hpp"

#include <cstdio>
#include <optional>
#include <string>

namespace {

struct Case {
    const char* name;
    const char* header;
    std::optional<std::string> expect;
};

const Case kCases[] = {
    {"lora_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.alpha":{"dtype":"F32","shape":[],"data_offsets":[192,196]}})JSON",
     std::nullopt},
    {"lora_rank_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,5],"data_offsets":[64,224]}})JSON",
     "Incompatible LoRA rank in lora_unet_x."},
    {"lora_conv_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8,1,1],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4,1,1],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"lora_conv3_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8,3,3],"data_offsets":[0,576]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4,1,1],"data_offsets":[576,704]}})JSON",
     std::nullopt},
    {"lora_short_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4],"data_offsets":[0,8]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[8,136]}})JSON",
     "Invalid LoRA factor dimensions in lora_unet_x."},
    {"locon_mid_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8,1,1],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4,1,1],"data_offsets":[64,192]},"lora_unet_x.lora_mid.weight":{"dtype":"F16","shape":[4,4,3,3],"data_offsets":[192,480]}})JSON",
     std::nullopt},
    {"locon_mid_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8,1,1],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4,1,1],"data_offsets":[64,192]},"lora_unet_x.lora_mid.weight":{"dtype":"F16","shape":[4,5,3,3],"data_offsets":[192,552]}})JSON",
     "Incompatible LoCon dimensions in lora_unet_x."},
    {"peft_ok",
     R"JSON({"base.x.lora_A.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"base.x.lora_B.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"peft_default_ok",
     R"JSON({"base.x.lora_A.default.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"base.x.lora_B.default.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"diffusers_ok",
     R"JSON({"unet.x.lora_linear_layer.down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"unet.x.lora_linear_layer.up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"dotlora_ok",
     R"JSON({"unet.x.lora.down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"unet.x.lora.up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"underlora_ok",
     R"JSON({"unet.to_q_lora.down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"unet.to_q_lora.up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"lora_down_only_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]}})JSON",
     "Incomplete adapter module: lora_unet_x.lora_up.weight."},
    {"loha_ok",
     R"JSON({"lora_unet_x.hada_w1_a":{"dtype":"F16","shape":[16,4],"data_offsets":[0,128]},"lora_unet_x.hada_w1_b":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.hada_w2_a":{"dtype":"F16","shape":[16,4],"data_offsets":[192,320]},"lora_unet_x.hada_w2_b":{"dtype":"F16","shape":[4,8],"data_offsets":[320,384]}})JSON",
     std::nullopt},
    {"loha_bad",
     R"JSON({"lora_unet_x.hada_w1_a":{"dtype":"F16","shape":[16,4],"data_offsets":[0,128]},"lora_unet_x.hada_w1_b":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.hada_w2_a":{"dtype":"F16","shape":[17,4],"data_offsets":[192,328]},"lora_unet_x.hada_w2_b":{"dtype":"F16","shape":[4,8],"data_offsets":[328,392]}})JSON",
     "Incompatible LoHa output dimensions in lora_unet_x."},
    {"loha_tucker_ok",
     R"JSON({"lora_unet_x.hada_w1_a":{"dtype":"F16","shape":[4,16],"data_offsets":[0,128]},"lora_unet_x.hada_w1_b":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.hada_t1":{"dtype":"F16","shape":[4,4,3,3],"data_offsets":[192,480]},"lora_unet_x.hada_w2_a":{"dtype":"F16","shape":[4,16],"data_offsets":[480,608]},"lora_unet_x.hada_w2_b":{"dtype":"F16","shape":[4,8],"data_offsets":[608,672]},"lora_unet_x.hada_t2":{"dtype":"F16","shape":[4,4,3,3],"data_offsets":[672,960]}})JSON",
     std::nullopt},
    {"loha_tucker_bad",
     R"JSON({"lora_unet_x.hada_w1_a":{"dtype":"F16","shape":[4,16],"data_offsets":[0,128]},"lora_unet_x.hada_w1_b":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.hada_t1":{"dtype":"F16","shape":[4,4,3,3],"data_offsets":[192,480]},"lora_unet_x.hada_w2_a":{"dtype":"F16","shape":[4,16],"data_offsets":[480,608]},"lora_unet_x.hada_w2_b":{"dtype":"F16","shape":[4,8],"data_offsets":[608,672]},"lora_unet_x.hada_t2":{"dtype":"F16","shape":[4,5,3,3],"data_offsets":[672,1032]}})JSON",
     "Incompatible LoHa core dimensions in lora_unet_x."},
    {"loha_tucker_half_bad",
     R"JSON({"lora_unet_x.hada_w1_a":{"dtype":"F16","shape":[4,16],"data_offsets":[0,128]},"lora_unet_x.hada_w1_b":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.hada_t1":{"dtype":"F16","shape":[4,4,3,3],"data_offsets":[192,480]},"lora_unet_x.hada_w2_a":{"dtype":"F16","shape":[16,4],"data_offsets":[480,608]},"lora_unet_x.hada_w2_b":{"dtype":"F16","shape":[4,8],"data_offsets":[608,672]}})JSON",
     "Incomplete adapter module: lora_unet_x.hada_t2."},
    {"lokr_ok",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2":{"dtype":"F16","shape":[8,4],"data_offsets":[8,72]}})JSON",
     std::nullopt},
    {"lokr_conv_ok",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2":{"dtype":"F16","shape":[8,4,3,3],"data_offsets":[8,584]}})JSON",
     std::nullopt},
    {"lokr_factored_ok",
     R"JSON({"lora_unet_x.lokr_w1_a":{"dtype":"F16","shape":[2,1],"data_offsets":[0,4]},"lora_unet_x.lokr_w1_b":{"dtype":"F16","shape":[1,2],"data_offsets":[4,8]},"lora_unet_x.lokr_w2_a":{"dtype":"F16","shape":[8,2],"data_offsets":[8,40]},"lora_unet_x.lokr_w2_b":{"dtype":"F16","shape":[2,4],"data_offsets":[40,56]}})JSON",
     std::nullopt},
    {"lokr_tucker_ok",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2_a":{"dtype":"F16","shape":[2,8],"data_offsets":[8,40]},"lora_unet_x.lokr_w2_b":{"dtype":"F16","shape":[2,4],"data_offsets":[40,56]},"lora_unet_x.lokr_t2":{"dtype":"F16","shape":[2,2,3,3],"data_offsets":[56,128]}})JSON",
     std::nullopt},
    {"lokr_tucker_bad",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2_a":{"dtype":"F16","shape":[2,8],"data_offsets":[8,40]},"lora_unet_x.lokr_w2_b":{"dtype":"F16","shape":[2,4],"data_offsets":[40,56]},"lora_unet_x.lokr_t2":{"dtype":"F16","shape":[3,2,3,3],"data_offsets":[56,164]}})JSON",
     "Incompatible convolution factors in lora_unet_x."},
    {"lokr_t1_bad",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2":{"dtype":"F16","shape":[8,4],"data_offsets":[8,72]},"lora_unet_x.lokr_t1":{"dtype":"F16","shape":[2,2,3,3],"data_offsets":[72,144]}})JSON",
     "Unsupported LoKr layout in lora_unet_x."},
    {"lokr_w2_3d_bad",
     R"JSON({"lora_unet_x.lokr_w1":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]},"lora_unet_x.lokr_w2":{"dtype":"F16","shape":[8,4,3],"data_offsets":[8,200]}})JSON",
     "Unsupported LoKr layout in lora_unet_x."},
    {"lokr_factor_bad",
     R"JSON({"lora_unet_x.lokr_w1_a":{"dtype":"F16","shape":[2,1],"data_offsets":[0,4]},"lora_unet_x.lokr_w1_b":{"dtype":"F16","shape":[3,2],"data_offsets":[4,16]},"lora_unet_x.lokr_w2":{"dtype":"F16","shape":[8,4],"data_offsets":[16,80]}})JSON",
     "Incompatible adapter factor dimensions in lora_unet_x."},
    {"glora_modern_ok",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[8,4],"data_offsets":[0,64]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[64,128]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[128,256]},"lora_unet_x.b2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[256,320]}})JSON",
     std::nullopt},
    {"glora_old_ok",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[8,4],"data_offsets":[64,128]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[128,192]},"lora_unet_x.b2.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[192,320]}})JSON",
     std::nullopt},
    {"glora_conv_ok",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[8,4,1,1],"data_offsets":[0,64]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[4,8,1,1],"data_offsets":[64,128]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[16,4,1,1],"data_offsets":[128,256]},"lora_unet_x.b2.weight":{"dtype":"F16","shape":[4,8,1,1],"data_offsets":[256,320]}})JSON",
     std::nullopt},
    {"glora_bad",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[8,4],"data_offsets":[0,64]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[64,128]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[128,256]},"lora_unet_x.b2.weight":{"dtype":"F16","shape":[5,8],"data_offsets":[256,336]}})JSON",
     "Incompatible GLoRA factors in lora_unet_x."},
    {"glora_missing_bad",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[8,4],"data_offsets":[0,64]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[64,128]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[128,256]}})JSON",
     "Incomplete adapter module: lora_unet_x.b2.weight."},
    {"glora_flat_bad",
     R"JSON({"lora_unet_x.a1.weight":{"dtype":"F16","shape":[8],"data_offsets":[0,16]},"lora_unet_x.a2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[16,80]},"lora_unet_x.b1.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[80,208]},"lora_unet_x.b2.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[208,272]}})JSON",
     "Invalid GLoRA factor in lora_unet_x."},   // the old message named no module
    {"oft_ok",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[4,4,4],"data_offsets":[0,128]}})JSON",
     std::nullopt},
    {"oft_diag_ok",
     R"JSON({"lora_unet_x.oft_diag":{"dtype":"F16","shape":[4,4,4],"data_offsets":[0,128]}})JSON",
     std::nullopt},
    {"oft_bad",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[4,4,5],"data_offsets":[0,160]}})JSON",
     "Invalid OFT block dimensions in lora_unet_x."},
    {"oft_diag4_bad",
     R"JSON({"lora_unet_x.oft_diag":{"dtype":"F16","shape":[2,4,4,4],"data_offsets":[0,256]}})JSON",
     "Invalid OFT block dimensions in lora_unet_x."},
    {"boft_ok",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[2,4,4,4],"data_offsets":[0,256]}})JSON",
     std::nullopt},
    {"boft_odd_bad",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[2,4,3,3],"data_offsets":[0,144]}})JSON",
     "Invalid BOFT layout in lora_unet_x."},
    {"boft_partition_bad",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[3,2,4,4],"data_offsets":[0,192]}})JSON",
     "Invalid BOFT partition in lora_unet_x."},
    {"boft_depth_bad",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[31,1,2,2],"data_offsets":[0,248]}})JSON",
     "Invalid BOFT layout in lora_unet_x."},
    {"oft_rescale_ok",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[4,4,4],"data_offsets":[0,128]},"lora_unet_x.rescale":{"dtype":"F16","shape":[16,1],"data_offsets":[128,160]}})JSON",
     std::nullopt},
    {"oft_rescale_bad",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[4,4,4],"data_offsets":[0,128]},"lora_unet_x.rescale":{"dtype":"F16","shape":[15],"data_offsets":[128,158]}})JSON",
     "Invalid OFT rescale in lora_unet_x."},
    {"diff_ok",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[16,8],"data_offsets":[0,256]}})JSON",
     std::nullopt},
    {"diff_b_ok",
     R"JSON({"lora_unet_x.diff_b":{"dtype":"F16","shape":[16],"data_offsets":[0,32]}})JSON",
     std::nullopt},
    {"diff_both_ok",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[16,8],"data_offsets":[0,256]},"lora_unet_x.diff_b":{"dtype":"F16","shape":[16],"data_offsets":[256,288]}})JSON",
     std::nullopt},
    {"diff_scalar_ok",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[],"data_offsets":[0,2]}})JSON",
     std::nullopt},
    {"diff_scalar_dora_bad",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[],"data_offsets":[0,2]},"lora_unet_x.dora_scale":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}})JSON",
     "Invalid adapter dimensions in lora_unet_x."},   // the old code threw IndexOutOfRangeException reading the magnitude's dimension
    {"weight_scalar_ok",
     R"JSON({"lora_unet_x.weight":{"dtype":"F16","shape":[],"data_offsets":[0,2]}})JSON",
     std::nullopt},
    {"norm_scalar_ok",
     R"JSON({"lora_unet_x.w_norm":{"dtype":"F16","shape":[],"data_offsets":[0,2]}})JSON",
     std::nullopt},
    {"ia3_ok",
     R"JSON({"unet.x.weight":{"dtype":"F16","shape":[16],"data_offsets":[0,32]},"unet.x.on_input":{"dtype":"BOOL","shape":[],"data_offsets":[32,33]}})JSON",
     std::nullopt},
    {"standalone_weight_bad",
     R"JSON({"model.layer.weight":{"dtype":"F16","shape":[16,8],"data_offsets":[0,256]}})JSON",
     "Standalone model weights are not a LoRA adapter: model.layer.weight."},   // the old message named no tensor
    {"kohya_weight_ok",
     R"JSON({"lora_unet_x.weight":{"dtype":"F16","shape":[16,8],"data_offsets":[0,256]}})JSON",
     std::nullopt},
    {"norm_ok",
     R"JSON({"lora_unet_x.w_norm":{"dtype":"F16","shape":[16],"data_offsets":[0,32]},"lora_unet_x.b_norm":{"dtype":"F16","shape":[16],"data_offsets":[32,64]}})JSON",
     std::nullopt},
    {"norm_bad",
     R"JSON({"lora_unet_x.w_norm":{"dtype":"F16","shape":[16],"data_offsets":[0,32]},"lora_unet_x.b_norm":{"dtype":"F16","shape":[15],"data_offsets":[32,62]}})JSON",
     "Invalid norm dimensions in lora_unet_x."},
    {"bnorm_only_ok",
     R"JSON({"lora_unet_x.b_norm":{"dtype":"F16","shape":[16],"data_offsets":[0,32]}})JSON",
     std::nullopt},
    {"dora_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.dora_scale":{"dtype":"F16","shape":[16,1],"data_offsets":[192,224]}})JSON",
     std::nullopt},
    {"dora_in_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.dora_scale":{"dtype":"F16","shape":[1,8],"data_offsets":[192,208]}})JSON",
     std::nullopt},
    {"dora_peft_ok",
     R"JSON({"base.x.lora_A.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"base.x.lora_B.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"base.x.lora_magnitude_vector.weight":{"dtype":"F16","shape":[16],"data_offsets":[192,224]}})JSON",
     std::nullopt},
    {"dora_peft_bare_ok",
     R"JSON({"base.x.lora_A.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"base.x.lora_B.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"base.x.lora_magnitude_vector":{"dtype":"F16","shape":[16],"data_offsets":[192,224]}})JSON",
     std::nullopt},
    {"dora_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.dora_scale":{"dtype":"F16","shape":[7],"data_offsets":[192,206]}})JSON",
     "DoRA magnitude does not fit the adapter in lora_unet_x."},
    {"dora_oft_ok",
     R"JSON({"lora_unet_x.oft_blocks":{"dtype":"F16","shape":[4,4,4],"data_offsets":[0,128]},"lora_unet_x.dora_scale":{"dtype":"F16","shape":[16],"data_offsets":[128,160]}})JSON",
     std::nullopt},
    {"alpha_multi_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.alpha":{"dtype":"F32","shape":[2],"data_offsets":[192,200]}})JSON",
     "Adapter scalar has multiple values: lora_unet_x.alpha."},
    {"alpha_int_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.alpha":{"dtype":"I64","shape":[],"data_offsets":[192,200]}})JSON",
     std::nullopt},
    {"scalar_key_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.scalar":{"dtype":"F32","shape":[],"data_offsets":[192,196]}})JSON",
     std::nullopt},
    {"int_weight_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"I32","shape":[4,8],"data_offsets":[0,128]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[128,256]}})JSON",
     "Adapter weights must be floating point: lora_unet_x.lora_down.weight."},
    {"u8_weight_bad",
     R"JSON({"lora_unet_x.diff":{"dtype":"U8","shape":[16,8],"data_offsets":[0,128]}})JSON",
     "Adapter weights must be floating point: lora_unet_x.diff."},
    {"bf16_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"BF16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"BF16","shape":[16,4],"data_offsets":[64,192]}})JSON",
     std::nullopt},
    {"f8_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F8_E4M3","shape":[4,8],"data_offsets":[0,32]},"lora_unet_x.lora_up.weight":{"dtype":"F8_E5M2","shape":[16,4],"data_offsets":[32,96]}})JSON",
     std::nullopt},
    {"f64_ok",
     R"JSON({"lora_unet_x.diff":{"dtype":"F64","shape":[16,8],"data_offsets":[0,1024]}})JSON",
     std::nullopt},
    {"ambiguous_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.diff":{"dtype":"F16","shape":[16,8],"data_offsets":[192,448]}})JSON",
     "Unrecognized, ambiguous or incomplete adapter module: lora_unet_x."},
    {"two_spellings_bad",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_unet_x.lora_A.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[192,256]},"lora_unet_x.lora_B.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[256,384]}})JSON",
     "Unrecognized, ambiguous or incomplete adapter module: lora_unet_x."},
    {"unsupported_key_bad",
     R"JSON({"foo.bar":{"dtype":"F16","shape":[16],"data_offsets":[0,32]}})JSON",
     "Unsupported adapter tensor: foo.bar."},
    {"dims5_bad",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[1,1,1,1,2],"data_offsets":[0,4]}})JSON",
     "Invalid adapter dimensions in lora_unet_x."},
    {"zero_dim_bad",
     R"JSON({"lora_unet_x.diff":{"dtype":"F16","shape":[0,8],"data_offsets":[0,0]}})JSON",
     "Invalid adapter dimensions in lora_unet_x."},
    {"alpha_only_bad",
     R"JSON({"lora_unet_x.alpha":{"dtype":"F32","shape":[],"data_offsets":[0,4]}})JSON",
     "Unrecognized, ambiguous or incomplete adapter module: lora_unet_x."},
    {"rescale_only_bad",
     R"JSON({"lora_unet_x.rescale":{"dtype":"F16","shape":[16],"data_offsets":[0,32]}})JSON",
     "Unrecognized, ambiguous or incomplete adapter module: lora_unet_x."},
    {"multi_module_ok",
     R"JSON({"lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[4,8],"data_offsets":[0,64]},"lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[16,4],"data_offsets":[64,192]},"lora_te_y.lora_down.weight":{"dtype":"F16","shape":[2,32],"data_offsets":[192,320]},"lora_te_y.lora_up.weight":{"dtype":"F16","shape":[32,2],"data_offsets":[320,448]},"lora_te_y.alpha":{"dtype":"F16","shape":[],"data_offsets":[448,450]}})JSON",
     std::nullopt},
};

int failures = 0;

void check(const std::string& name, const std::string& header, const std::optional<std::string>& expect) {
    std::optional<std::string> got;
    try {
        got = foxburrow::adapter_structure_error(foxburrow::parse_safetensors_header_text(header));
    } catch (const std::exception& e) {
        got = std::string("(threw) ") + e.what();
    }
    if (got == expect) return;
    ++failures;
    std::printf("FAIL %s: expected %s, got %s\n", name.c_str(), expect ? expect->c_str() : "(fits)",
                got ? got->c_str() : "(fits)");
}

}  // namespace

int main() {
    int cases = 0;
    for (const auto& c : kCases) {
        check(c.name, c.header, c.expect);
        ++cases;
    }

    // A name is quoted cut at 200 bytes (a header key is bounded only by the request body): the answer for a
    // megabyte-long unsupported key stays short, and a cut never splits a UTF-8 character.
    {
        const std::string key(1 << 20, 'k');
        const auto got = foxburrow::adapter_structure_error(foxburrow::parse_safetensors_header_text(
            "{\"" + key + "\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}"));
        ++cases;
        if (!got || *got != "Unsupported adapter tensor: " + std::string(200, 'k') + "....") {
            ++failures;
            std::printf("FAIL long_key: got %zu bytes\n", got ? got->size() : 0);
        }
        std::string wide;
        // 151 é (two bytes each), then "x": bytes 0..199 are 100 whole é and byte 200 begins the 101st, so the
        // cut is at 200 and shows all 100 (a cut that dropped a whole character would show 99).
        for (int i = 0; i < 151; ++i) wide += "\xc3\xa9";
        const auto cut = foxburrow::adapter_structure_error(foxburrow::parse_safetensors_header_text(
            "{\"" + wide + "x\":{\"dtype\":\"F16\",\"shape\":[1],\"data_offsets\":[0,2]}}"));
        ++cases;
        std::string shown;
        for (int i = 0; i < 100; ++i) shown += "\xc3\xa9";
        if (!cut || *cut != "Unsupported adapter tensor: " + shown + "....") {
            ++failures;
            std::printf("FAIL utf8_cut: got %s\n", cut ? cut->c_str() : "(fits)");
        }
    }
    // A key that is only a suffix names no module.
    check("bare_suffix", R"JSON({".diff":{"dtype":"F16","shape":[16,8],"data_offsets":[0,256]}})JSON",
          std::string("Unsupported adapter tensor: .diff."));
    ++cases;

    std::printf("lora_structure_check: %d cases, %d failed\n", cases, failures);
    return failures ? 1 : 0;
}
