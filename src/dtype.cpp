#include "foxburrow/dtype.hpp"

#include <stdexcept>
#include <string>

namespace foxburrow {

c10::ScalarType safetensors_dtype_to_torch(std::string_view dtype) {
    if (dtype == "F64")    return c10::kDouble;
    if (dtype == "F32")    return c10::kFloat;
    if (dtype == "F16")    return c10::kHalf;
    if (dtype == "BF16")   return c10::kBFloat16;
    if (dtype == "F8_E4M3") return c10::ScalarType::Float8_e4m3fn;
    if (dtype == "F8_E5M2") return c10::ScalarType::Float8_e5m2;
    if (dtype == "I64")    return c10::kLong;
    if (dtype == "I32")    return c10::kInt;
    if (dtype == "I16")    return c10::kShort;
    if (dtype == "I8")     return c10::kChar;
    if (dtype == "U8")     return c10::kByte;
    if (dtype == "BOOL")   return c10::kBool;
    throw std::invalid_argument("Unknown safetensors dtype: " + std::string(dtype));
}

std::size_t safetensors_dtype_size(std::string_view dtype) {
    if (dtype == "F64" || dtype == "I64") return 8;
    if (dtype == "F32" || dtype == "I32") return 4;
    if (dtype == "F16" || dtype == "BF16" || dtype == "I16") return 2;
    if (dtype == "F8_E4M3" || dtype == "F8_E5M2" ||
        dtype == "I8" || dtype == "U8" || dtype == "BOOL") return 1;
    throw std::invalid_argument("Unknown safetensors dtype: " + std::string(dtype));
}

}  // namespace foxburrow
