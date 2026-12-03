#pragma once

#include <bit>
#include <cstdint>
#include <type_traits>

#include <alpaka/alpaka.hpp>

// IBM DLFloat16: sign (1), exponent (6, bias 31), fraction (9). Exponent zero
// still encodes normal values except that the all-zero word is unsigned zero.
// The all-one magnitude is the single unsigned NaN/infinity code. There are no
// subnormals. Round-nearest-up means a halfway case increases the magnitude.
namespace sofieblas::dlf16 {

ALPAKA_FN_HOST_ACC inline std::uint32_t toBits(float value) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __float_as_uint(value);
#else
  return std::bit_cast<std::uint32_t>(value);
#endif
}

ALPAKA_FN_HOST_ACC inline float fromBits(std::uint32_t bits) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
  return __uint_as_float(bits);
#else
  return std::bit_cast<float>(bits);
#endif
}

ALPAKA_FN_HOST_ACC inline float decode(std::uint16_t bits) {
  const std::uint16_t magnitude = bits & 0x7fffu;
  if (magnitude == 0)
    return 0.f;
  if (magnitude == 0x7fffu)
    return fromBits(0x7fc00000u);
  const std::uint32_t floatBits =
      (static_cast<std::uint32_t>(bits & 0x8000u) << 16) |
      (static_cast<std::uint32_t>(((bits >> 9) & 0x3fu) + 96u) << 23) |
      (static_cast<std::uint32_t>(bits & 0x01ffu) << 14);
  return fromBits(floatBits);
}

ALPAKA_FN_HOST_ACC inline std::uint16_t encode(float value) {
  const std::uint32_t floatBits = toBits(value);
  const std::uint16_t sign =
      static_cast<std::uint16_t>((floatBits >> 16) & 0x8000u);
  const std::uint32_t magnitude = floatBits & 0x7fffffffu;
  const std::uint32_t floatExponent = magnitude >> 23;
  if (floatExponent == 0xffu)
    return 0x7fffu;

  // The smallest positive code is 0x0001, slightly above 2^-31. Half of that
  // value is exactly representable in binary32 and rounds away from zero.
  if (magnitude < 0x30000000u)
    return magnitude < 0x2f804000u ? 0u
                                    : static_cast<std::uint16_t>(sign | 1u);

  unsigned exponent = floatExponent - 96u;
  // Drop the 14 low fraction bits; the guard bit rounds ties upward.
  unsigned fraction = ((magnitude & 0x007fffffu) + 0x2000u) >> 14;
  if (fraction == 512u) {
    fraction = 0;
    ++exponent;
  }
  if (exponent > 63u)
    return 0x7fffu;
  unsigned code = (exponent << 9) | fraction;
  if (code == 0)
    code = 1; // the all-zero word represents zero, not 2^-31
  if (code >= 0x7fffu)
    return 0x7fffu;
  return static_cast<std::uint16_t>(sign | code);
}

} // namespace sofieblas::dlf16

struct SofieDlf16 {
  std::uint16_t bits = 0;

  ALPAKA_FN_HOST_ACC SofieDlf16() = default;
  ALPAKA_FN_HOST_ACC explicit SofieDlf16(std::uint16_t raw) : bits(raw) {}
  ALPAKA_FN_HOST_ACC explicit SofieDlf16(float value)
      : bits(sofieblas::dlf16::encode(value)) {}
  ALPAKA_FN_HOST_ACC operator float() const {
    return sofieblas::dlf16::decode(bits);
  }
};

static_assert(sizeof(SofieDlf16) == 2);
static_assert(std::is_trivially_copyable_v<SofieDlf16>);
