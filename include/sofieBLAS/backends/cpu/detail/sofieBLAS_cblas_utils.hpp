#pragma once

// Helpers behind the CPU backends' public API: the fp8 / bf16 / fp16 element
// types and conversions, the transpose and leading-dimension checks, and the
// epilogues. The GEMMs built on them are in sofieBLAS_cblas_impl.hpp.

#ifdef ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED

#include "sofieBLAS/core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

// The element types of the fp8 and fp16 GEMMs on the CPU: the raw bits of an
// OCP FP8 E4M3 or E5M2 number, of a bfloat16 number and of an IEEE binary16
// number, with the size and layout of the GPU types, so a buffer can be passed
// to either backend.
struct SofieFp8E4M3 {
  uint8_t bits;
};
struct SofieFp8E5M2 {
  uint8_t bits;
};
struct SofieBf16 {
  uint16_t bits;
};
struct SofieFp16 {
  uint16_t bits;
};

namespace sofieblas::cpu {

inline CBLAS_TRANSPOSE charToTranspose(char trans) {
  switch (trans) {
  case 'N':
  case 'n':
    return CblasNoTrans;
  case 'T':
  case 't':
    return CblasTrans;
  case 'C':
  case 'c':
    return CblasConjTrans;
  default:
    throw std::invalid_argument("Invalid transpose character.");
  }
}

// exact conversions between the fp8 / bf16 bits and float
inline float fp8E4M3ToFloat(SofieFp8E4M3 encoded) {
  const unsigned signBit = encoded.bits >> 7,
                 exponentBits = (encoded.bits >> 3) & 0xFu,
                 mantissaBits = encoded.bits & 0x7u;
  float value;
  if (exponentBits == 0xFu && mantissaBits == 0x7u)
    value = std::numeric_limits<float>::quiet_NaN();
  else if (exponentBits == 0)
    value = std::ldexp(static_cast<float>(mantissaBits), -9);
  else
    value = std::ldexp(static_cast<float>(8u + mantissaBits),
                       static_cast<int>(exponentBits) - 10);
  return signBit ? -value : value;
}

// round to nearest even, saturated to +-448, NaN kept
inline SofieFp8E4M3 floatToFp8E4M3(float value) {
  const uint8_t signBit = std::signbit(value) ? 0x80u : 0u;
  if (std::isnan(value))
    return SofieFp8E4M3{static_cast<uint8_t>(signBit | 0x7Fu)};
  float magnitude = std::min(std::fabs(value), 448.f);
  if (magnitude < 0.015625f) { // below 2^-6: subnormal, steps of 2^-9
    // 8 steps of 2^-9 is the smallest normal number, whose bits are 0x08
    const auto quantized =
        static_cast<uint8_t>(std::nearbyint(std::ldexp(magnitude, 9)));
    return SofieFp8E4M3{static_cast<uint8_t>(signBit | quantized)};
  }
  int exponent = std::ilogb(magnitude); // a = 1.f * 2^e, e in [-6, 8]
  auto quantized = static_cast<unsigned>(
      std::nearbyint(std::ldexp(magnitude, 3 - exponent)));
  if (quantized == 16u) { // rounded up to the next power of two
    quantized = 8u;
    ++exponent;
  }
  return SofieFp8E4M3{
      static_cast<uint8_t>(signBit | ((exponent + 7) << 3) | (quantized - 8u))};
}

inline float fp8E5M2ToFloat(SofieFp8E5M2 encoded) {
  const unsigned signBit = encoded.bits >> 7,
                 exponentBits = (encoded.bits >> 2) & 0x1Fu,
                 mantissaBits = encoded.bits & 0x3u;
  float value;
  if (exponentBits == 0x1Fu)
    value = mantissaBits ? std::numeric_limits<float>::quiet_NaN()
                         : std::numeric_limits<float>::infinity();
  else if (exponentBits == 0)
    value = std::ldexp(static_cast<float>(mantissaBits), -16);
  else
    value = std::ldexp(static_cast<float>(4u + mantissaBits),
                       static_cast<int>(exponentBits) - 17);
  return signBit ? -value : value;
}

// round to nearest even, saturated to +-57344, NaN kept
inline SofieFp8E5M2 floatToFp8E5M2(float value) {
  const uint8_t signBit = std::signbit(value) ? 0x80u : 0u;
  if (std::isnan(value))
    return SofieFp8E5M2{static_cast<uint8_t>(signBit | 0x7Fu)};
  const float magnitude = std::min(std::fabs(value), 57344.f);
  if (magnitude < 0.00006103515625f) { // below 2^-14: steps of 2^-16
    const auto quantized =
        static_cast<uint8_t>(std::nearbyint(std::ldexp(magnitude, 16)));
    return SofieFp8E5M2{static_cast<uint8_t>(signBit | quantized)};
  }
  int exponent = std::ilogb(magnitude);
  auto quantized = static_cast<unsigned>(
      std::nearbyint(std::ldexp(magnitude, 2 - exponent)));
  if (quantized == 8u) {
    quantized = 4u;
    ++exponent;
  }
  return SofieFp8E5M2{
      static_cast<uint8_t>(signBit | ((exponent + 15) << 2) | (quantized - 4u))};
}

inline float fp8ToFloat(SofieFp8E4M3 encoded) { return fp8E4M3ToFloat(encoded); }
inline float fp8ToFloat(SofieFp8E5M2 encoded) { return fp8E5M2ToFloat(encoded); }

inline float bf16ToFloat(SofieBf16 encoded) {
  const uint32_t bits = static_cast<uint32_t>(encoded.bits) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

// exact conversion of the binary16 bits to float
inline float fp16ToFloat(SofieFp16 encoded) {
  const unsigned signBit = encoded.bits >> 15,
                 exponentBits = (encoded.bits >> 10) & 0x1Fu,
                 mantissaBits = encoded.bits & 0x3FFu;
  float value;
  if (exponentBits == 0x1Fu)
    value = mantissaBits ? std::numeric_limits<float>::quiet_NaN()
                         : std::numeric_limits<float>::infinity();
  else if (exponentBits == 0) // zero and subnormals: steps of 2^-24
    value = std::ldexp(static_cast<float>(mantissaBits), -24);
  else
    value = std::ldexp(static_cast<float>(1024u + mantissaBits),
                       static_cast<int>(exponentBits) - 25);
  return signBit ? -value : value;
}

// round to nearest even; a magnitude of 65520 or more (the midpoint to the
// next power of two above the largest number, 65504) becomes infinity, NaN
// stays NaN
inline SofieFp16 floatToFp16(float value) {
  const uint16_t signBit = std::signbit(value) ? 0x8000u : 0u;
  if (std::isnan(value))
    return SofieFp16{static_cast<uint16_t>(signBit | 0x7E00u)};
  const float magnitude = std::fabs(value);
  if (magnitude >= 65520.f)
    return SofieFp16{static_cast<uint16_t>(signBit | 0x7C00u)};
  if (magnitude < 0.00006103515625f) { // below 2^-14: subnormal, steps of 2^-24
    // 1024 steps of 2^-24 is the smallest normal number, whose bits are 0x0400
    const auto quantized =
        static_cast<uint16_t>(std::nearbyint(std::ldexp(magnitude, 24)));
    return SofieFp16{static_cast<uint16_t>(signBit | quantized)};
  }
  int exponent = std::ilogb(magnitude); // a = 1.f * 2^e, e in [-14, 15]
  auto quantized = static_cast<unsigned>(
      std::nearbyint(std::ldexp(magnitude, 10 - exponent)));
  if (quantized == 2048u) { // rounded up to the next power of two
    quantized = 1024u;
    ++exponent;
  }
  return SofieFp16{static_cast<uint16_t>(signBit | ((exponent + 15) << 10) |
                                         (quantized - 1024u))};
}

inline void checkLeadingDims(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, unsigned int lda,
                             unsigned int ldb) {
  unsigned int rowsA = (transa == 'N' || transa == 'n') ? m : k;
  unsigned int rowsB = (transb == 'N' || transb == 'n') ? k : n;
  if (lda < rowsA || ldb < rowsB)
    throw std::invalid_argument(
        "sofieBLAS: leading dimension smaller than the number of rows of "
        "the matrix.");
}

// GELU, tanh approximation: the definition of the GPU epilogues, so every
// backend computes the same function
inline float geluTanh(float value) {
  constexpr float kSqrt2_OverPi = 0.7978845608028654f;
  constexpr float kCubic = 0.044715f;
  return 0.5f * value *
         (1.0f +
          std::tanh(kSqrt2_OverPi * (value + kCubic * value * value * value)));
}

// the epilogue of the quantized GEMMs on one value of row i
inline float applyEpilogue(float value, float biasVal, Epilogue epilogue) {
  if (epilogue == Epilogue::Bias || epilogue == Epilogue::ReluBias ||
      epilogue == Epilogue::GeluBias)
    value += biasVal;
  if (epilogue == Epilogue::ReluBias || epilogue == Epilogue::Relu)
    value = value > 0.0f ? value : 0.0f;
  else if (epilogue == Epilogue::GeluBias || epilogue == Epilogue::Gelu)
    value = geluTanh(value);
  return value;
}

inline bool epilogueUsesBias(Epilogue epilogue) {
  return epilogue == Epilogue::Bias || epilogue == Epilogue::ReluBias ||
         epilogue == Epilogue::GeluBias;
}

} // namespace sofieblas::cpu

#endif // ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED
