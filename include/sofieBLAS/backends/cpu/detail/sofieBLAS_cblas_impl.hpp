#pragma once

// The GEMMs behind the CPU backends' public API: the reference and MKL int8
// GEMMs, the int8-output GEMM and the fp8, fp16 and bf16 GEMMs, built on the
// helpers in sofieBLAS_cblas_utils.hpp. Included by sofieBLAS_cblas_common.hpp
// after the vendor CBLAS header.

#ifdef ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED

#include "sofieBLAS/backends/cpu/detail/sofieBLAS_cblas_utils.hpp"
#include "sofieBLAS/core.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace sofieblas::cpu {

inline void executeInt8Matmul(char transa, char transb, unsigned int m,
                              unsigned int n, unsigned int k, const int8_t *A,
                              const int8_t *B, int32_t *C) {
  bool transposeA = (transa == 'T' || transa == 't');
  bool transposeB = (transb == 'T' || transb == 't');
  int lda = transposeA ? static_cast<int>(k) : static_cast<int>(m);
  int ldb = transposeB ? static_cast<int>(n) : static_cast<int>(k);
  auto elementAt = [](const int8_t *matrix, int row, int col,
                      int leadingDimension) -> int32_t {
    return matrix[col * leadingDimension + row];
  };
  for (unsigned int j = 0; j < n; ++j) {
    for (unsigned int i = 0; i < m; ++i) {
      int32_t dotProduct = 0;
      for (unsigned int p = 0; p < k; ++p) {
        int32_t valueA =
            transposeA
                ? elementAt(A, static_cast<int>(p), static_cast<int>(i), lda)
                : elementAt(A, static_cast<int>(i), static_cast<int>(p), lda);
        int32_t valueB =
            transposeB
                ? elementAt(B, static_cast<int>(j), static_cast<int>(p), ldb)
                : elementAt(B, static_cast<int>(p), static_cast<int>(j), ldb);
        dotProduct += valueA * valueB;
      }
      C[j * m + i] = dotProduct;
    }
  }
}

#if defined(SOFIEBLAS_USE_MKL)
inline void executeInt8MatmulMKL(char transa, char transb, unsigned int m,
                                 unsigned int n, unsigned int k,
                                 const int8_t *A, const int8_t *B, int32_t *C) {
  bool transposeA = (transa == 'T' || transa == 't');
  bool transposeB = (transb == 'T' || transb == 't');
  int lda = transposeA ? static_cast<int>(k) : static_cast<int>(m);
  int ldb = transposeB ? static_cast<int>(n) : static_cast<int>(k);
  int ldc = static_cast<int>(m);

  // B is stored as k*n contiguous int8 elements regardless of transb (the
  // transpose flag only changes how those elements are interpreted).
  std::vector<uint8_t> unsignedB(static_cast<std::size_t>(k) *
                                 static_cast<std::size_t>(n));
  for (std::size_t i = 0; i < unsignedB.size(); ++i)
    unsignedB[i] = static_cast<uint8_t>(B[i]) ^ 0x80u;

  const float alpha = 1.0f, beta = 0.0f;
  const MKL_INT8 offsetA = 0, offsetB = -128;
  const MKL_INT32 offsetC = 0;
  cblas_gemm_s8u8s32(CblasColMajor, transposeA ? CblasTrans : CblasNoTrans,
                     transposeB ? CblasTrans : CblasNoTrans, CblasFixOffset,
                     static_cast<MKL_INT>(m), static_cast<MKL_INT>(n),
                     static_cast<MKL_INT>(k), alpha, A, lda, offsetA,
                     unsignedB.data(), ldb, offsetB, beta, C, ldc, &offsetC);
}
#endif

inline void dispatchInt8Matmul(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, const int8_t *A,
                               const int8_t *B, int32_t *C) {
#if defined(SOFIEBLAS_USE_MKL)
  executeInt8MatmulMKL(transa, transb, m, n, k, A, B, C);
#else
  executeInt8Matmul(transa, transb, m, n, k, A, B, C);
#endif
}

// int8 C: float(acc) * alpha (alpha[i] when alphaIsVector), + bias[i], the
// epilogue, round half to even, saturate to [-128, 127]
inline void executeInt8Out(char transa, char transb, unsigned int m,
                           unsigned int n, unsigned int k, const float *alpha,
                           bool alphaIsVector, const int8_t *A, const int8_t *B,
                           const float *bias, int8_t *C, Epilogue epilogue,
                           float beta = 0.0f, const int8_t *inputC = nullptr) {
  if (epilogueUsesBias(epilogue) && !bias)
    throw std::invalid_argument("sofieBLAS: bias epilogue without a bias.");
  std::vector<int32_t> accumulators(static_cast<std::size_t>(m) * n);
  dispatchInt8Matmul(transa, transb, m, n, k, A, B, accumulators.data());
  for (unsigned int j = 0; j < n; ++j)
    for (unsigned int i = 0; i < m; ++i) {
      const std::size_t flatIdx = static_cast<std::size_t>(j) * m + i;
      float scaled = static_cast<float>(accumulators[flatIdx]) *
                     (alphaIsVector ? alpha[i] : *alpha);
      // beta * C before the bias; C is read before this element is written
      if (beta != 0.0f)
        scaled += beta * static_cast<float>((inputC ? inputC : C)[flatIdx]);
      float value = applyEpilogue(scaled, bias ? bias[i] : 0.0f, epilogue);
      value = std::nearbyint(value);
      value = std::min(127.0f, std::max(-128.0f, value));
      C[flatIdx] = static_cast<int8_t>(value);
    }
}

// float C of the fp8 GEMMs: decode A and B, multiply in float with alpha *
// scaleA * scaleB, then add the bias and apply the epilogue
inline void executeFp8(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, const SofieFp8E4M3 *A,
                       const float *scaleA, const SofieFp8E4M3 *B,
                       const float *scaleB, const SofieBf16 *bias, float *C,
                       Epilogue epilogue) {
  if (epilogueUsesBias(epilogue) && !bias)
    throw std::invalid_argument("sofieBLAS: bias epilogue without a bias.");
  const std::size_t sizeA = static_cast<std::size_t>(m) * k;
  const std::size_t sizeB = static_cast<std::size_t>(k) * n;
  std::vector<float> floatA(sizeA), floatB(sizeB);
  for (std::size_t i = 0; i < sizeA; ++i)
    floatA[i] = fp8E4M3ToFloat(A[i]);
  for (std::size_t i = 0; i < sizeB; ++i)
    floatB[i] = fp8E4M3ToFloat(B[i]);
  const int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                                   : static_cast<int>(k);
  const int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                                   : static_cast<int>(n);
  const float scale = alpha * *scaleA * *scaleB;
  cblas_sgemm(CblasColMajor, charToTranspose(transa), charToTranspose(transb),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              scale, floatA.data(), lda, floatB.data(), ldb, 0.0f, C,
              static_cast<int>(m));
  if (epilogue == Epilogue::Default)
    return;
  for (unsigned int j = 0; j < n; ++j)
    for (unsigned int i = 0; i < m; ++i) {
      float &value = C[static_cast<std::size_t>(j) * m + i];
      value =
          applyEpilogue(value, bias ? bf16ToFloat(bias[i]) : 0.0f, epilogue);
    }
}

// The body executeFp16 and executeBf16 share, with a float C (T16 is SofieFp16
// or SofieBf16): decode A and B, then C = epilogue(alpha * op(A) * op(B) +
// beta * C + bias) with the sum, the scale and the epilogue in float. C holds
// the input of the beta term and the result; bias (one value per row of C) may
// be null when the epilogue adds none.
template <typename T16>
inline void execute16BitFloat(char transa, char transb, unsigned int m,
                              unsigned int n, unsigned int k, float alpha,
                              const T16 *A, const T16 *B, float beta,
                              const float *bias, float *C, Epilogue epilogue) {
  if (epilogueUsesBias(epilogue) && !bias)
    throw std::invalid_argument("sofieBLAS: bias epilogue without a bias.");
  const std::size_t sizeA = static_cast<std::size_t>(m) * k;
  const std::size_t sizeB = static_cast<std::size_t>(k) * n;
  std::vector<float> floatA(sizeA), floatB(sizeB);
  for (std::size_t i = 0; i < sizeA; ++i)
    floatA[i] = toFloat(A[i]);
  for (std::size_t i = 0; i < sizeB; ++i)
    floatB[i] = toFloat(B[i]);
  const int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                                   : static_cast<int>(k);
  const int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                                   : static_cast<int>(n);
  cblas_sgemm(CblasColMajor, charToTranspose(transa), charToTranspose(transb),
              static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
              alpha, floatA.data(), lda, floatB.data(), ldb, beta, C,
              static_cast<int>(m));
  if (epilogue == Epilogue::Default)
    return;
  for (unsigned int j = 0; j < n; ++j)
    for (unsigned int i = 0; i < m; ++i) {
      float &value = C[static_cast<std::size_t>(j) * m + i];
      value = applyEpilogue(value, bias ? bias[i] : 0.0f, epilogue);
    }
}

// the same with C and the bias in T16: the float result is rounded to nearest
// even only at the end
template <typename T16>
inline void execute16BitFloat(char transa, char transb, unsigned int m,
                              unsigned int n, unsigned int k, float alpha,
                              const T16 *A, const T16 *B, float beta,
                              const T16 *bias, T16 *C, Epilogue epilogue) {
  const std::size_t size = static_cast<std::size_t>(m) * n;
  std::vector<float> floatResult(size), biasFloat;
  // C is read only for the beta term
  if (beta != 0.f)
    for (std::size_t i = 0; i < size; ++i)
      floatResult[i] = toFloat(C[i]);
  if (bias) {
    biasFloat.resize(m);
    for (unsigned int i = 0; i < m; ++i)
      biasFloat[i] = toFloat(bias[i]);
  }
  execute16BitFloat(transa, transb, m, n, k, alpha, A, B, beta,
                    bias ? biasFloat.data() : nullptr, floatResult.data(),
                    epilogue);
  for (std::size_t i = 0; i < size; ++i)
    C[i] = fromFloat<T16>(floatResult[i]);
}

// The fp16 and bf16 GEMMs, overloaded on C: a float C with a float bias, or C
// and the bias in the input type
template <typename TOut>
inline void executeFp16(char transa, char transb, unsigned int m,
                        unsigned int n, unsigned int k, float alpha,
                        const SofieFp16 *A, const SofieFp16 *B, float beta,
                        const TOut *bias, TOut *C, Epilogue epilogue) {
  execute16BitFloat(transa, transb, m, n, k, alpha, A, B, beta, bias, C,
                    epilogue);
}

template <typename TOut>
inline void executeBf16(char transa, char transb, unsigned int m,
                        unsigned int n, unsigned int k, float alpha,
                        const SofieBf16 *A, const SofieBf16 *B, float beta,
                        const TOut *bias, TOut *C, Epilogue epilogue) {
  execute16BitFloat(transa, transb, m, n, k, alpha, A, B, beta, bias, C,
                    epilogue);
}

} // namespace sofieblas::cpu

#endif // ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED
