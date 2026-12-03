#pragma once

// Shared implementation for every CPU backend that exposes a standard CBLAS
// API. The vendor-specific header (cblas.h / mkl.h / blis/cblas.h /
// Accelerate.h) must already be included by the backend wrapper before this
// file, since they all provide the same CBLAS symbols.

#ifdef ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED

#include "sofieBLAS/backends/cpu/detail/sofieBLAS_cblas_impl.hpp"
#include "sofieBLAS/backends/cpu/detail/sofieBLAS_cblas_utils.hpp"
#include "sofieBLAS/core.hpp"
#include <alpaka/alpaka.hpp>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

class BlasCpu {
public:
  // the bf16, fp8 and fp16 element types of this backend, for the fp8, fp16
  // and bf16 GEMMs
  using Bf16 = SofieBf16;
  using Dlf16 = SofieDlf16;
  using Fp8E4M3 = SofieFp8E4M3;
  using Fp16 = SofieFp16;
  using Fp8E4M3Type = SofieFp8E4M3;
  using Bf16Type = SofieBf16;
  using Dlf16Type = SofieDlf16;
  using Fp16Type = SofieFp16;

  BlasCpu(alpaka::QueueCpuBlocking &queue [[maybe_unused]]) {}

  BlasCpu(alpaka::QueueCpuBlocking &queue [[maybe_unused]], BlasOptions options)
      : quantization{options.quantization} {}

  bool quantizationEnabled() const { return quantization; }

  // C = alpha * op(A) * op(B) + beta * C  (no bias, leading dims inferred)
  template <typename T, typename TIdx>
  inline void matmul(char transa, char transb, unsigned int m, unsigned int n,
                     unsigned int k, float alpha,
                     alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &A,
                     alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &B,
                     float beta,
                     alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha,
                alpaka::getPtrNative(A), lda, alpaka::getPtrNative(B), ldb,
                beta, alpaka::getPtrNative(C), static_cast<int>(m));
  }

  template <typename T, typename TIdx>
  inline void
  matmul(char transa, char transb, unsigned int m, unsigned int n,
         unsigned int k, float alpha,
         alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
             &A,
         alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
             &B,
         float beta,
         alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha,
                alpaka::getPtrNative(A), lda, alpaka::getPtrNative(B), ldb,
                beta, alpaka::getPtrNative(C), static_cast<int>(m));
  }

  // C = alpha * op(A) * op(B) + beta * bias + bias_vec  (bias_vec broadcast per
  // row)
  template <typename T, typename TIdx>
  inline void
  gemm(char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
       float alpha, alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &A,
       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &B, float beta,
       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &bias,
       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha,
                alpaka::getPtrNative(A), lda, alpaka::getPtrNative(B), ldb,
                0.0f, alpaka::getPtrNative(C), static_cast<int>(m));
    float *cPtr = alpaka::getPtrNative(C);
    const float *biasPtr = alpaka::getPtrNative(bias);
    for (unsigned int j = 0; j < n; ++j)
      for (unsigned int i = 0; i < m; ++i)
        cPtr[j * m + i] += beta * biasPtr[j * m + i] + biasPtr[i];
  }

  template <typename T, typename TIdx>
  inline void
  gemm(char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
       float alpha,
       alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
           &A,
       alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
           &B,
       float beta,
       alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &bias,
       alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha,
                alpaka::getPtrNative(A), lda, alpaka::getPtrNative(B), ldb,
                0.0f, alpaka::getPtrNative(C), static_cast<int>(m));
    float *cPtr = alpaka::getPtrNative(C);
    const float *biasPtr = alpaka::getPtrNative(bias);
    for (unsigned int j = 0; j < n; ++j)
      for (unsigned int i = 0; i < m; ++i)
        cPtr[j * m + i] += beta * biasPtr[j * m + i] + biasPtr[i];
  }

  // C = relu(alpha * op(A) * op(B) + beta * bias + bias_vec)
  template <typename T, typename TIdx>
  inline void gemmrelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &A,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &B,
                       float beta,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &bias,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    float *cPtr = alpaka::getPtrNative(C);
    for (unsigned int i = 0; i < m * n; ++i)
      cPtr[i] = cPtr[i] > 0.0f ? cPtr[i] : 0.0f;
  }

  template <typename T, typename TIdx>
  inline void gemmrelu(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
          &A,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
          &B,
      float beta,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &bias,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    float *cPtr = alpaka::getPtrNative(C);
    for (unsigned int i = 0; i < m * n; ++i)
      cPtr[i] = cPtr[i] > 0.0f ? cPtr[i] : 0.0f;
  }

  // C = gelu(alpha * op(A) * op(B) + beta * bias + bias_vec)
  // Uses the tanh approximation of GELU, as the GPU epilogues do
  template <typename T, typename TIdx>
  inline void gemmgelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &A,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> const &B,
                       float beta,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &bias,
                       alpaka::BufCpu<T, alpaka::DimInt<1u>, TIdx> &C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    float *cPtr = alpaka::getPtrNative(C);
    for (unsigned int i = 0; i < m * n; ++i)
      cPtr[i] = sofieblas::cpu::geluTanh(cPtr[i]);
  }

  template <typename T, typename TIdx>
  inline void gemmgelu(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
          &A,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> const
          &B,
      float beta,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &bias,
      alpaka::ViewPlainPtr<alpaka::DevCpu, T, alpaka::DimInt<1u>, TIdx> &C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    float *cPtr = alpaka::getPtrNative(C);
    for (unsigned int i = 0; i < m * n; ++i)
      cPtr[i] = sofieblas::cpu::geluTanh(cPtr[i]);
  }

  template <typename TA, typename TB, typename TC>
  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, TA const &A,
                         TB const &B, TC &C) {
    requireQuantization();
    sofieblas::cpu::dispatchInt8Matmul(
        transa, transb, m, n, k, alpaka::getPtrNative(A),
        alpaka::getPtrNative(B), alpaka::getPtrNative(C));
  }

  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, const int8_t *A,
                         const int8_t *B, int32_t *C) {
    requireQuantization();
    sofieblas::cpu::dispatchInt8Matmul(transa, transb, m, n, k, A, B, C);
  }

  // int8 GEMMs with an int8 C, as on the GPU backends: the exact int32 sum is
  // scaled in float by alpha, the bias (one value per row of C) is added, the
  // relu epilogues clamp at 0, and the result is rounded to the nearest
  // integer (ties to even) and saturated to [-128, 127]. Pointers are host
  // pointers; bias may be null when the epilogue adds none.
  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, float alpha,
                         TA const &A, TB const &B, TBias &bias, TC &C,
                         Epilogue epilogue) {
    requireQuantization();
    int8Matmul(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
               alpaka::getPtrNative(B), alpaka::getPtrNative(bias),
               alpaka::getPtrNative(C), epilogue);
  }

  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, float alpha,
                         const int8_t *A, const int8_t *B, const float *bias,
                         int8_t *C, Epilogue epilogue) {
    requireQuantization();
    sofieblas::cpu::executeInt8Out(transa, transb, m, n, k, &alpha, false, A, B,
                                   bias, C, epilogue);
  }

  // int8-output GEMMs with a read-only int8 C and an output D of the same
  // layout: D = epilogue(alpha * sum + beta * C + bias), rounded and
  // saturated to int8 once, at the end
  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, float alpha,
                         TA const &A, TB const &B, float beta, TBias &bias,
                         TC const &C, TD &D, Epilogue epilogue) {
    int8Matmul(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
               alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
               alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void int8Matmul(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, float alpha,
                         const int8_t *A, const int8_t *B, float beta,
                         const float *bias, const int8_t *C, int8_t *D,
                         Epilogue epilogue) {
    requireQuantization();
    sofieblas::cpu::executeInt8Out(transa, transb, m, n, k, &alpha, false, A, B,
                                   bias, D, epilogue, beta, C);
  }

  // as the int8-output int8Matmul, with one alpha per row of C (alphaVector
  // holds m floats)
  template <typename TAlpha, typename TA, typename TB, typename TBias,
            typename TC, typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void int8MatmulVectorAlpha(char transa, char transb, unsigned int m,
                                    unsigned int n, unsigned int k,
                                    TAlpha const &alphaVector, TA const &A,
                                    TB const &B, TBias &bias, TC &C,
                                    Epilogue epilogue) {
    requireQuantization();
    int8MatmulVectorAlpha(
        transa, transb, m, n, k, alpaka::getPtrNative(alphaVector),
        alpaka::getPtrNative(A), alpaka::getPtrNative(B),
        alpaka::getPtrNative(bias), alpaka::getPtrNative(C), epilogue);
  }

  inline void int8MatmulVectorAlpha(char transa, char transb, unsigned int m,
                                    unsigned int n, unsigned int k,
                                    const float *alphaVector, const int8_t *A,
                                    const int8_t *B, const float *bias,
                                    int8_t *C, Epilogue epilogue) {
    requireQuantization();
    sofieblas::cpu::executeInt8Out(transa, transb, m, n, k, alphaVector, true,
                                   A, B, bias, C, epilogue);
  }

  // as the int8Matmul with a read-only C and an output D, with one alpha per
  // row of D
  template <typename TAlpha, typename TA, typename TB, typename TBias,
            typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void int8MatmulVectorAlpha(char transa, char transb, unsigned int m,
                                    unsigned int n, unsigned int k,
                                    TAlpha const &alphaVector, TA const &A,
                                    TB const &B, float beta, TBias &bias,
                                    TC const &C, TD &D, Epilogue epilogue) {
    int8MatmulVectorAlpha(
        transa, transb, m, n, k, alpaka::getPtrNative(alphaVector),
        alpaka::getPtrNative(A), alpaka::getPtrNative(B), beta,
        alpaka::getPtrNative(bias), alpaka::getPtrNative(C),
        alpaka::getPtrNative(D), epilogue);
  }

  inline void int8MatmulVectorAlpha(char transa, char transb, unsigned int m,
                                    unsigned int n, unsigned int k,
                                    const float *alphaVector, const int8_t *A,
                                    const int8_t *B, float beta,
                                    const float *bias, const int8_t *C,
                                    int8_t *D, Epilogue epilogue) {
    requireQuantization();
    sofieblas::cpu::executeInt8Out(transa, transb, m, n, k, alphaVector, true,
                                   A, B, bias, D, epilogue, beta, C);
  }

  // Strided-batched int8 GEMMs: C_b = op(A_b) * op(B_b), X_b = X + b * strideX
  // (strides in elements, dense matrices, 0 shares the matrix). The first
  // writes the int32 sum, the second an int8 C as the int8-output int8Matmul
  // with a bias shared by the batches.
  template <typename TA, typename TB, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void int8MatmulStridedBatched(char transa, char transb, unsigned int m,
                                       unsigned int n, unsigned int k,
                                       TA const &A, long long strideA,
                                       TB const &B, long long strideB, TC &C,
                                       long long strideC, int batchCount) {
    requireQuantization();
    int8MatmulStridedBatched(transa, transb, m, n, k, alpaka::getPtrNative(A),
                             strideA, alpaka::getPtrNative(B), strideB,
                             alpaka::getPtrNative(C), strideC, batchCount);
  }

  inline void int8MatmulStridedBatched(char transa, char transb, unsigned int m,
                                       unsigned int n, unsigned int k,
                                       const int8_t *A, long long strideA,
                                       const int8_t *B, long long strideB,
                                       int32_t *C, long long strideC,
                                       int batchCount) {
    requireQuantization();
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      sofieblas::cpu::dispatchInt8Matmul(
          transa, transb, m, n, k, A + batchIdx * strideA,
          B + batchIdx * strideB, C + batchIdx * strideC);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void int8MatmulStridedBatched(char transa, char transb, unsigned int m,
                                       unsigned int n, unsigned int k,
                                       float alpha, TA const &A,
                                       long long strideA, TB const &B,
                                       long long strideB, TBias &bias, TC &C,
                                       long long strideC, int batchCount,
                                       Epilogue epilogue) {
    requireQuantization();
    int8MatmulStridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void int8MatmulStridedBatched(char transa, char transb, unsigned int m,
                                       unsigned int n, unsigned int k,
                                       float alpha, const int8_t *A,
                                       long long strideA, const int8_t *B,
                                       long long strideB, const float *bias,
                                       int8_t *C, long long strideC,
                                       int batchCount, Epilogue epilogue) {
    requireQuantization();
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      sofieblas::cpu::executeInt8Out(
          transa, transb, m, n, k, &alpha, false, A + batchIdx * strideA,
          B + batchIdx * strideB, bias, C + batchIdx * strideC, epilogue);
  }

  // as the int8-output int8MatmulStridedBatched, with a read-only C and an
  // output D of the same layout and batch stride
  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void int8MatmulStridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideD, int batchCount, Epilogue epilogue) {
    int8MatmulStridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideD, batchCount,
        epilogue);
  }

  inline void int8MatmulStridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const int8_t *A, long long strideA, const int8_t *B,
      long long strideB, float beta, const float *bias, const int8_t *C,
      int8_t *D, long long strideD, int batchCount, Epilogue epilogue) {
    requireQuantization();
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      sofieblas::cpu::executeInt8Out(
          transa, transb, m, n, k, &alpha, false, A + batchIdx * strideA,
          B + batchIdx * strideB, bias, D + batchIdx * strideD, epilogue, beta,
          C + batchIdx * strideD);
  }

  // fp8 GEMMs, as on the GPU backends: A and B in FP8 E4M3, each with its own
  // scale (a host pointer to one float), summed in float:
  // C = epilogue(alpha * scaleA * scaleB * op(A) * op(B) + bias), with a BF16
  // bias of one value per row of C. matmulFp8Fp32 writes a float C;
  // matmulFp8Fp8 multiplies by scaleD and writes E4M3 (round to nearest even,
  // saturated to +-448, NaN kept). The GELU epilogue is the tanh one.
  template <typename TA, typename TSA, typename TB, typename TSB,
            typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp8Fp32(char transa, char transb, unsigned int m,
                            unsigned int n, unsigned int k, float alpha,
                            TA const &A, TSA const &scaleA, TB const &B,
                            TSB const &scaleB, TBias &bias, TC &C,
                            Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    matmulFp8Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                  alpaka::getPtrNative(scaleA), alpaka::getPtrNative(B),
                  alpaka::getPtrNative(scaleB), alpaka::getPtrNative(bias),
                  alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulFp8Fp32(char transa, char transb, unsigned int m,
                            unsigned int n, unsigned int k, float alpha,
                            const Fp8E4M3 *A, const float *scaleA,
                            const Fp8E4M3 *B, const float *scaleB,
                            const Bf16 *bias, float *C,
                            Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    sofieblas::cpu::executeFp8(transa, transb, m, n, k, alpha, A, scaleA, B,
                               scaleB, bias, C, epilogue);
  }

  template <typename TA, typename TSA, typename TB, typename TSB,
            typename TBias, typename TC, typename TSD,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void
  matmulFp8Fp8(char transa, char transb, unsigned int m, unsigned int n,
               unsigned int k, float alpha, TA const &A, TSA const &scaleA,
               TB const &B, TSB const &scaleB, TBias &bias, TC &C,
               TSD const &scaleD, Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    matmulFp8Fp8(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                 alpaka::getPtrNative(scaleA), alpaka::getPtrNative(B),
                 alpaka::getPtrNative(scaleB), alpaka::getPtrNative(bias),
                 alpaka::getPtrNative(C), alpaka::getPtrNative(scaleD),
                 epilogue);
  }

  inline void matmulFp8Fp8(char transa, char transb, unsigned int m,
                           unsigned int n, unsigned int k, float alpha,
                           const Fp8E4M3 *A, const float *scaleA,
                           const Fp8E4M3 *B, const float *scaleB,
                           const Bf16 *bias, Fp8E4M3 *C, const float *scaleD,
                           Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    std::vector<float> floatResult(static_cast<std::size_t>(m) * n);
    sofieblas::cpu::executeFp8(transa, transb, m, n, k, alpha, A, scaleA, B,
                               scaleB, bias, floatResult.data(), epilogue);
    const float scaleDVal = *scaleD;
    for (std::size_t i = 0; i < floatResult.size(); ++i)
      C[i] = sofieblas::cpu::floatToFp8E4M3(scaleDVal * floatResult[i]);
  }

  // fp16 GEMMs, as on the GPU backends: A and B in FP16,
  // summed and scaled in float:
  // C = epilogue(alpha * op(A) * op(B) + beta * C + bias) with a bias of one
  // value per row of C, which may be null when the epilogue adds none.
  // matmulFp16Fp32 writes a float C with a float bias; matmulFp16Fp16 an FP16 C
  // (the float result rounded to nearest even, only at the end) with an FP16
  // bias.
  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulFp16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Fp16 *A, const Fp16 *B, float beta,
                             const float *bias, float *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp16Fp16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulFp16Fp16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Fp16 *A, const Fp16 *B, float beta,
                             const Fp16 *bias, Fp16 *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  // Strided-batched fp16 GEMMs, as on the GPU backends: for every batch b,
  // C_b = epilogue(alpha * op(A_b) * op(B_b) + beta * C_b + bias) with
  // X_b = X + b * strideX (strides in elements, dense matrices, 0 shares the
  // matrix); the bias is shared by the batches
  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulFp16Fp32StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Fp16 *A, long long strideA, const Fp16 *B,
                               long long strideB, float beta, const float *bias,
                               float *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulFp16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp16Fp16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulFp16Fp16StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Fp16 *A, long long strideA, const Fp16 *B,
                               long long strideB, float beta, const Fp16 *bias,
                               Fp16 *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulFp16Fp16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  // fp16 GEMMs with a separate read-only C and an output D, as on the GPU
  // backends: D = epilogue(alpha * op(A) * op(B) + beta * C + bias), C and D of
  // the same type and layout (one stride for both when batched)
  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulFp16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulFp16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Fp16 *A, const Fp16 *B, float beta,
                             const float *bias, const float *C, float *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulFp16Fp32(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulFp16Fp16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulFp16Fp16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Fp16 *A, const Fp16 *B, float beta,
                             const Fp16 *bias, const Fp16 *C, Fp16 *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulFp16Fp16(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulFp16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulFp16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Fp16 *A, long long strideA, const Fp16 *B,
      long long strideB, float beta, const float *bias, const float *C,
      float *D, long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulFp16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulFp16Fp16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulFp16Fp16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulFp16Fp16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Fp16 *A, long long strideA, const Fp16 *B,
      long long strideB, float beta, const Fp16 *bias, const Fp16 *C, Fp16 *D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulFp16Fp16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  // bf16 GEMMs: the fp16 ones above with A and B in BF16, with the same
  // strided-batched and separate read-only C overloads. matmulBf16Fp32 writes
  // a float C with a float bias; matmulBf16Bf16 a BF16 C (the float result
  // rounded to nearest even, only at the end) with a BF16 bias.
  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulBf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulBf16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulBf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Bf16 *A, const Bf16 *B, float beta,
                             const float *bias, float *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulBf16Bf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulBf16Bf16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulBf16Bf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Bf16 *A, const Bf16 *B, float beta,
                             const Bf16 *bias, Bf16 *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulBf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulBf16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulBf16Fp32StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Bf16 *A, long long strideA, const Bf16 *B,
                               long long strideB, float beta, const float *bias,
                               float *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulBf16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulBf16Bf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulBf16Bf16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulBf16Bf16StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Bf16 *A, long long strideA, const Bf16 *B,
                               long long strideB, float beta, const Bf16 *bias,
                               Bf16 *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulBf16Bf16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulBf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulBf16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulBf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Bf16 *A, const Bf16 *B, float beta,
                             const float *bias, const float *C, float *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulBf16Fp32(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulBf16Bf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulBf16Bf16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulBf16Bf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Bf16 *A, const Bf16 *B, float beta,
                             const Bf16 *bias, const Bf16 *C, Bf16 *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulBf16Bf16(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulBf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulBf16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulBf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Bf16 *A, long long strideA, const Bf16 *B,
      long long strideB, float beta, const float *bias, const float *C,
      float *D, long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulBf16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulBf16Bf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulBf16Bf16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulBf16Bf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Bf16 *A, long long strideA, const Bf16 *B,
      long long strideB, float beta, const Bf16 *bias, const Bf16 *C, Bf16 *D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulBf16Bf16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  // DLF16 GEMMs (IBM DLFloat16): the fp16 ones above with A and B in DLF16, with the same
  // strided-batched and separate read-only C overloads. matmulDlf16Fp32 writes
  // a float C with a float bias; matmulDlf16Dlf16 a DLF16 C (the float result
  // rounded to nearest up, only at the end) with a DLF16 bias.
  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulDlf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulDlf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Dlf16 *A, const Dlf16 *B, float beta,
                             const float *bias, float *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulDlf16Dlf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC &C, Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Dlf16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), epilogue);
  }

  inline void matmulDlf16Dlf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Dlf16 *A, const Dlf16 *B, float beta,
                             const Dlf16 *bias, Dlf16 *C,
                             Epilogue epilogue = Epilogue::Default) {
    sofieblas::cpu::executeFp16OrBf16(transa, transb, m, n, k, alpha, A, B,
                                      beta, bias, C, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulDlf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulDlf16Fp32StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Dlf16 *A, long long strideA, const Dlf16 *B,
                               long long strideB, float beta, const float *bias,
                               float *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulDlf16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulDlf16Dlf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC &C, long long strideC,
      int batchCount, Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Dlf16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void
  matmulDlf16Dlf16StridedBatched(char transa, char transb, unsigned int m,
                               unsigned int n, unsigned int k, float alpha,
                               const Dlf16 *A, long long strideA, const Dlf16 *B,
                               long long strideB, float beta, const Dlf16 *bias,
                               Dlf16 *C, long long strideC, int batchCount,
                               Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulDlf16Dlf16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulDlf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Fp32(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulDlf16Fp32(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Dlf16 *A, const Dlf16 *B, float beta,
                             const float *bias, const float *C, float *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulDlf16Fp32(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulDlf16Dlf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             TA const &A, TB const &B, float beta, TBias &bias,
                             TC const &C, TD &D,
                             Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Dlf16(transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
                   alpaka::getPtrNative(B), beta, alpaka::getPtrNative(bias),
                   alpaka::getPtrNative(C), alpaka::getPtrNative(D), epilogue);
  }

  inline void matmulDlf16Dlf16(char transa, char transb, unsigned int m,
                             unsigned int n, unsigned int k, float alpha,
                             const Dlf16 *A, const Dlf16 *B, float beta,
                             const Dlf16 *bias, const Dlf16 *C, Dlf16 *D,
                             Epilogue epilogue = Epilogue::Default) {
    if (beta != 0.f && C != D)
      std::copy(C, C + static_cast<std::size_t>(m) * n, D);
    matmulDlf16Dlf16(transa, transb, m, n, k, alpha, A, B, beta, bias, D,
                   epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulDlf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulDlf16Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Dlf16 *A, long long strideA, const Dlf16 *B,
      long long strideB, float beta, const float *bias, const float *C,
      float *D, long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulDlf16Fp32(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  template <typename TA, typename TB, typename TBias, typename TC, typename TD,
            typename = std::enable_if_t<!std::is_pointer_v<TD> &&
                                        !std::is_same_v<TD, Epilogue>>>
  inline void matmulDlf16Dlf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, long long strideA, TB const &B,
      long long strideB, float beta, TBias &bias, TC const &C, TD &D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    matmulDlf16Dlf16StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A), strideA,
        alpaka::getPtrNative(B), strideB, beta, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), alpaka::getPtrNative(D), strideC, batchCount,
        epilogue);
  }

  inline void matmulDlf16Dlf16StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Dlf16 *A, long long strideA, const Dlf16 *B,
      long long strideB, float beta, const Dlf16 *bias, const Dlf16 *C, Dlf16 *D,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      matmulDlf16Dlf16(transa, transb, m, n, k, alpha, A + batchIdx * strideA,
                     B + batchIdx * strideB, beta, bias, C + batchIdx * strideC,
                     D + batchIdx * strideC, epilogue);
  }

  // Strided-batched matmulFp8Fp32: X_b = X + b * strideX (strides in elements,
  // dense matrices, 0 shares the matrix); scales and bias shared by the
  // batches
  template <typename TA, typename TSA, typename TB, typename TSB,
            typename TBias, typename TC,
            typename = std::enable_if_t<!std::is_pointer_v<TC>>>
  inline void matmulFp8Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, TA const &A, TSA const &scaleA, long long strideA,
      TB const &B, TSB const &scaleB, long long strideB, TBias &bias, TC &C,
      long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    matmulFp8Fp32StridedBatched(
        transa, transb, m, n, k, alpha, alpaka::getPtrNative(A),
        alpaka::getPtrNative(scaleA), strideA, alpaka::getPtrNative(B),
        alpaka::getPtrNative(scaleB), strideB, alpaka::getPtrNative(bias),
        alpaka::getPtrNative(C), strideC, batchCount, epilogue);
  }

  inline void matmulFp8Fp32StridedBatched(
      char transa, char transb, unsigned int m, unsigned int n, unsigned int k,
      float alpha, const Fp8E4M3 *A, const float *scaleA, long long strideA,
      const Fp8E4M3 *B, const float *scaleB, long long strideB,
      const Bf16 *bias, float *C, long long strideC, int batchCount,
      Epilogue epilogue = Epilogue::Default) {
    requireQuantization();
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      sofieblas::cpu::executeFp8(transa, transb, m, n, k, alpha,
                                 A + batchIdx * strideA, scaleA,
                                 B + batchIdx * strideB, scaleB, bias,
                                 C + batchIdx * strideC, epilogue);
  }

  // Raw-pointer overloads: accept T const*/T* from any BufXxx or ViewPlainPtr
  // via getPtrNative()
  template <typename T>
  inline void matmul(char transa, char transb, unsigned int m, unsigned int n,
                     unsigned int k, float alpha, T const *A, T const *B,
                     float beta, T *C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, A, lda, B, ldb,
                beta, C, static_cast<int>(m));
  }

  template <typename T>
  inline void gemm(char transa, char transb, unsigned int m, unsigned int n,
                   unsigned int k, float alpha, T const *A, T const *B,
                   float beta, T *bias, T *C) {
    int lda = (transa == 'N' || transa == 'n') ? static_cast<int>(m)
                                               : static_cast<int>(k);
    int ldb = (transb == 'N' || transb == 'n') ? static_cast<int>(k)
                                               : static_cast<int>(n);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, A, lda, B, ldb,
                0.0f, C, static_cast<int>(m));
    for (unsigned int j = 0; j < n; ++j)
      for (unsigned int i = 0; i < m; ++i)
        C[j * m + i] += beta * bias[j * m + i] + bias[i];
  }

  template <typename T>
  inline void gemmrelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, T const *A, T const *B,
                       float beta, T *bias, T *C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    for (unsigned int i = 0; i < m * n; ++i)
      C[i] = C[i] > 0.0f ? C[i] : 0.0f;
  }

  template <typename T>
  inline void gemmgelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, T const *A, T const *B,
                       float beta, T *bias, T *C) {
    gemm(transa, transb, m, n, k, alpha, A, B, beta, bias, C);
    for (unsigned int i = 0; i < m * n; ++i)
      C[i] = sofieblas::cpu::geluTanh(C[i]);
  }

  // Variants taking the leading dimensions lda and ldb of A and B (column-major
  // physical rows: lda >= m for 'N', >= k for 'T'; ldb >= k for 'N', >= n for
  // 'T'). C is dense.
  template <typename T>
  inline void matmul(char transa, char transb, unsigned int m, unsigned int n,
                     unsigned int k, float alpha, T const *A, unsigned int lda,
                     T const *B, unsigned int ldb, float beta, T *C) {
    sofieblas::cpu::checkLeadingDims(transa, transb, m, n, k, lda, ldb);
    cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                sofieblas::cpu::charToTranspose(transb), static_cast<int>(m),
                static_cast<int>(n), static_cast<int>(k), alpha, A,
                static_cast<int>(lda), B, static_cast<int>(ldb), beta, C,
                static_cast<int>(m));
  }

  template <typename T>
  inline void gemm(char transa, char transb, unsigned int m, unsigned int n,
                   unsigned int k, float alpha, T const *A, unsigned int lda,
                   T const *B, unsigned int ldb, float beta, T *bias, T *C) {
    matmul(transa, transb, m, n, k, alpha, A, lda, B, ldb, 0.0f, C);
    for (unsigned int j = 0; j < n; ++j)
      for (unsigned int i = 0; i < m; ++i)
        C[j * m + i] += beta * bias[j * m + i] + bias[i];
  }

  template <typename T>
  inline void gemmrelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, T const *A,
                       unsigned int lda, T const *B, unsigned int ldb,
                       float beta, T *bias, T *C) {
    gemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, bias, C);
    for (unsigned int i = 0; i < m * n; ++i)
      C[i] = C[i] > 0.0f ? C[i] : 0.0f;
  }

  template <typename T>
  inline void gemmgelu(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, T const *A,
                       unsigned int lda, T const *B, unsigned int ldb,
                       float beta, T *bias, T *C) {
    gemm(transa, transb, m, n, k, alpha, A, lda, B, ldb, beta, bias, C);
    for (unsigned int i = 0; i < m * n; ++i)
      C[i] = sofieblas::cpu::geluTanh(C[i]);
  }

  // Batched multiply with a fused epilogue
  // C_b = epilogue(alpha * op(A_b) * op(B_b) + beta * C_b + bias_b)
  // with X_b = X + b * strideX (strides in elements, 0 shares the matrix
  // between the batches) and bias_b = bias + b * strideBias, a vector with one
  // element per row of C.
  inline void gemmStridedBatched(char transa, char transb, int m, int n, int k,
                                 float alpha, const float *A, int lda,
                                 long long strideA, const float *B, int ldb,
                                 long long strideB, float beta, float *C,
                                 int ldc, long long strideC, int batchCount,
                                 Epilogue epilogue, const float *bias,
                                 long long strideBias = 0) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    sofieblas::cpu::checkLeadingDims(transa, transb, m, n, k, lda, ldb);
    if (ldc < m)
      throw std::invalid_argument(
          "sofieBLAS: leading dimension smaller than the number of rows of "
          "the matrix.");
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx) {
      float *cPtr = C + batchIdx * strideC;
      cblas_sgemm(CblasColMajor, sofieblas::cpu::charToTranspose(transa),
                  sofieblas::cpu::charToTranspose(transb), m, n, k, alpha,
                  A + batchIdx * strideA, lda, B + batchIdx * strideB, ldb,
                  beta, cPtr, ldc);
      if (epilogue == Epilogue::Default)
        continue;
      const float *batchBias = bias + batchIdx * strideBias;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < m; ++i) {
          float &value = cPtr[j * ldc + i];
          if (sofieblas::cpu::epilogueUsesBias(epilogue))
            value += batchBias[i];
          if (epilogue == Epilogue::ReluBias || epilogue == Epilogue::Relu)
            value = value > 0.0f ? value : 0.0f;
          else if (epilogue == Epilogue::GeluBias || epilogue == Epilogue::Gelu)
            value = sofieblas::cpu::geluTanh(value);
        }
    }
  }

private:
  bool quantization = false;

  void requireQuantization() const {
    if (!quantization)
      throw std::logic_error("sofieBLAS: the quantized methods need a backend "
                             "constructed with {.quantization = true}");
  }
};

namespace traits {

template <> class sofieBLAS<alpaka::TagCpuSerial> {
public:
  using Impl = BlasCpu;
};

template <> class sofieBLAS<alpaka::TagCpuOmp2Blocks> {
public:
  using Impl = BlasCpu;
};

template <> class sofieBLAS<alpaka::TagCpuOmp2Threads> {
public:
  using Impl = BlasCpu;
};

template <> class sofieBLAS<alpaka::TagCpuTbbBlocks> {
public:
  using Impl = BlasCpu;
};

template <> class sofieBLAS<alpaka::TagCpuThreads> {
public:
  using Impl = BlasCpu;
};

} // namespace traits

#endif // ALPAKA_ACC_CPU_B_SEQ_T_SEQ_ENABLED
