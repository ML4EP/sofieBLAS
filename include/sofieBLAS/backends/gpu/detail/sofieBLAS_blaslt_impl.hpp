#pragma once

// The GEMMs behind the GPU backends' public API: BlasLtImpl runs the int8,
// fp8 and fp16 multiplies on the vendor library or the native fallback, and
// probes which configurations the vendor library has kernels for. It builds on
// BlasLtBase (sofieBLAS_blaslt_utils.hpp). The Api table and the check macros
// SOFIEBLAS_CHECK_LT / SOFIEBLAS_CHECK_RT come from the vendor header, which
// includes this file after defining them.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "sofieBLAS/backends/gpu/detail/sofieBLAS_blaslt_utils.hpp"
#include "sofieBLAS/core.hpp"
#include <alpaka/alpaka.hpp>

template <class Api> class BlasLtImpl : protected BlasLtBase<Api> {
  using Base = BlasLtBase<Api>;

public:
  using Base::Base;

protected:
  using Base::algoCache;
  using Base::applyEpilogue;
  using Base::charToTranspose;
  using Base::detectedCapabilities;
  using Base::deviceWorkspace;
  using Base::fallback;
  using Base::forceNative;
  using Base::getOrComputeAlgo;
  using Base::getOrComputeQuantBatched;
  using Base::launchMatmul;
  using Base::layoutKeyA;
  using Base::layoutKeyB;
  using Base::lruOrder;
  using Base::ltHandle;
  using Base::m_queue;
  using Base::patchBiasStride;
  using Base::patchPtr;
  using Base::patchScales;
  using Base::prepareMatmul;
  using Base::quantization;
  using Base::stream;
  using Base::toApiEpilogue;
  using Base::usesBias;
  using Base::workspaceSize;
  using typename Base::DescEntry;
  using typename Base::Fallback;
  using typename Base::QuantBatchedEntry;

  bool executeMatmul(typename Api::Operation transA,
                     typename Api::Operation transB,
                     typename Api::Epilogue epilogue, const void *alpha,
                     const void *A, const void *B, const void *beta,
                     const void *inputC, void *outputD, const void *biasPtr,
                     const std::pair<std::size_t, std::size_t> &shapeA,
                     const std::pair<std::size_t, std::size_t> &shapeB,
                     const std::pair<std::size_t, std::size_t> &shapeC,
                     std::size_t ldA = 0, std::size_t ldB = 0,
                     decltype(Api::ComputeF32) computeType = Api::ComputeF32,
                     decltype(Api::RealF32) scaleType = Api::RealF32,
                     decltype(Api::RealF32) typeAB = Api::RealF32,
                     decltype(Api::RealF32) typeD = Api::RealF32,
                     decltype(Api::RealF32) biasType = Api::RealF32,
                     bool alphaVector = false, bool required = true) {
    const auto setup = prepareMatmul(
        transA, transB, epilogue, biasPtr, shapeA, shapeB, shapeC, ldA, ldB,
        computeType, scaleType, typeAB, typeD, biasType, alphaVector, required);
    if (!setup.algo)
      return false;
    return launchMatmul(setup, alpha, A, B, beta, inputC, outputD, required);
  }

  // executeMatmul for the quantized multiplies that scale: the device pointers
  // to the scales of A, B and D (a null one is left unset) are patched into
  // the cached descriptor on every call
  bool executeMatmulWithScale(
      typename Api::Operation transA, typename Api::Operation transB,
      typename Api::Epilogue epilogue, const void *alpha, const void *A,
      const void *B, const void *beta, const void *inputC, void *outputD,
      const void *biasPtr, const std::pair<std::size_t, std::size_t> &shapeA,
      const std::pair<std::size_t, std::size_t> &shapeB,
      const std::pair<std::size_t, std::size_t> &shapeC, std::size_t ldA,
      std::size_t ldB, decltype(Api::ComputeF32) computeType,
      decltype(Api::RealF32) scaleType, decltype(Api::RealF32) typeAB,
      decltype(Api::RealF32) typeD, decltype(Api::RealF32) biasType,
      const float *scaleA, const float *scaleB, const float *scaleD,
      bool alphaVector = false, bool required = true,
      std::optional<decltype(Api::RealF32)> inputTypeB = std::nullopt) {
    const auto setup = prepareMatmul(
        transA, transB, epilogue, biasPtr, shapeA, shapeB, shapeC, ldA, ldB,
        computeType, scaleType, typeAB, typeD, biasType, alphaVector, required,
        inputTypeB);
    if (!setup.algo)
      return false;
    patchScales(*setup.descEntry, scaleA, scaleB, scaleD);
    return launchMatmul(setup, alpha, A, B, beta, inputC, outputD, required);
  }

  static GemmMode extendedEpilogueMode(GemmMode plainGemm) {
    return plainGemm == GemmMode::Vendor ? GemmMode::Vendor_withExtendedEpilogue
                                         : GemmMode::Native;
  }

  template <typename T> static constexpr bool isFp8Input =
      std::is_same_v<T, typename Api::Fp8E4M3> ||
      std::is_same_v<T, typename Api::Fp8E5M2>;

  template <typename T> static constexpr auto fp8InputType() {
    static_assert(isFp8Input<T>);
    return std::is_same_v<T, typename Api::Fp8E4M3> ? Api::RealF8E4M3
                                                 : Api::RealF8E5M2;
  }

  template <typename TA, typename TB> static constexpr bool fp8PairSupported =
      Api::Fp8E5M2PairSupported ||
      std::is_same_v<TA, typename Api::Fp8E4M3> ||
      std::is_same_v<TB, typename Api::Fp8E4M3>;

  template <typename TA, typename TB> Fp8Capabilities &fp8Capabilities() {
    if constexpr (std::is_same_v<TA, typename Api::Fp8E4M3> &&
                  std::is_same_v<TB, typename Api::Fp8E4M3>)
      return detectedCapabilities;
    else if constexpr (std::is_same_v<TA, typename Api::Fp8E4M3>)
      return detectedCapabilities.fp8E4m3E5m2;
    else if constexpr (std::is_same_v<TB, typename Api::Fp8E4M3>)
      return detectedCapabilities.fp8E5m2E4m3;
    else
      return detectedCapabilities.fp8E5m2E5m2;
  }

  template <typename TA, typename TB>
  const GemmModeByEpilogue &fp8Modes(decltype(Api::RealF32) typeD) {
    const auto &caps = fp8Capabilities<TA, TB>();
    if (typeD == Api::RealF16)
      return caps.fp8Fp16;
    if (typeD == Api::RealBF16)
      return caps.fp8Bf16;
    if (typeD == Api::RealF8E4M3)
      return caps.fp8Fp8;
    if (typeD == Api::RealF8E5M2)
      return caps.fp8E5m2;
    return caps.fp8Fp32;
  }

  template <typename TIn, typename TSum>
  bool vendorSum(char transa, char transb, unsigned int m, unsigned int n,
                 unsigned int k, const TIn *A, long long strideA, const TIn *B,
                 long long strideB, TSum *C, long long strideC,
                 int batchCount) {
    constexpr bool integer = std::is_same_v<TSum, std::int32_t>;
    const auto compute = integer ? Api::ComputeI32 : Api::ComputeF32;
    const auto typeAB = integer ? Api::RealI8 : Api::RealF16;
    const auto typeSum = integer ? Api::RealI32 : Api::RealF32;
    const TSum one = 1, zero = 0;
    if (auto *batched =
            batchCount > 1
                ? getOrComputeQuantBatched(transa, transb, m, n, k, strideA,
                                           strideB, strideC, batchCount,
                                           Epilogue::Default, compute, typeSum,
                                           typeAB, typeSum, Api::RealF32, false)
                : nullptr) {
      executeQuantBatched(*batched, &one, A, B, &zero, nullptr, C,
                          Epilogue::Default);
      return true;
    }
    for (int batchIdx = 0; batchIdx < batchCount; ++batchIdx)
      if (!executeMatmul(charToTranspose(transa), charToTranspose(transb),
                         Api::EpilogueDefault, &one, A + batchIdx * strideA,
                         B + batchIdx * strideB, &zero, C + batchIdx * strideC,
                         C + batchIdx * strideC, nullptr,
                         layoutKeyA(transa, m, k), layoutKeyB(transb, k, n),
                         {m, n}, 0, 0, compute, typeSum, typeAB, typeSum,
                         Api::RealF32, false, false))
        return false;
    return true;
  }

  struct SafeVendor {
    using Half = __half;
    using Fp8E4M3 = typename Api::Fp8E4M3;
    BlasLtImpl &blasLt;

    bool int8Int32Available() const {
      return blasLt.detectedCapabilities.int8Int32 == GemmMode::Vendor;
    }
    bool fp16Fp32Available() const {
      return blasLt.detectedCapabilities.fp16Fp32 == GemmMode::Vendor;
    }
    bool int8Int32(char transa, char transb, unsigned int m, unsigned int n,
                   unsigned int k, const std::int8_t *A, long long strideA,
                   const std::int8_t *B, long long strideB, std::int32_t *C,
                   long long strideC, int batchCount) {
      return int8Int32Available() &&
             blasLt.vendorSum(transa, transb, m, n, k, A, strideA, B, strideB,
                              C, strideC, batchCount);
    }
    bool fp16Fp32(char transa, char transb, unsigned int m, unsigned int n,
                  unsigned int k, const Half *A, long long strideA,
                  const Half *B, long long strideB, float *C, long long strideC,
                  int batchCount) {
      return fp16Fp32Available() &&
             blasLt.vendorSum(transa, transb, m, n, k, A, strideA, B, strideB,
                              C, strideC, batchCount);
    }
  };

  SafeVendor safeVendor() { return SafeVendor{*this}; }

  // the shared body of the fp8 GEMMs: E4M3 or E5M2 inputs, float sum and scale,
  // beta 0, BF16 bias, an output of type typeD (scaleD only for an FP8 one)
  template <typename TA, typename TB, typename TOut>
  void executeFp8(char transa, char transb, unsigned int m, unsigned int n,
                  unsigned int k, float alpha, const TA *A,
                  const float *scaleA, const TB *B,
                  const float *scaleB, const typename Api::Bf16 *bias, TOut *C,
                  decltype(Api::RealF32) typeD, const float *scaleD,
                  Epilogue epilogue) {
    const auto opA = charToTranspose(transa), opB = charToTranspose(transb);
    const auto apiEpilogue = toApiEpilogue(epilogue);
    const auto shapeA = layoutKeyA(transa, m, k);
    const auto shapeB = layoutKeyB(transb, k, n);
    if (fp8Modes<TA, TB>(typeD)[epilogue] == GemmMode::Vendor) {
      const auto setup =
          prepareMatmul(opA, opB, apiEpilogue, bias, shapeA, shapeB, {m, n}, 0,
                        0, Api::ComputeF32, Api::RealF32, fp8InputType<TA>(),
                        typeD, Api::RealBF16, false, false, fp8InputType<TB>());
      if (setup.algo) {
        const float beta = 0.f;
        patchScales(*setup.descEntry, scaleA, scaleB, scaleD);
        launchMatmul(setup, &alpha, A, B, &beta, C, C, true);
        return;
      }
    }
    fallback.fp8(safeVendor(), transa, transb, m, n, k, A, 0, B, 0, C,
                 static_cast<long long>(m) * n, 1,
                 Fallback::epilogueParams(epilogue, alpha, nullptr, scaleA,
                                          scaleB, scaleD, bias));
  }

  template <typename TA, typename TB>
  void executeFp8Batched(char transa, char transb, unsigned int m,
                         unsigned int n, unsigned int k, float alpha,
                         const TA *A, const float *scaleA,
                         long long strideA, const TB *B,
                         const float *scaleB, long long strideB,
                         const typename Api::Bf16 *bias, float *C,
                         long long strideC, int batchCount, Epilogue epilogue) {
    if (auto *batched =
            fp8Modes<TA, TB>(Api::RealF32)[epilogue] == GemmMode::Vendor
                ? getOrComputeQuantBatched(
                      transa, transb, m, n, k, strideA, strideB, strideC,
                      batchCount, epilogue, Api::ComputeF32, Api::RealF32,
                      fp8InputType<TA>(), Api::RealF32, Api::RealBF16, false,
                      fp8InputType<TB>())
                : nullptr) {
      const float beta = 0.f;
      executeQuantBatched(*batched, &alpha, A, B, &beta, bias, C, epilogue,
                          scaleA, scaleB);
      return;
    }
    fallback.fp8(safeVendor(), transa, transb, m, n, k, A, strideA, B, strideB,
                 C, strideC, batchCount,
                 Fallback::epilogueParams(epilogue, alpha, nullptr, scaleA,
                                          scaleB, nullptr, bias));
  }

  void executeInt8Int32(char transa, char transb, unsigned int m,
                        unsigned int n, unsigned int k, const std::int8_t *A,
                        long long strideA, const std::int8_t *B,
                        long long strideB, std::int32_t *C, long long strideC,
                        int batchCount) {
    fallback.int8Int32(
        safeVendor(), transa, transb, m, n, k, A, strideA, B, strideB, C,
        batchCount == 1 ? static_cast<long long>(m) * n : strideC, batchCount);
  }

  // int8 A and B summed in int32, scaled in float by alpha (or one alpha per
  // row), plus beta * C (C read from inputC, or from C itself when null) and
  // the bias, rounded and saturated to an int8 C
  void executeInt8Int8(char transa, char transb, unsigned int m, unsigned int n,
                       unsigned int k, float alpha, const float *alphaVector,
                       const std::int8_t *A, const std::int8_t *B,
                       const float *bias, std::int8_t *C, Epilogue epilogue,
                       float beta = 0.f, const std::int8_t *inputC = nullptr) {
    const auto opA = charToTranspose(transa), opB = charToTranspose(transb);
    const auto apiEpilogue = toApiEpilogue(epilogue);
    const auto shapeA = layoutKeyA(transa, m, k);
    const auto shapeB = layoutKeyB(transb, k, n);
    const bool vector = alphaVector != nullptr;
    if ((vector
             ? detectedCapabilities.int8Int8VectorAlpha
             : detectedCapabilities.int8Int8)[epilogue] == GemmMode::Vendor) {
      const auto setup =
          prepareMatmul(opA, opB, apiEpilogue, bias, shapeA, shapeB, {m, n}, 0,
                        0, Api::ComputeI32, Api::RealF32, Api::RealI8,
                        Api::RealI8, Api::RealF32, vector, false);
      if (setup.algo) {
        launchMatmul(setup,
                     vector ? static_cast<const void *>(alphaVector) : &alpha,
                     A, B, &beta, inputC ? inputC : C, C, true);
        return;
      }
    }
    auto params = Fallback::epilogueParams(epilogue, alpha, alphaVector,
                                           nullptr, nullptr, nullptr, bias);
    params.beta = beta;
    params.inputC = inputC;
    fallback.int8Int8(safeVendor(), transa, transb, m, n, k, A, 0, B, 0, C,
                      static_cast<long long>(m) * n, 1, params);
  }

  void executeInt8Int8Batched(char transa, char transb, unsigned int m,
                              unsigned int n, unsigned int k, float alpha,
                              const std::int8_t *A, long long strideA,
                              const std::int8_t *B, long long strideB,
                              const float *bias, std::int8_t *C,
                              long long strideC, int batchCount,
                              Epilogue epilogue, float beta = 0.f,
                              const std::int8_t *inputC = nullptr) {
    if (auto *batched =
            detectedCapabilities.int8Int8[epilogue] == GemmMode::Vendor
                ? getOrComputeQuantBatched(
                      transa, transb, m, n, k, strideA, strideB, strideC,
                      batchCount, epilogue, Api::ComputeI32, Api::RealF32,
                      Api::RealI8, Api::RealI8, Api::RealF32, false)
                : nullptr) {
      executeQuantBatched(*batched, &alpha, A, B, &beta, bias, C, epilogue,
                          nullptr, nullptr, inputC);
      return;
    }
    auto params = Fallback::epilogueParams(epilogue, alpha, nullptr, nullptr,
                                           nullptr, nullptr, bias);
    params.beta = beta;
    params.inputC = inputC;
    fallback.int8Int8(safeVendor(), transa, transb, m, n, k, A, strideA, B,
                      strideB, C, strideC, batchCount, params);
  }

  // the shared body of the fp16 GEMMs: fp16 A and B, the sum and the scale in
  // float, a beta, and a float or fp16 D with a bias of the same type (one
  // value per row of D, shared by the batches). beta reads inputC, or D itself
  // when inputC is null; both have D's layout. The vendor library runs it
  // when it has a kernel for the configuration, as one call or one
  // strided-batched call; otherwise, and with forceNative, the fallback does.
  template <typename TOut>
  void executeFp16(char transa, char transb, unsigned int m, unsigned int n,
                   unsigned int k, float alpha, const __half *A,
                   long long strideA, const __half *B, long long strideB,
                   float beta, const TOut *bias, const TOut *inputC, TOut *C,
                   long long strideC, int batchCount, Epilogue epilogue) {
    if (batchCount < 1)
      throw std::invalid_argument("sofieBLAS: batchCount must be positive.");
    const auto apiEpilogue = toApiEpilogue(epilogue);
    if (usesBias(apiEpilogue) && !bias)
      throw std::invalid_argument("sofieBLAS: bias epilogue without a bias.");
    const auto typeD =
        std::is_same_v<TOut, __half> ? Api::RealF16 : Api::RealF32;
    // With a half D, beta != 0 and a bias, cuBLASLt rounds alpha * sum +
    // beta * C to half before it adds the bias; the fallback rounds once.
    // Both are accepted (see matmulFp16Fp16).
    if (!forceNative) {
      if (batchCount == 1) {
        const auto setup = prepareMatmul(
            charToTranspose(transa), charToTranspose(transb), apiEpilogue, bias,
            layoutKeyA(transa, m, k), layoutKeyB(transb, k, n), {m, n}, 0, 0,
            Api::ComputeF32, Api::RealF32, Api::RealF16, typeD, typeD, false,
            false);
        if (setup.algo) {
          launchMatmul(setup, &alpha, A, B, &beta, inputC ? inputC : C, C,
                       true);
          return;
        }
      } else if (auto *batched = getOrComputeQuantBatched(
                     transa, transb, m, n, k, strideA, strideB, strideC,
                     batchCount, epilogue, Api::ComputeF32, Api::RealF32,
                     Api::RealF16, typeD, typeD, false)) {
        executeQuantBatched(*batched, &alpha, A, B, &beta, bias, C, epilogue,
                            nullptr, nullptr, inputC);
        return;
      }
    }
    auto params = Fallback::epilogueParams(epilogue, alpha, nullptr, nullptr,
                                           nullptr, nullptr, bias);
    params.beta = beta;
    params.inputC = inputC;
    fallback.fp16(safeVendor(), transa, transb, m, n, k, A, strideA, B, strideB,
                  C, batchCount == 1 ? static_cast<long long>(m) * n : strideC,
                  batchCount, params);
  }

  void enableQuantization(bool forceNative, bool forceVendor) {
    if (forceNative && forceVendor)
      throw std::invalid_argument("sofieBLAS: BlasOptions::forceNative and "
                                  "forceVendor are mutually exclusive");
    quantization = true;
    this->forceNative = forceNative;
    if (forceNative)
      return;
    if (forceVendor) {
      detectedCapabilities.int8Int32 = GemmMode::Vendor;
      detectedCapabilities.fp16Fp32 = GemmMode::Vendor;
      for (auto *table :
           {&detectedCapabilities.int8Int8,
            &detectedCapabilities.int8Int8VectorAlpha})
        table->fill(GemmMode::Vendor);
      for (auto *caps : std::array<Fp8Capabilities *, 4>{
               &detectedCapabilities, &detectedCapabilities.fp8E4m3E5m2,
               &detectedCapabilities.fp8E5m2E4m3,
               &detectedCapabilities.fp8E5m2E5m2})
        for (auto *table : {&caps->fp8Fp32, &caps->fp8Fp16, &caps->fp8Bf16,
                            &caps->fp8Fp8, &caps->fp8E5m2})
          table->fill(GemmMode::Vendor);
      if constexpr (!Api::Fp8E5M2PairSupported)
        for (auto *table : {&detectedCapabilities.fp8E5m2E5m2.fp8Fp32,
                            &detectedCapabilities.fp8E5m2E5m2.fp8Fp16,
                            &detectedCapabilities.fp8E5m2E5m2.fp8Bf16,
                            &detectedCapabilities.fp8E5m2E5m2.fp8Fp8,
                            &detectedCapabilities.fp8E5m2E5m2.fp8E5m2})
          table->fill(GemmMode::Native);
      if constexpr (!(requires { Api::PtrModeAlphaDeviceVectorBetaHost; }))
        detectedCapabilities.int8Int8VectorAlpha.fill(
            GemmMode::Vendor_withExtendedEpilogue);
      return;
    }
    detectCapabilities();
  }

  void detectCapabilities() {
    constexpr std::size_t m = 32, n = 32, k = 32;
    const std::pair<std::size_t, std::size_t> shapeA{k, m}, shapeB{k, n},
        shapeC{m, n};
    constexpr Epilogue epilogues[] = {Epilogue::Default,  Epilogue::Bias,
                                      Epilogue::ReluBias, Epilogue::GeluBias,
                                      Epilogue::Relu,     Epilogue::Gelu};
    const auto host = alpaka::getDevByIdx(alpaka::PlatformCpu{}, 0);
    auto upload = [&](const auto &hostVector) {
      using T = typename std::decay_t<decltype(hostVector)>::value_type;
      auto deviceBuffer = alpaka::allocAsyncBufIfSupported<T, std::size_t>(
          m_queue, hostVector.size());
      alpaka::memcpy(
          m_queue, deviceBuffer,
          alpaka::createView(host, hostVector.data(), hostVector.size()));
      alpaka::wait(m_queue);
      return deviceBuffer;
    };
    auto download = [&](auto &deviceBuffer, auto &hostVector) {
      auto view =
          alpaka::createView(host, hostVector.data(), hostVector.size());
      alpaka::memcpy(m_queue, view, deviceBuffer);
      alpaka::wait(m_queue);
    };
    auto reset = [&](auto &deviceBuffer, const auto &hostVector) {
      alpaka::memcpy(
          m_queue, deviceBuffer,
          alpaka::createView(host, hostVector.data(), hostVector.size()));
    };

    std::vector<int> inputA(k * m), inputB(k * n), hostReferenceProduct(m * n);
    std::vector<float> alphas(m), bias(m);
    for (std::size_t i = 0; i < inputA.size(); ++i)
      inputA[i] = static_cast<int>(i * 5 % 7) - 3;
    for (std::size_t i = 0; i < inputB.size(); ++i)
      inputB[i] = static_cast<int>(i * 3 % 5) - 2;
    for (std::size_t i = 0; i < m; ++i) {
      alphas[i] = 0.125f * static_cast<float>(i % 4 + 2);
      bias[i] = -4.f + 0.5f * static_cast<float>(i % 16);
    }
    for (std::size_t j = 0; j < n; ++j)
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t p = 0; p < k; ++p)
          hostReferenceProduct[j * m + i] +=
              inputA[i * k + p] * inputB[j * k + p];

    std::vector<std::int8_t> inputA8(inputA.begin(), inputA.end()),
        inputB8(inputB.begin(), inputB.end());
    const std::vector<std::int32_t> poison32(m * n, -77);
    std::vector<std::int32_t> actual32(m * n);
    auto deviceA8 = upload(inputA8);
    auto deviceB8 = upload(inputB8);
    auto deviceC32 = upload(poison32);
    {
      const std::int32_t one = 1, zero = 0;
      const bool vendorRan = executeMatmul(
          Api::OpT, Api::OpN, Api::EpilogueDefault, &one,
          alpaka::getPtrNative(deviceA8), alpaka::getPtrNative(deviceB8), &zero,
          alpaka::getPtrNative(deviceC32), alpaka::getPtrNative(deviceC32),
          nullptr, shapeA, shapeB, shapeC, 0, 0, Api::ComputeI32, Api::RealI32,
          Api::RealI8, Api::RealI32, Api::RealF32, false, false);
      if (vendorRan)
        download(deviceC32, actual32);
      detectedCapabilities.int8Int32 =
          vendorRan && std::equal(actual32.begin(), actual32.end(),
                                  hostReferenceProduct.begin())
              ? GemmMode::Vendor
              : GemmMode::Native;
    }

    std::vector<__half> inputAHalf(inputA.size()), inputBHalf(inputB.size());
    for (std::size_t i = 0; i < inputA.size(); ++i)
      inputAHalf[i] = static_cast<__half>(static_cast<float>(inputA[i]));
    for (std::size_t i = 0; i < inputB.size(); ++i)
      inputBHalf[i] = static_cast<__half>(static_cast<float>(inputB[i]));
    const std::vector<float> poisonF(m * n, -77.f);
    std::vector<float> actualF(m * n);
    auto deviceAHalf = upload(inputAHalf);
    auto deviceBHalf = upload(inputBHalf);
    auto deviceCFloat = upload(poisonF);
    {
      const float one = 1.f, zero = 0.f;
      const bool vendorRan = executeMatmul(
          Api::OpT, Api::OpN, Api::EpilogueDefault, &one,
          alpaka::getPtrNative(deviceAHalf), alpaka::getPtrNative(deviceBHalf),
          &zero, alpaka::getPtrNative(deviceCFloat),
          alpaka::getPtrNative(deviceCFloat), nullptr, shapeA, shapeB, shapeC,
          0, 0, Api::ComputeF32, Api::RealF32, Api::RealF16, Api::RealF32,
          Api::RealF32, false, false);
      bool matchesReference = vendorRan;
      if (vendorRan) {
        download(deviceCFloat, actualF);
        for (std::size_t element = 0; element < m * n && matchesReference;
             ++element)
          matchesReference =
              std::abs(actualF[element] -
                       static_cast<float>(hostReferenceProduct[element])) <=
              1e-3f * (1.f + std::abs(static_cast<float>(
                                 hostReferenceProduct[element])));
      }
      detectedCapabilities.fp16Fp32 =
          matchesReference ? GemmMode::Vendor : GemmMode::Native;
    }

    const std::vector<std::int8_t> poison8(m * n, std::int8_t{-77});
    std::vector<std::int8_t> actual8(m * n);
    auto deviceAlphas = upload(alphas);
    auto deviceBias = upload(bias);
    auto deviceC8 = upload(poison8);
    for (bool vector : {false, true}) {
      auto &table = vector ? detectedCapabilities.int8Int8VectorAlpha
                           : detectedCapabilities.int8Int8;
      table.fill(extendedEpilogueMode(detectedCapabilities.int8Int32));
      if constexpr (!(requires { Api::PtrModeAlphaDeviceVectorBetaHost; }))
        if (vector)
          continue;
      for (Epilogue epilogue : epilogues) {
        reset(deviceC8, poison8);
        const float alpha = 0.5f, beta = 0.f;
        if (!executeMatmul(
                Api::OpT, Api::OpN, toApiEpilogue(epilogue),
                vector ? static_cast<const void *>(
                             alpaka::getPtrNative(deviceAlphas))
                       : static_cast<const void *>(&alpha),
                alpaka::getPtrNative(deviceA8), alpaka::getPtrNative(deviceB8),
                &beta, alpaka::getPtrNative(deviceC8),
                alpaka::getPtrNative(deviceC8),
                alpaka::getPtrNative(deviceBias), shapeA, shapeB, shapeC, 0, 0,
                Api::ComputeI32, Api::RealF32, Api::RealI8, Api::RealI8,
                Api::RealF32, vector, false))
          continue;
        download(deviceC8, actual8);
        const bool geluEpilogue =
            epilogue == Epilogue::GeluBias || epilogue == Epilogue::Gelu;
        bool matchesReference = true;
        for (std::size_t element = 0; element < m * n && matchesReference;
             ++element) {
          const std::size_t i = element % m;
          const float unrounded = applyEpilogue(
              (vector ? alphas[i] : alpha) *
                  static_cast<float>(hostReferenceProduct[element]),
              bias[i], epilogue);
          const int expected = static_cast<int>(
              std::min(127.f, std::max(-128.f, std::nearbyint(unrounded))));
          const int difference =
              std::abs(static_cast<int>(actual8[element]) - expected);
          const float distanceToTie =
              std::abs(unrounded - std::floor(unrounded) - 0.5f);
          matchesReference = difference == 0 ||
                             (geluEpilogue && difference == 1 &&
                              distanceToTie > 0.f && distanceToTie <= 1e-3f);
        }
        if (matchesReference)
          table[epilogue] = GemmMode::Vendor;
      }
    }

    auto detectFp8 = [&]<typename TA, typename TB>() {
      using Bf16 = typename Api::Bf16;
      auto &caps = fp8Capabilities<TA, TB>();
      std::vector<TA> inputAFp8(inputA.size());
      std::vector<TB> inputBFp8(inputB.size());
      for (std::size_t i = 0; i < inputA.size(); ++i)
        inputAFp8[i] = static_cast<TA>(static_cast<float>(inputA[i]));
      for (std::size_t i = 0; i < inputB.size(); ++i)
        inputBFp8[i] = static_cast<TB>(static_cast<float>(inputB[i]));
      std::vector<Bf16> biasBf16(m);
      for (std::size_t i = 0; i < m; ++i)
        biasBf16[i] = static_cast<Bf16>(bias[i]);
      const std::vector<float> scales{0.5f, 2.f};
      auto deviceAFp8 = upload(inputAFp8);
      auto deviceBFp8 = upload(inputBFp8);
      auto deviceBiasBf16 = upload(biasBf16);
      auto deviceScales = upload(scales);
      const float *scaleA = alpaka::getPtrNative(deviceScales);
      const float *scaleB = scaleA + 1;
      for (auto *table : {&caps.fp8Fp32, &caps.fp8Fp16, &caps.fp8Bf16,
                          &caps.fp8Fp8, &caps.fp8E5m2})
        table->fill(std::is_same_v<TA, typename Api::Fp8E4M3> &&
                            std::is_same_v<TB, typename Api::Fp8E4M3>
                        ? extendedEpilogueMode(detectedCapabilities.fp16Fp32)
                        : GemmMode::Native);
      if constexpr (!fp8PairSupported<TA, TB>)
        return;
      for (Epilogue epilogue : epilogues) {
        reset(deviceCFloat, poisonF);
        const float alpha = 0.25f, beta = 0.f;
        if (!executeMatmulWithScale(
                Api::OpT, Api::OpN, toApiEpilogue(epilogue), &alpha,
                alpaka::getPtrNative(deviceAFp8),
                alpaka::getPtrNative(deviceBFp8), &beta,
                alpaka::getPtrNative(deviceCFloat),
                alpaka::getPtrNative(deviceCFloat),
                alpaka::getPtrNative(deviceBiasBf16), shapeA, shapeB, shapeC, 0,
                0, Api::ComputeF32, Api::RealF32, fp8InputType<TA>(),
                Api::RealF32, Api::RealBF16, scaleA, scaleB, nullptr, false,
                false, fp8InputType<TB>()))
          continue;
        download(deviceCFloat, actualF);
        bool matchesReference = true;
        for (std::size_t element = 0; element < m * n && matchesReference;
             ++element) {
          const float expected =
              applyEpilogue(alpha * scales[0] * scales[1] *
                                static_cast<float>(hostReferenceProduct[element]),
                            bias[element % m], epilogue);
          matchesReference = std::abs(actualF[element] - expected) <=
                             1e-3f * (1.f + std::abs(expected));
        }
        if (!matchesReference)
          continue;
        caps.fp8Fp32[epilogue] = GemmMode::Vendor;
        const auto apiEpilogue = toApiEpilogue(epilogue);
        for (auto [typeD, table] :
             {std::pair{Api::RealF16, &caps.fp8Fp16},
              std::pair{Api::RealBF16, &caps.fp8Bf16},
              std::pair{Api::RealF8E4M3, &caps.fp8Fp8},
              std::pair{Api::RealF8E5M2, &caps.fp8E5m2}})
          if (getOrComputeAlgo(Api::OpT, Api::OpN, apiEpilogue, shapeA, shapeB,
                               shapeC, 0, 0, Api::ComputeF32, Api::RealF32,
                               fp8InputType<TA>(), typeD, Api::RealBF16, false,
                               false, fp8InputType<TB>()))
            (*table)[epilogue] = GemmMode::Vendor;
      }
    };
    using E4M3 = typename Api::Fp8E4M3;
    using E5M2 = typename Api::Fp8E5M2;
    detectFp8.template operator()<E4M3, E4M3>();
    detectFp8.template operator()<E4M3, E5M2>();
    detectFp8.template operator()<E5M2, E4M3>();
    detectFp8.template operator()<E5M2, E5M2>();
    algoCache.clear();
    lruOrder.clear();
  }

  // the shared body of the quantized strided-batched multiplies, on the cached
  // entry of the configuration (getOrComputeQuantBatched); the bias is shared
  // by the batches and the scales of A and B are set for fp8
  void executeQuantBatched(QuantBatchedEntry &batchedEntry, const void *alpha,
                           const void *A, const void *B, const void *beta,
                           const void *bias, void *C, Epilogue epilogue,
                           const float *scaleA = nullptr,
                           const float *scaleB = nullptr,
                           const void *inputC = nullptr) {
    auto &descEntry = *batchedEntry.descEntry;
    if (bias && usesBias(toApiEpilogue(epilogue))) {
      patchPtr(descEntry, Api::DescBiasPtr, &DescEntry::bias, bias);
      patchBiasStride(descEntry, 0);
    }
    patchScales(descEntry, scaleA, scaleB, nullptr);
    SOFIEBLAS_CHECK_LT(Api::matmul(
        ltHandle, descEntry.descriptor, alpha, A, batchedEntry.layoutA, B,
        batchedEntry.layoutB, beta, inputC ? inputC : C, batchedEntry.layoutC,
        C, batchedEntry.layoutD, &batchedEntry.heuristicResult.algo,
        deviceWorkspace, workspaceSize, stream));
  }
};
