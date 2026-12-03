
// shared test for CUDA/HIP

template <typename TTag>
static void runGpuTests(BlasOptions options = {.quantization = true}) {
  std::cout << "\n=== " << __PRETTY_FUNCTION__
            << (options.forceNative ? " (native kernels)" : "") << " ===\n";

  using Acc = alpaka::TagToAcc<TTag, Dim1D, Idx>;
  using DevAcc = alpaka::Dev<Acc>;
  using PlatformAcc = alpaka::Platform<Acc>;

  PlatformAcc platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<DevAcc, alpaka::NonBlocking> queue{dev};
  sofieBLAS<TTag> blas(queue, options);

  alpaka::PlatformCpu hostPlatform{};
  auto hostDev = alpaka::getDevByIdx(hostPlatform, 0u);

  constexpr int M = 4, N = 3, K = 5;

  auto hA = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * K));
  auto hB = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(K * N));
  auto hC = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * N));
  auto hBias = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * N));

  float *A = alpaka::getPtrNative(hA);
  float *B = alpaka::getPtrNative(hB);
  float *bias = alpaka::getPtrNative(hBias);

  fillSeq(A, M * K);
  fillSeq(B, K * N, 1.f, 0.5f);
  fillVal(bias, M * N, 0.f);

  auto dA = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * K));
  auto dB = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(K * N));
  auto dC = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N));
  auto dBias =
      alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N));

  alpaka::memcpy(queue, dA, hA);
  alpaka::memcpy(queue, dB, hB);
  alpaka::memcpy(queue, dBias, hBias);
  alpaka::wait(queue);

  std::vector<float> ref(M * N);
  float *C = alpaka::getPtrNative(hC);

  auto verify = [&](const std::string &name) {
    alpaka::memcpy(queue, hC, dC);
    alpaka::wait(queue);
    checkClose(C, ref.data(), M * N, name);
  };

  // ---- matmul NN ----
  blas.addOperationConfig(M, N, K, ldaFor('N', M, K), ldbFor('N', K, N), M, 'N',
                          'N', Epilogue::Default);
  std::fill(ref.begin(), ref.end(), 0.f);
  refMatmul(ref.data(), A, B, M, N, K, 1.f, 0.f, false, false);
  blas.matmul('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dC);
  verify("matmul NN");

  // ---- matmul TN ----
  {
    auto hAt = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(K * M));
    float *At = alpaka::getPtrNative(hAt);
    fillSeq(At, K * M);
    auto dAt =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(K * M));
    alpaka::memcpy(queue, dAt, hAt);
    alpaka::wait(queue);
    blas.addOperationConfig(M, N, K, ldaFor('T', M, K), ldbFor('N', K, N), M,
                            'T', 'N', Epilogue::Default);
    std::fill(ref.begin(), ref.end(), 0.f);
    refMatmul(ref.data(), At, B, M, N, K, 1.f, 0.f, true, false);
    blas.matmul('T', 'N', M, N, K, 1.f, dAt, dB, 0.f, dC);
    verify("matmul TN");
  }

  // ---- matmul NT ----
  {
    auto hBt = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(N * K));
    float *Bt = alpaka::getPtrNative(hBt);
    fillSeq(Bt, N * K, 1.f, 0.5f);
    auto dBt =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(N * K));
    alpaka::memcpy(queue, dBt, hBt);
    alpaka::wait(queue);
    blas.addOperationConfig(M, N, K, ldaFor('N', M, K), ldbFor('T', K, N), M,
                            'N', 'T', Epilogue::Default);
    std::fill(ref.begin(), ref.end(), 0.f);
    refMatmul(ref.data(), A, Bt, M, N, K, 1.f, 0.f, false, true);
    blas.matmul('N', 'T', M, N, K, 1.f, dA, dBt, 0.f, dC);
    verify("matmul NT");
  }

  // ---- matmul alpha=2.5 ----
  std::fill(ref.begin(), ref.end(), 0.f);
  refMatmul(ref.data(), A, B, M, N, K, 2.5f, 0.f, false, false);
  blas.matmul('N', 'N', M, N, K, 2.5f, dA, dB, 0.f, dC);
  verify("matmul alpha=2.5");

  // ---- gemm NN beta=0 ----
  fillSeq(bias, M * N, 0.1f, 0.1f);
  alpaka::memcpy(queue, dBias, hBias);
  alpaka::wait(queue);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemm(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  blas.gemm('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBias, dC);
  verify("gemm NN beta=0");

  // ---- gemm NN beta=1 ----
  // D_in = bias, so result = A*B + 1*bias_matrix + bias_vec
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemm(ref.data(), A, B, bias, M, N, K, 1.f, 1.f, false, false);
  blas.gemm('N', 'N', M, N, K, 1.f, dA, dB, 1.f, dBias, dC);
  verify("gemm NN beta=1");

  // ---- gemm TN ----
  {
    auto hAt = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(K * M));
    float *At = alpaka::getPtrNative(hAt);
    fillSeq(At, K * M);
    auto dAt =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(K * M));
    alpaka::memcpy(queue, dAt, hAt);
    alpaka::wait(queue);
    blas.addOperationConfig(M, N, K, ldaFor('T', M, K), ldbFor('N', K, N), M,
                            'T', 'N', Epilogue::Bias);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemm(ref.data(), At, B, bias, M, N, K, 1.f, 0.f, true, false);
    blas.gemm('T', 'N', M, N, K, 1.f, dAt, dB, 0.f, dBias, dC);
    verify("gemm TN");
  }

  // ---- gemmrelu: all-positive (relu is identity) ----
  {
    auto hAp = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * K));
    auto hBp = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(K * N));
    auto hBiasz =
        alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * N));
    float *Ap = alpaka::getPtrNative(hAp);
    float *Bp = alpaka::getPtrNative(hBp);
    fillSeq(Ap, M * K, 0.1f, 0.1f);
    fillSeq(Bp, K * N, 0.1f, 0.1f);
    fillVal(alpaka::getPtrNative(hBiasz), M * N, 0.f);
    auto dAp =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * K));
    auto dBp =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(K * N));
    auto dBiasz =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N));
    alpaka::memcpy(queue, dAp, hAp);
    alpaka::memcpy(queue, dBp, hBp);
    alpaka::memcpy(queue, dBiasz, hBiasz);
    alpaka::wait(queue);
    blas.addOperationConfig(M, N, K, M, K, M, 'N', 'N', Epilogue::ReluBias);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemmRelu(ref.data(), Ap, Bp, alpaka::getPtrNative(hBiasz), M, N, K, 1.f,
                0.f, false, false);
    blas.gemmrelu('N', 'N', M, N, K, 1.f, dAp, dBp, 0.f, dBiasz, dC);
    verify("gemmrelu all-positive");
  }

  // ---- gemmrelu: alpha=-1 forces negatives -> clamped to zero ----
  {
    auto hBiasz =
        alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * N));
    fillVal(alpaka::getPtrNative(hBiasz), M * N, 0.f);
    auto dBiasz =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N));
    alpaka::memcpy(queue, dBiasz, hBiasz);
    alpaka::wait(queue);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemmRelu(ref.data(), A, B, alpaka::getPtrNative(hBiasz), M, N, K, -1.f,
                0.f, false, false);
    blas.gemmrelu('N', 'N', M, N, K, -1.f, dA, dB, 0.f, dBiasz, dC);
    verify("gemmrelu alpha=-1 (clamped)");
  }

  // ---- gemmrelu with mixed bias ----
  fillSeq(bias, M * N, -5.f, 2.f);
  alpaka::memcpy(queue, dBias, hBias);
  alpaka::wait(queue);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmRelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  blas.gemmrelu('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBias, dC);
  verify("gemmrelu with mixed bias");

  // ---- gemmgelu NN ----
  fillVal(bias, M * N, 0.f);
  alpaka::memcpy(queue, dBias, hBias);
  alpaka::wait(queue);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmGelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  blas.gemmgelu('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBias, dC);
  verify("gemmgelu NN");

  // ---- gemmgelu with bias ----
  fillSeq(bias, M * N, -2.f, 0.5f);
  alpaka::memcpy(queue, dBias, hBias);
  alpaka::wait(queue);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmGelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  blas.gemmgelu('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBias, dC);
  verify("gemmgelu with bias");

  // ---- edge: zero A ----
  {
    auto hZero = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * K));
    fillVal(alpaka::getPtrNative(hZero), M * K, 0.f);
    auto dZero =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * K));
    alpaka::memcpy(queue, dZero, hZero);
    alpaka::wait(queue);
    std::fill(ref.begin(), ref.end(), 0.f);
    blas.matmul('N', 'N', M, N, K, 1.f, dZero, dB, 0.f, dC);
    verify("matmul zero-A");
  }

  // ---- leading dimensions larger than the number of rows ----
  {
    // A and B are stored in buffers with padded columns (lda = M + 3, ldb =
    // K + 2); the transposed A has K rows and so ld = K + 1
    fillSeq(bias, M * N, -3.f, 1.f);
    alpaka::memcpy(queue, dBias, hBias);
    alpaka::wait(queue);

    struct Case {
      char transA;
      unsigned lda, ldb;
    };
    for (Case c : {Case{'N', M + 3, K + 2}, Case{'T', K + 1, K + 2},
                   Case{'N', M, K + 2}}) {
      const bool tA = c.transA == 'T';
      const int rowsA = tA ? K : M;
      const int colsA = tA ? M : K;
      std::vector<float> At(M * K);
      fillSeq(At.data(), M * K, 0.3f, 0.2f);
      auto pA = padColMajor(At.data(), rowsA, colsA, c.lda);
      auto pB = padColMajor(B, K, N, c.ldb);
      auto hPA = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(pA.size()));
      auto hPB = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(pB.size()));
      std::copy(pA.begin(), pA.end(), alpaka::getPtrNative(hPA));
      std::copy(pB.begin(), pB.end(), alpaka::getPtrNative(hPB));
      auto dPA = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(pA.size()));
      auto dPB = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(pB.size()));
      alpaka::memcpy(queue, dPA, hPA);
      alpaka::memcpy(queue, dPB, hPB);
      alpaka::wait(queue);
      const std::string tag =
          std::string(1, c.transA) + "N lda=" + std::to_string(c.lda) +
          " ldb=" + std::to_string(c.ldb);

      std::fill(ref.begin(), ref.end(), 0.f);
      refMatmul(ref.data(), At.data(), B, M, N, K, 1.f, 0.f, tA, false);
      blas.matmul(c.transA, 'N', M, N, K, 1.f, dPA, c.lda, dPB, c.ldb, 0.f, dC);
      verify("matmul " + tag);

      refGemm(ref.data(), At.data(), B, bias, M, N, K, 1.f, 0.f, tA, false);
      blas.gemm(c.transA, 'N', M, N, K, 1.f, dPA, c.lda, dPB, c.ldb, 0.f,
                dBias, dC);
      verify("gemm " + tag);

      refGemmRelu(ref.data(), At.data(), B, bias, M, N, K, 1.f, 0.f, tA, false);
      blas.gemmrelu(c.transA, 'N', M, N, K, 1.f, dPA, c.lda, dPB, c.ldb, 0.f,
                    dBias, dC);
      verify("gemmrelu " + tag);

      refGemmGelu(ref.data(), At.data(), B, bias, M, N, K, 1.f, 0.f, tA, false);
      blas.gemmgelu(c.transA, 'N', M, N, K, 1.f, dPA, c.lda, dPB, c.ldb, 0.f,
                    dBias, dC);
      verify("gemmgelu " + tag);
    }

    // a leading dimension smaller than the rows is rejected
    bool threw = false;
    try {
      blas.matmul('N', 'N', M, N, K, 1.f, dA, static_cast<unsigned>(M - 1), dB,
                  static_cast<unsigned>(K), 0.f, dC);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (threw)
      std::cout << "  PASS  matmul lda < rows throws\n";
    else {
      std::cerr << "  FAIL [matmul lda < rows throws]\n";
      ++gFailures;
    }
  }

  // ---- batched multiply with a fused epilogue ----
  {
    // A (M x K, lda = M + 2) is shared by the batches or B (K x N) is, the
    // bias is per batch or shared
    constexpr int BATCH = 3, LDA = M + 2;
    struct Case {
      bool sharedA;
      long long strideBias;
      Epilogue epilogue;
      const char *name;
    };
    for (Case c : {Case{true, M, Epilogue::Bias, "A shared, bias per batch"},
                   Case{true, M, Epilogue::ReluBias, "A shared, relu"},
                   Case{true, 0, Epilogue::GeluBias, "A shared, gelu"},
                   Case{true, 0, Epilogue::Gelu, "A shared, gelu no bias"},
                   Case{false, 0, Epilogue::ReluBias, "B shared, relu"},
                   Case{false, M, Epilogue::Bias, "B shared, bias per batch"}}) {
      const long long strideA = c.sharedA ? 0 : LDA * K;
      const long long strideB = c.sharedA ? K * N : 0;
      std::vector<float> hostA(LDA * K * (c.sharedA ? 1 : BATCH), 99.f);
      std::vector<float> denseA(M * K * (c.sharedA ? 1 : BATCH));
      fillSeq(denseA.data(), static_cast<int>(denseA.size()), -1.f, 0.3f);
      for (size_t b = 0; b < (c.sharedA ? 1u : BATCH); ++b)
        for (int p = 0; p < K; ++p)
          for (int i = 0; i < M; ++i)
            hostA[b * LDA * K + p * LDA + i] = denseA[b * M * K + p * M + i];
      std::vector<float> hostB(K * N * (c.sharedA ? BATCH : 1));
      fillSeq(hostB.data(), static_cast<int>(hostB.size()), -2.f, 0.2f);
      std::vector<float> hostBias(M * BATCH);
      fillSeq(hostBias.data(), static_cast<int>(hostBias.size()), -1.5f, 0.4f);

      auto upload = [&](const std::vector<float> &v) {
        auto h = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(v.size()));
        std::copy(v.begin(), v.end(), alpaka::getPtrNative(h));
        auto d = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(v.size()));
        alpaka::memcpy(queue, d, h);
        alpaka::wait(queue);
        return d;
      };
      auto dBA = upload(hostA);
      auto dBB = upload(hostB);
      auto dBBias = upload(hostBias);
      auto dBC = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N * BATCH));

      std::vector<float> refB(M * N * BATCH);
      refBatchedEpilogue(refB.data(), denseA.data(), M, strideA ? M * K : 0,
                         hostB.data(), strideB, hostBias.data(), c.strideBias,
                         M, N, K, BATCH, c.epilogue);
      // the reference reads the dense A, the call the padded one
      blas.gemmStridedBatched('N', 'N', M, N, K, 1.f,
                              alpaka::getPtrNative(dBA), LDA, strideA,
                              alpaka::getPtrNative(dBB), K, strideB, 0.f,
                              alpaka::getPtrNative(dBC), M, M * N, BATCH,
                              c.epilogue, alpaka::getPtrNative(dBBias),
                              c.strideBias);
      auto hBC = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(M * N * BATCH));
      alpaka::memcpy(queue, hBC, dBC);
      alpaka::wait(queue);
      const float atol = 1e-4f;
      checkClose(alpaka::getPtrNative(hBC), refB.data(), M * N * BATCH,
                 std::string("gemmStridedBatched epilogue: ") + c.name, 1e-4f,
                 atol);
    }
  }

  // ---- int8 matmul ----
  {
    constexpr int MI = 8, NI = 4, KI = 8;

    auto hAi =
        alpaka::allocBuf<int8_t, Idx>(hostDev, static_cast<Idx>(MI * KI));
    auto hBi =
        alpaka::allocBuf<int8_t, Idx>(hostDev, static_cast<Idx>(KI * NI));
    auto hCi =
        alpaka::allocBuf<int32_t, Idx>(hostDev, static_cast<Idx>(MI * NI));
    int8_t *Ai = alpaka::getPtrNative(hAi);
    int8_t *Bi = alpaka::getPtrNative(hBi);
    int32_t *Ci = alpaka::getPtrNative(hCi);
    fillSeqI8(Ai, MI * KI, 1, 1);
    fillSeqI8(Bi, KI * NI, -2, 1);

    auto dAi =
        alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(MI * KI));
    auto dBi =
        alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(KI * NI));
    auto dCi =
        alpaka::allocAsyncBuf<int32_t, Idx>(queue, static_cast<Idx>(MI * NI));
    alpaka::memcpy(queue, dAi, hAi);
    alpaka::memcpy(queue, dBi, hBi);
    alpaka::wait(queue);

    std::vector<int32_t> refI8(MI * NI);

    auto verifyI8 = [&](const std::string &name) {
      alpaka::memcpy(queue, hCi, dCi);
      alpaka::wait(queue);
      checkEqual(Ci, refI8.data(), MI * NI, name);
    };

    // ---- int8 matmul NN ----
    refMatmulI8(refI8.data(), Ai, Bi, MI, NI, KI, false, false);
    blas.int8Matmul('N', 'N', MI, NI, KI, dAi, dBi, dCi);
    verifyI8("int8Matmul NN");

    // ---- int8 matmul TN ----
    {
      auto hAit =
          alpaka::allocBuf<int8_t, Idx>(hostDev, static_cast<Idx>(KI * MI));
      int8_t *Ait = alpaka::getPtrNative(hAit);
      fillSeqI8(Ait, KI * MI, 1, 1);
      auto dAit =
          alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(KI * MI));
      alpaka::memcpy(queue, dAit, hAit);
      alpaka::wait(queue);
      refMatmulI8(refI8.data(), Ait, Bi, MI, NI, KI, true, false);
      blas.int8Matmul('T', 'N', MI, NI, KI, dAit, dBi, dCi);
      verifyI8("int8Matmul TN");
    }

    // ---- int8 matmul: zero A ----
    {
      auto hZero =
          alpaka::allocBuf<int8_t, Idx>(hostDev, static_cast<Idx>(MI * KI));
      int8_t *Zero = alpaka::getPtrNative(hZero);
      std::fill(Zero, Zero + MI * KI, int8_t{0});
      auto dZero = alpaka::allocAsyncBuf<int8_t, Idx>(
          queue, static_cast<Idx>(MI * KI));
      alpaka::memcpy(queue, dZero, hZero);
      alpaka::wait(queue);
      std::fill(refI8.begin(), refI8.end(), 0);
      blas.int8Matmul('N', 'N', MI, NI, KI, dZero, dBi, dCi);
      verifyI8("int8Matmul zero-A");
    }
  }
}

template <typename TTag>
static void runGpuDynamicShapeTests() {
  std::cout << "\n=== " << __PRETTY_FUNCTION__ << " ===\n";

  using Acc = alpaka::TagToAcc<TTag, Dim1D, Idx>;
  using DevAcc = alpaka::Dev<Acc>;
  using PlatformAcc = alpaka::Platform<Acc>;

  PlatformAcc platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<DevAcc, alpaka::NonBlocking> queue{dev};

  alpaka::PlatformCpu hostPlatform{};
  auto hostDev = alpaka::getDevByIdx(hostPlatform, 0u);

  // M0 is the construction-time size given to addOperationConfig; the buffers
  // hold MCAP rows so sizes above M0 are exercised too.
  constexpr int MCAP = 96, M0 = 64, N = 3, K = 5;

  auto hA = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(MCAP * K));
  auto hB = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(K * N));
  auto hC = alpaka::allocBuf<float, Idx>(hostDev, static_cast<Idx>(MCAP * N));
  float *A = alpaka::getPtrNative(hA);
  float *B = alpaka::getPtrNative(hB);
  float *C = alpaka::getPtrNative(hC);
  fillSeq(A, MCAP * K, 0.5f, 0.25f);
  fillSeq(B, K * N, 1.f, 0.5f);

  auto dA =
      alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(MCAP * K));
  auto dB = alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(K * N));
  auto dC =
      alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(MCAP * N));
  alpaka::memcpy(queue, dA, hA);
  alpaka::memcpy(queue, dB, hB);
  alpaka::wait(queue);

  // One instance serving sizes never passed to addOperationConfig (issue #10),
  // including m=1 and a size above the construction-time one.
  sofieBLAS<TTag> blas(queue);
  blas.addOperationConfig(M0, N, K, ldaFor('N', M0, K), ldbFor('N', K, N), M0,
                          'N', 'N', Epilogue::Default);

  std::vector<float> ref;
  auto runAt = [&](int m, const std::string &name) {
    ref.assign(static_cast<std::size_t>(m) * N, 0.f);
    refMatmul(ref.data(), A, B, m, N, K, 1.f, 0.f, false, false);
    blas.matmul('N', 'N', static_cast<unsigned>(m), static_cast<unsigned>(N),
                static_cast<unsigned>(K), 1.f, dA, dB, 0.f, dC);
    alpaka::memcpy(queue, hC, dC);
    alpaka::wait(queue);
    checkClose(C, ref.data(), m * N, name);
  };

  for (int m : {M0, 37, 8, 51, 1, M0, MCAP})
    runAt(m, "dynamic m=" + std::to_string(m));

  // Generated code calls the raw-pointer overloads; one call keeps them
  // compiled and resolving to the right overload.
  ref.assign(static_cast<std::size_t>(45) * N, 0.f);
  refMatmul(ref.data(), A, B, 45, N, K, 1.f, 0.f, false, false);
  blas.matmul('N', 'N', 45u, static_cast<unsigned>(N), static_cast<unsigned>(K),
              1.f, alpaka::getPtrNative(dA), alpaka::getPtrNative(dB), 0.f,
              alpaka::getPtrNative(dC));
  alpaka::memcpy(queue, hC, dC);
  alpaka::wait(queue);
  checkClose(C, ref.data(), 45 * N, "dynamic raw pointers m=45");

  // 32 distinct sizes through a cache limited to 8 entries.
  {
    sofieBLAS<TTag> capped(queue, 8);
    capped.addOperationConfig(M0, N, K, ldaFor('N', M0, K), ldbFor('N', K, N),
                              M0, 'N', 'N', Epilogue::Default);
    float worst = 0.f;
    for (int m = M0 + 1; m <= MCAP; ++m) {
      ref.assign(static_cast<std::size_t>(m) * N, 0.f);
      refMatmul(ref.data(), A, B, m, N, K, 1.f, 0.f, false, false);
      capped.matmul('N', 'N', static_cast<unsigned>(m),
                    static_cast<unsigned>(N), static_cast<unsigned>(K), 1.f, dA,
                    dB, 0.f, dC);
      alpaka::memcpy(queue, hC, dC);
      alpaka::wait(queue);
      for (std::size_t i = 0; i < ref.size(); ++i)
        worst = std::max(worst, std::abs(C[i] - ref[i]));
    }
    if (capped.algoCacheSize() <= 8 && worst < 1e-3f) {
      std::cout << "  PASS  cache limit honoured\n";
    } else {
      std::cerr << "  FAIL [cache limit honoured] "
                << capped.algoCacheSize() << " entries, worst err " << worst
                << "\n";
      ++gFailures;
    }
  }
}

// fp16, bf16 and int8-output GEMMs
template <typename TTag>
static void
runGpuLowPrecisionTests(BlasOptions options = {.quantization = true}) {
  std::cout << "\n=== " << __PRETTY_FUNCTION__
            << (options.forceNative ? " (native kernels)" : "") << " ===\n";

  using Acc = alpaka::TagToAcc<TTag, Dim1D, Idx>;
  using DevAcc = alpaka::Dev<Acc>;
  using PlatformAcc = alpaka::Platform<Acc>;

  PlatformAcc platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<DevAcc, alpaka::NonBlocking> queue{dev};
  sofieBLAS<TTag> blas(queue, options);

  alpaka::PlatformCpu hostPlatform{};
  auto hostDev = alpaka::getDevByIdx(hostPlatform, 0u);

  // copy a host vector into a new device buffer
  auto upload = [&](const auto &v) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    auto h = alpaka::allocBuf<T, Idx>(hostDev, static_cast<Idx>(v.size()));
    std::copy(v.begin(), v.end(), alpaka::getPtrNative(h));
    auto d = alpaka::allocAsyncBuf<T, Idx>(queue, static_cast<Idx>(v.size()));
    alpaka::memcpy(queue, d, h);
    alpaka::wait(queue);
    return d;
  };
  auto download = [&](auto &d, int n) {
    using T = std::remove_pointer_t<decltype(alpaka::getPtrNative(d))>;
    auto h = alpaka::allocBuf<T, Idx>(hostDev, static_cast<Idx>(n));
    alpaka::memcpy(queue, h, d);
    alpaka::wait(queue);
    return std::vector<T>(alpaka::getPtrNative(h), alpaka::getPtrNative(h) + n);
  };

  // ---- fp16: transposes, alpha and beta, epilogues ----
  {
    // multiples of 0.25 below 16: exact in half, and every sum is exact in float
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N), bias(M), C0(M * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    fillSeq(bias.data(), M, -4.f, 1.f);
    fillSeq(C0.data(), M * N, 1.f, 0.25f);
    auto dA = upload(toHalf(A));
    auto dB = upload(toHalf(B));
    auto dBiasF = upload(bias);
    auto dBiasH = upload(toHalf(bias));

    struct Case {
      char transA, transB;
      float alpha, beta;
      Epilogue epilogue;
      const char *name;
    };
    for (Case c : {Case{'N', 'N', 1.f, 0.f, Epilogue::Default, "NN"},
                   Case{'T', 'N', 1.f, 0.f, Epilogue::Default, "TN"},
                   Case{'N', 'T', 1.f, 0.f, Epilogue::Default, "NT"},
                   Case{'T', 'T', 1.f, 0.f, Epilogue::Default, "TT"},
                   Case{'N', 'N', 0.5f, 1.f, Epilogue::Default,
                        "alpha=0.5 beta=1"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::ReluBias, "relu bias"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Relu, "relu"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::GeluBias, "gelu bias"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Gelu, "gelu"}}) {
      std::vector<float> ref = C0; // beta reads C
      refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, c.alpha,
                  c.beta, c.transA == 'T', c.transB == 'T', c.epilogue);
      const float tol = c.epilogue == Epilogue::GeluBias ||
                                c.epilogue == Epilogue::Gelu
                            ? 1e-4f
                            : 1e-6f;

      auto dCF = upload(C0);
      blas.matmulFp16Fp32(c.transA, c.transB, M, N, K, c.alpha, dA, dB, c.beta,
                          dBiasF, dCF, c.epilogue);
      checkClose(download(dCF, M * N).data(), ref.data(), M * N,
                 std::string("matmulFp16Fp32 ") + c.name, tol, tol);

      // a half C: the float result rounded to half
      auto dCH = upload(toHalf(C0));
      blas.matmulFp16Fp16(c.transA, c.transB, M, N, K, c.alpha, dA, dB, c.beta,
                          dBiasH, dCH, c.epilogue);
      checkClose(fromHalf(download(dCH, M * N).data(), M * N).data(),
                 fromHalf(toHalf(ref).data(), M * N).data(), M * N,
                 std::string("matmulFp16Fp16 ") + c.name, tol, tol);
    }
  }

  // ---- fp16: the sum is kept in float and rounded to half only at the end ----
  {
    // row 0 of A is 2048, 1, 1, ..., 1 and B is all ones, so the float sum is
    // 2055. Half numbers above 2048 are 2 apart, so a sum kept in half cannot
    // reach 2055; written as half, 2055 rounds to 2056.
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K, 0.f), B(K * N, 1.f), zeros(M * N, 0.f);
    A[0] = 2048.f;
    for (int p = 1; p < K; ++p)
      A[p * M] = 1.f;
    std::vector<float> ref(M * N, 0.f);
    refMatmul(ref.data(), A.data(), B.data(), M, N, K, 1.f, 0.f, false, false);
    auto dA = upload(toHalf(A));
    auto dB = upload(toHalf(B));
    auto dBiasF = upload(std::vector<float>(M, 0.f));
    auto dBiasH = upload(toHalf(std::vector<float>(M, 0.f)));

    auto dCF = upload(zeros);
    blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasF, dCF);
    checkClose(download(dCF, M * N).data(), ref.data(), M * N,
               "matmulFp16Fp32 sum kept in float (2055)", 0.f, 0.f);

    auto dCH = upload(toHalf(zeros));
    blas.matmulFp16Fp16('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasH, dCH);
    checkClose(fromHalf(download(dCH, M * N).data(), M * N).data(),
               fromHalf(toHalf(ref).data(), M * N).data(), M * N,
               "matmulFp16Fp16 rounded to half at the end (2056)", 0.f, 0.f);
  }

  // ---- fp16: a shape that is no multiple of 8, through the raw pointers ----
  {
    constexpr int M = 33, N = 17, K = 9;
    std::vector<float> A(M * K), B(K * N), bias(M), zeros(M * N, 0.f);
    for (int i = 0; i < M * K; ++i)
      A[i] = 0.5f * static_cast<float>(i % 13 - 6);
    for (int i = 0; i < K * N; ++i)
      B[i] = 0.25f * static_cast<float>(i % 7 - 3);
    fillSeq(bias.data(), M, -2.f, 0.5f);
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                false, false, Epilogue::Bias);
    auto dA = upload(toHalf(A));
    auto dB = upload(toHalf(B));
    auto dBiasF = upload(bias);
    auto dBiasH = upload(toHalf(bias));
    auto dCF = upload(zeros);
    auto dCH = upload(toHalf(zeros));

    blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                        alpaka::getPtrNative(dB), 0.f,
                        alpaka::getPtrNative(dBiasF), alpaka::getPtrNative(dCF),
                        Epilogue::Bias);
    checkClose(download(dCF, M * N).data(), ref.data(), M * N,
               "matmulFp16Fp32 33x17x9 raw pointers", 1e-6f, 1e-6f);

    blas.matmulFp16Fp16('N', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                        alpaka::getPtrNative(dB), 0.f,
                        alpaka::getPtrNative(dBiasH), alpaka::getPtrNative(dCH),
                        Epilogue::Bias);
    checkClose(fromHalf(download(dCH, M * N).data(), M * N).data(),
               fromHalf(toHalf(ref).data(), M * N).data(), M * N,
               "matmulFp16Fp16 33x17x9 raw pointers", 1e-6f, 1e-6f);
  }

  // ---- fp16: rounding where sum + C is no half number ----
  {
    // A in 256ths and B in sixteenths: every float sum is exact, but the sums
    // and sum + C need up to 23 bits, so a result rounded to half before the
    // bias differs from the one rounded once. One rounding is required,
    // except for beta 1 with a bias on the vendor path.
    constexpr int M = 16, N = 8, K = 16;
    std::vector<float> A(M * K), B(K * N), bias(M), C0(M * N);
    for (int i = 0; i < M * K; ++i)
      A[i] = static_cast<float>((i * 7 + 5) % 11 - 5) * 0.25f +
             static_cast<float>((i * 3) % 7 - 3) / 256.f;
    for (int i = 0; i < K * N; ++i)
      B[i] = static_cast<float>((i * 5 + 1) % 23 - 11) * 2.5f +
             static_cast<float>(i % 5) / 16.f;
    for (int i = 0; i < M; ++i)
      bias[i] = static_cast<float>(i % 9 - 4) * 0.5f +
                static_cast<float>((i * 5) % 7 - 3) / 32.f;
    for (int i = 0; i < M * N; ++i)
      C0[i] = static_cast<float>(i % 13 - 6) * 0.375f;
    auto dA = upload(toHalf(A));
    auto dB = upload(toHalf(B));
    auto dBiasH = upload(toHalf(bias));
    for (float beta : {0.f, 1.f})
      for (Epilogue epi : {Epilogue::Default, Epilogue::Bias}) {
        std::vector<float> ref = C0;
        refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f,
                    beta, true, false, epi);
        const std::string tag = " beta=" +
                                std::to_string(static_cast<int>(beta)) +
                                " epilogue " +
                                std::to_string(static_cast<int>(epi));
        auto dCH = upload(toHalf(C0));
        blas.matmulFp16Fp16('T', 'N', M, N, K, 1.f, dA, dB, beta, dBiasH, dCH,
                            epi);
        const auto got = fromHalf(download(dCH, M * N).data(), M * N);
        const auto once = fromHalf(toHalf(ref).data(), M * N);
        if (beta == 0.f || epi != Epilogue::Bias || options.forceNative) {
          checkClose(got.data(), once.data(), M * N,
                     "matmulFp16Fp16 fine sums rounded once" + tag, 0.f, 0.f);
          continue;
        }
        // sum + C rounded to half, then the bias added and rounded again
        std::vector<float> sumC = C0;
        refEpilogue(sumC.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f,
                    beta, true, false, Epilogue::Default);
        sumC = fromHalf(toHalf(sumC).data(), M * N);
        for (int j = 0; j < N; ++j)
          for (int i = 0; i < M; ++i)
            sumC[j * M + i] += fromHalf(toHalf({bias[i]}).data(), 1)[0];
        const auto twice = fromHalf(toHalf(sumC).data(), M * N);
        int bad = 0, differ = 0;
        for (int i = 0; i < M * N; ++i) {
          bad += got[i] != once[i] && got[i] != twice[i];
          differ += once[i] != twice[i];
        }
        if (bad == 0 && differ > 0)
          std::cout << "  PASS  matmulFp16Fp16 fine sums rounded once or C "
                       "first"
                    << tag << "\n";
        else {
          std::cerr << "  FAIL [matmulFp16Fp16 fine sums rounded once or C "
                       "first"
                    << tag << "] " << bad << " other, " << differ
                    << " where the orders differ\n";
          ++gFailures;
        }
      }
  }

  // ---- fp16: strided-batched, A shared and B per batch, then the reverse ----
  {
    // A in sixteenths and B in thirty-seconds: every float sum is exact, but
    // most need more than the 11 bits of half, so the half C is compared with
    // the exact sum rounded to half once
    constexpr int M = 32, N = 8, K = 40, BATCH = 3;
    std::vector<float> A(M * K * BATCH), B(K * N * BATCH), bias(M),
        C0(M * N * BATCH);
    for (int i = 0; i < M * K * BATCH; ++i)
      A[i] = static_cast<float>(i * 7 % 29 - 14) / 16.f;
    for (int i = 0; i < K * N * BATCH; ++i)
      B[i] = static_cast<float>(i * 5 % 23 - 11) / 32.f;
    for (int i = 0; i < M; ++i)
      bias[i] = 0.375f * static_cast<float>(i % 9 - 4);
    for (int i = 0; i < M * N * BATCH; ++i)
      C0[i] = 0.5f * static_cast<float>(i % 11 - 5);
    auto dA = upload(toHalf(A));
    auto dB = upload(toHalf(B));
    auto dBiasF = upload(bias);
    auto dBiasH = upload(toHalf(bias));

    for (bool sharedA : {true, false})
      for (float beta : {0.f, 1.f})
        for (Epilogue epi :
             {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias}) {
          const long long strideA = sharedA ? 0 : M * K;
          const long long strideB = sharedA ? K * N : 0;
          const std::string tag =
              std::string(sharedA ? " A shared" : " B shared") + " beta=" +
              std::to_string(static_cast<int>(beta)) + " epilogue " +
              std::to_string(static_cast<int>(epi));
          std::vector<float> ref = C0; // beta reads C
          for (int b = 0; b < BATCH; ++b)
            refEpilogue(ref.data() + b * M * N, A.data() + b * strideA,
                        B.data() + b * strideB, bias.data(), M, N, K, 1.f,
                        beta, true, false, epi);

          auto dCF = upload(C0);
          blas.matmulFp16Fp32StridedBatched('T', 'N', M, N, K, 1.f, dA,
                                            strideA, dB, strideB, beta, dBiasF,
                                            dCF, M * N, BATCH, epi);
          checkClose(download(dCF, M * N * BATCH).data(), ref.data(),
                     M * N * BATCH, "matmulFp16Fp32StridedBatched" + tag, 0.f,
                     0.f);

          auto dCH = upload(toHalf(C0));
          blas.matmulFp16Fp16StridedBatched(
              'T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA), strideA,
              alpaka::getPtrNative(dB), strideB, beta,
              alpaka::getPtrNative(dBiasH), alpaka::getPtrNative(dCH), M * N,
              BATCH, epi);
          checkClose(
              fromHalf(download(dCH, M * N * BATCH).data(), M * N * BATCH)
                  .data(),
              fromHalf(toHalf(ref).data(), M * N * BATCH).data(),
              M * N * BATCH,
              "matmulFp16Fp16StridedBatched rounded once" + tag, 0.f, 0.f);

          // a separate read-only C: the result goes to D (filled with 7s, never
          // read), and C keeps its values
          auto dInF = upload(C0);
          auto dOutF = upload(std::vector<float>(M * N * BATCH, 7.f));
          blas.matmulFp16Fp32StridedBatched('T', 'N', M, N, K, 1.f, dA,
                                            strideA, dB, strideB, beta, dBiasF,
                                            dInF, dOutF, M * N, BATCH, epi);
          checkClose(download(dOutF, M * N * BATCH).data(), ref.data(),
                     M * N * BATCH,
                     "matmulFp16Fp32StridedBatched separate C" + tag, 0.f, 0.f);
          checkClose(download(dInF, M * N * BATCH).data(), C0.data(),
                     M * N * BATCH,
                     "matmulFp16Fp32StridedBatched C unchanged" + tag, 0.f, 0.f);

          auto dInH = upload(toHalf(C0));
          auto dOutH = upload(toHalf(std::vector<float>(M * N * BATCH, 7.f)));
          blas.matmulFp16Fp16StridedBatched(
              'T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA), strideA,
              alpaka::getPtrNative(dB), strideB, beta,
              alpaka::getPtrNative(dBiasH),
              static_cast<const __half *>(alpaka::getPtrNative(dInH)),
              alpaka::getPtrNative(dOutH), M * N, BATCH, epi);
          checkClose(
              fromHalf(download(dOutH, M * N * BATCH).data(), M * N * BATCH)
                  .data(),
              fromHalf(toHalf(ref).data(), M * N * BATCH).data(),
              M * N * BATCH,
              "matmulFp16Fp16StridedBatched separate C rounded once" + tag, 0.f,
              0.f);
          checkClose(
              fromHalf(download(dInH, M * N * BATCH).data(), M * N * BATCH)
                  .data(),
              C0.data(), M * N * BATCH,
              "matmulFp16Fp16StridedBatched C unchanged" + tag, 0.f, 0.f);
        }

    // the single call on the same data: one rounding to half after bias and
    // relu, not after the sum
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                true, false, Epilogue::ReluBias);
    auto dCH = upload(toHalf(std::vector<float>(M * N, 0.f)));
    blas.matmulFp16Fp16('T', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasH, dCH,
                        Epilogue::ReluBias);
    checkClose(fromHalf(download(dCH, M * N).data(), M * N).data(),
               fromHalf(toHalf(ref).data(), M * N).data(), M * N,
               "matmulFp16Fp16 relu bias rounded once", 0.f, 0.f);

    // a residual: D = relu(A.B + C + bias) from a separate C, rounded once
    {
      std::vector<float> residual(C0.begin(), C0.begin() + M * N);
      std::vector<float> refResidual = residual;
      refEpilogue(refResidual.data(), A.data(), B.data(), bias.data(), M, N, K,
                  1.f, 1.f, true, false, Epilogue::ReluBias);
      auto dIn = upload(toHalf(residual));
      auto dOut = upload(toHalf(std::vector<float>(M * N, 7.f)));
      blas.matmulFp16Fp16('T', 'N', M, N, K, 1.f, dA, dB, 1.f, dBiasH, dIn,
                          dOut, Epilogue::ReluBias);
      checkClose(fromHalf(download(dOut, M * N).data(), M * N).data(),
                 fromHalf(toHalf(refResidual).data(), M * N).data(), M * N,
                 "matmulFp16Fp16 separate C residual rounded once", 0.f, 0.f);
      checkClose(fromHalf(download(dIn, M * N).data(), M * N).data(),
                 residual.data(), M * N, "matmulFp16Fp16 C unchanged", 0.f,
                 0.f);
    }

    // a bias epilogue without a bias is an error, not a null dereference
    bool threw = false;
    try {
      blas.matmulFp16Fp16('T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                          alpaka::getPtrNative(dB), 0.f,
                          static_cast<const __half *>(nullptr),
                          alpaka::getPtrNative(dCH), Epilogue::Bias);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (threw)
      std::cout << "  PASS  matmulFp16Fp16 bias epilogue without a bias throws\n";
    else {
      std::cerr << "  FAIL [matmulFp16Fp16 bias epilogue without a bias]\n";
      ++gFailures;
    }
  }

  // ---- bf16: transposes, alpha and beta, epilogues ----
  {
    // multiples of 0.25 below 16: exact in bf16, and every sum is exact in
    // float
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N), bias(M), C0(M * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    fillSeq(bias.data(), M, -4.f, 1.f);
    fillSeq(C0.data(), M * N, 1.f, 0.25f);
    auto dA = upload(toBf16(A));
    auto dB = upload(toBf16(B));
    auto dBiasF = upload(bias);
    auto dBiasB = upload(toBf16(bias));

    struct Case {
      char transA, transB;
      float alpha, beta;
      Epilogue epilogue;
      const char *name;
    };
    for (Case c : {Case{'N', 'N', 1.f, 0.f, Epilogue::Default, "NN"},
                   Case{'T', 'N', 1.f, 0.f, Epilogue::Default, "TN"},
                   Case{'N', 'T', 1.f, 0.f, Epilogue::Default, "NT"},
                   Case{'T', 'T', 1.f, 0.f, Epilogue::Default, "TT"},
                   Case{'N', 'N', 0.5f, 1.f, Epilogue::Default,
                        "alpha=0.5 beta=1"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::ReluBias, "relu bias"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Relu, "relu"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::GeluBias, "gelu bias"},
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Gelu, "gelu"}}) {
      std::vector<float> ref = C0; // beta reads C
      refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, c.alpha,
                  c.beta, c.transA == 'T', c.transB == 'T', c.epilogue);
      const bool gelu =
          c.epilogue == Epilogue::GeluBias || c.epilogue == Epilogue::Gelu;
      // a last-bit difference in the float GELU can move the bf16 rounding by
      // one step, at most 2^-7 of the value
      const float tol = gelu ? 1e-4f : 1e-6f;
      const float tolBf16 = gelu ? 1.f / 128 : 1e-6f;

      auto dCF = upload(C0);
      blas.matmulBf16Fp32(c.transA, c.transB, M, N, K, c.alpha, dA, dB, c.beta,
                          dBiasF, dCF, c.epilogue);
      checkClose(download(dCF, M * N).data(), ref.data(), M * N,
                 std::string("matmulBf16Fp32 ") + c.name, tol, tol);

      // a bf16 C: the float result rounded to bf16
      auto dCB = upload(toBf16(C0));
      blas.matmulBf16Bf16(c.transA, c.transB, M, N, K, c.alpha, dA, dB, c.beta,
                          dBiasB, dCB, c.epilogue);
      checkClose(fromBf16(download(dCB, M * N).data(), M * N).data(),
                 fromBf16(toBf16(ref).data(), M * N).data(), M * N,
                 std::string("matmulBf16Bf16 ") + c.name, tolBf16, tolBf16);
    }
  }

  // ---- bf16: the sum is kept in float and rounded to bf16 only at the end ----
  {
    // row 0 of A is 256, 1, 1, ..., 1 and B is all ones, so the float sum is
    // 263. bf16 numbers above 256 are 2 apart, so a sum kept in bf16 cannot
    // reach 263; written as bf16, 263 rounds to 264.
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K, 0.f), B(K * N, 1.f), zeros(M * N, 0.f);
    A[0] = 256.f;
    for (int p = 1; p < K; ++p)
      A[p * M] = 1.f;
    std::vector<float> ref(M * N, 0.f);
    refMatmul(ref.data(), A.data(), B.data(), M, N, K, 1.f, 0.f, false, false);
    auto dA = upload(toBf16(A));
    auto dB = upload(toBf16(B));
    auto dBiasF = upload(std::vector<float>(M, 0.f));
    auto dBiasB = upload(toBf16(std::vector<float>(M, 0.f)));

    auto dCF = upload(zeros);
    blas.matmulBf16Fp32('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasF, dCF);
    checkClose(download(dCF, M * N).data(), ref.data(), M * N,
               "matmulBf16Fp32 sum kept in float (263)", 0.f, 0.f);

    auto dCB = upload(toBf16(zeros));
    blas.matmulBf16Bf16('N', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasB, dCB);
    checkClose(fromBf16(download(dCB, M * N).data(), M * N).data(),
               fromBf16(toBf16(ref).data(), M * N).data(), M * N,
               "matmulBf16Bf16 rounded to bf16 at the end (264)", 0.f, 0.f);
  }

  // ---- bf16: a shape that is no multiple of 8, through the raw pointers ----
  {
    constexpr int M = 33, N = 17, K = 9;
    std::vector<float> A(M * K), B(K * N), bias(M), zeros(M * N, 0.f);
    for (int i = 0; i < M * K; ++i)
      A[i] = 0.5f * static_cast<float>(i % 13 - 6);
    for (int i = 0; i < K * N; ++i)
      B[i] = 0.25f * static_cast<float>(i % 7 - 3);
    fillSeq(bias.data(), M, -2.f, 0.5f);
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                false, false, Epilogue::Bias);
    auto dA = upload(toBf16(A));
    auto dB = upload(toBf16(B));
    auto dBiasF = upload(bias);
    auto dBiasB = upload(toBf16(bias));
    auto dCF = upload(zeros);
    auto dCB = upload(toBf16(zeros));

    blas.matmulBf16Fp32('N', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                        alpaka::getPtrNative(dB), 0.f,
                        alpaka::getPtrNative(dBiasF), alpaka::getPtrNative(dCF),
                        Epilogue::Bias);
    checkClose(download(dCF, M * N).data(), ref.data(), M * N,
               "matmulBf16Fp32 33x17x9 raw pointers", 1e-6f, 1e-6f);

    blas.matmulBf16Bf16('N', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                        alpaka::getPtrNative(dB), 0.f,
                        alpaka::getPtrNative(dBiasB), alpaka::getPtrNative(dCB),
                        Epilogue::Bias);
    checkClose(fromBf16(download(dCB, M * N).data(), M * N).data(),
               fromBf16(toBf16(ref).data(), M * N).data(), M * N,
               "matmulBf16Bf16 33x17x9 raw pointers", 1e-6f, 1e-6f);
  }

  // ---- bf16: strided-batched, A shared and B per batch, then the reverse ----
  {
    // the fp16 test's data, exact in bf16: every float sum is exact, but most
    // need more than the 8 bits of bf16, so the bf16 C is compared with the
    // exact sum rounded to bf16 once
    using Bf16 = typename sofieBLAS<TTag>::Bf16Type;
    constexpr int M = 32, N = 8, K = 40, BATCH = 3;
    std::vector<float> A(M * K * BATCH), B(K * N * BATCH), bias(M),
        C0(M * N * BATCH);
    for (int i = 0; i < M * K * BATCH; ++i)
      A[i] = static_cast<float>(i * 7 % 29 - 14) / 16.f;
    for (int i = 0; i < K * N * BATCH; ++i)
      B[i] = static_cast<float>(i * 5 % 23 - 11) / 32.f;
    for (int i = 0; i < M; ++i)
      bias[i] = 0.375f * static_cast<float>(i % 9 - 4);
    for (int i = 0; i < M * N * BATCH; ++i)
      C0[i] = 0.5f * static_cast<float>(i % 11 - 5);
    auto dA = upload(toBf16(A));
    auto dB = upload(toBf16(B));
    auto dBiasF = upload(bias);
    auto dBiasB = upload(toBf16(bias));

    // As for fp16 (see matmulFp16Fp16), with a nonzero beta and a bias the
    // vendor library may round alpha * sum + beta * C (sumC) to bf16 before it
    // adds the bias, and bf16 is coarse enough for this data to show it. The
    // fallback, and the vendor path otherwise, must round only once.
    auto checkRounding = [&](const std::vector<float> &got,
                             const std::vector<float> &exact,
                             const std::vector<float> &sumC, float beta,
                             Epilogue epi, const std::string &name) {
      const auto once = fromBf16(toBf16(exact).data(), exact.size());
      const bool cFirstToo =
          beta != 0.f && epi != Epilogue::Default && !options.forceNative;
      std::vector<float> cFirst = once;
      if (cFirstToo) {
        cFirst = fromBf16(toBf16(sumC).data(), sumC.size());
        for (std::size_t i = 0; i < cFirst.size(); ++i) {
          const float value = cFirst[i] + bias[i % M];
          cFirst[i] = epi == Epilogue::ReluBias ? std::max(value, 0.f) : value;
        }
        cFirst = fromBf16(toBf16(cFirst).data(), cFirst.size());
      }
      int bad = 0;
      for (std::size_t i = 0; i < got.size(); ++i)
        bad += got[i] != once[i] && got[i] != cFirst[i];
      const std::string what =
          name + (cFirstToo ? " rounded once or C first" : " rounded once");
      if (bad == 0)
        std::cout << "  PASS  " << what << "\n";
      else {
        std::cerr << "  FAIL [" << what << "] " << bad << " of " << got.size()
                  << " elements\n";
        ++gFailures;
      }
    };

    for (bool sharedA : {true, false})
      for (float beta : {0.f, 1.f})
        for (Epilogue epi :
             {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias}) {
          const long long strideA = sharedA ? 0 : M * K;
          const long long strideB = sharedA ? K * N : 0;
          const std::string tag =
              std::string(sharedA ? " A shared" : " B shared") + " beta=" +
              std::to_string(static_cast<int>(beta)) + " epilogue " +
              std::to_string(static_cast<int>(epi));
          std::vector<float> ref = C0, sumC = C0; // beta reads C
          for (int b = 0; b < BATCH; ++b) {
            refEpilogue(ref.data() + b * M * N, A.data() + b * strideA,
                        B.data() + b * strideB, bias.data(), M, N, K, 1.f,
                        beta, true, false, epi);
            refEpilogue(sumC.data() + b * M * N, A.data() + b * strideA,
                        B.data() + b * strideB, bias.data(), M, N, K, 1.f,
                        beta, true, false, Epilogue::Default);
          }

          auto dCF = upload(C0);
          blas.matmulBf16Fp32StridedBatched('T', 'N', M, N, K, 1.f, dA,
                                            strideA, dB, strideB, beta, dBiasF,
                                            dCF, M * N, BATCH, epi);
          checkClose(download(dCF, M * N * BATCH).data(), ref.data(),
                     M * N * BATCH, "matmulBf16Fp32StridedBatched" + tag, 0.f,
                     0.f);

          auto dCB = upload(toBf16(C0));
          blas.matmulBf16Bf16StridedBatched(
              'T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA), strideA,
              alpaka::getPtrNative(dB), strideB, beta,
              alpaka::getPtrNative(dBiasB), alpaka::getPtrNative(dCB), M * N,
              BATCH, epi);
          checkRounding(
              fromBf16(download(dCB, M * N * BATCH).data(), M * N * BATCH),
              ref, sumC, beta, epi, "matmulBf16Bf16StridedBatched" + tag);

          // a separate read-only C: the result goes to D (filled with 7s, never
          // read), and C keeps its values
          auto dInF = upload(C0);
          auto dOutF = upload(std::vector<float>(M * N * BATCH, 7.f));
          blas.matmulBf16Fp32StridedBatched('T', 'N', M, N, K, 1.f, dA,
                                            strideA, dB, strideB, beta, dBiasF,
                                            dInF, dOutF, M * N, BATCH, epi);
          checkClose(download(dOutF, M * N * BATCH).data(), ref.data(),
                     M * N * BATCH,
                     "matmulBf16Fp32StridedBatched separate C" + tag, 0.f, 0.f);
          checkClose(download(dInF, M * N * BATCH).data(), C0.data(),
                     M * N * BATCH,
                     "matmulBf16Fp32StridedBatched C unchanged" + tag, 0.f, 0.f);

          auto dInB = upload(toBf16(C0));
          auto dOutB = upload(toBf16(std::vector<float>(M * N * BATCH, 7.f)));
          blas.matmulBf16Bf16StridedBatched(
              'T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA), strideA,
              alpaka::getPtrNative(dB), strideB, beta,
              alpaka::getPtrNative(dBiasB),
              static_cast<const Bf16 *>(alpaka::getPtrNative(dInB)),
              alpaka::getPtrNative(dOutB), M * N, BATCH, epi);
          checkRounding(
              fromBf16(download(dOutB, M * N * BATCH).data(), M * N * BATCH),
              ref, sumC, beta, epi,
              "matmulBf16Bf16StridedBatched separate C" + tag);
          checkClose(
              fromBf16(download(dInB, M * N * BATCH).data(), M * N * BATCH)
                  .data(),
              C0.data(), M * N * BATCH,
              "matmulBf16Bf16StridedBatched C unchanged" + tag, 0.f, 0.f);
        }

    // the single call on the same data: one rounding to bf16 after bias and
    // relu, not after the sum
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                true, false, Epilogue::ReluBias);
    auto dCB = upload(toBf16(std::vector<float>(M * N, 0.f)));
    blas.matmulBf16Bf16('T', 'N', M, N, K, 1.f, dA, dB, 0.f, dBiasB, dCB,
                        Epilogue::ReluBias);
    checkClose(fromBf16(download(dCB, M * N).data(), M * N).data(),
               fromBf16(toBf16(ref).data(), M * N).data(), M * N,
               "matmulBf16Bf16 relu bias rounded once", 0.f, 0.f);

    // a residual: D = relu(A.B + C + bias) from a separate C
    {
      std::vector<float> residual(C0.begin(), C0.begin() + M * N);
      std::vector<float> refResidual = residual, sumC = residual;
      refEpilogue(refResidual.data(), A.data(), B.data(), bias.data(), M, N, K,
                  1.f, 1.f, true, false, Epilogue::ReluBias);
      refEpilogue(sumC.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f,
                  1.f, true, false, Epilogue::Default);
      auto dIn = upload(toBf16(residual));
      auto dOut = upload(toBf16(std::vector<float>(M * N, 7.f)));
      blas.matmulBf16Bf16('T', 'N', M, N, K, 1.f, dA, dB, 1.f, dBiasB, dIn,
                          dOut, Epilogue::ReluBias);
      checkRounding(fromBf16(download(dOut, M * N).data(), M * N), refResidual,
                    sumC, 1.f, Epilogue::ReluBias,
                    "matmulBf16Bf16 separate C residual");
      checkClose(fromBf16(download(dIn, M * N).data(), M * N).data(),
                 residual.data(), M * N, "matmulBf16Bf16 C unchanged", 0.f,
                 0.f);
    }

    // a bias epilogue without a bias is an error, not a null dereference
    bool threw = false;
    try {
      blas.matmulBf16Bf16('T', 'N', M, N, K, 1.f, alpaka::getPtrNative(dA),
                          alpaka::getPtrNative(dB), 0.f,
                          static_cast<const Bf16 *>(nullptr),
                          alpaka::getPtrNative(dCB), Epilogue::Bias);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (threw)
      std::cout << "  PASS  matmulBf16Bf16 bias epilogue without a bias throws\n";
    else {
      std::cerr << "  FAIL [matmulBf16Bf16 bias epilogue without a bias]\n";
      ++gFailures;
    }
  }

  // ---- IBM DLFloat16: native fallback on CUDA and HIP ----
  {
    using Dlf16 = typename sofieBLAS<TTag>::Dlf16Type;
    static_assert(sizeof(Dlf16) == 2);
    const std::vector<Dlf16> a = {Dlf16{1.f}, Dlf16{2.f}, Dlf16{3.f},
                                  Dlf16{4.f}};
    const std::vector<Dlf16> b = {Dlf16{5.f}, Dlf16{6.f}, Dlf16{7.f},
                                  Dlf16{8.f}};
    const std::vector<float> bias = {0.5f, -0.5f};
    const std::vector<Dlf16> biasD = {Dlf16{0.5f}, Dlf16{-0.5f}};
    auto dA = upload(a);
    auto dB = upload(b);
    auto dBias = upload(bias);
    auto dBiasD = upload(biasD);
    auto dIn = upload(std::vector<float>(4, 1.f));
    auto dOut = upload(std::vector<float>(4, 0.f));
    blas.matmulDlf16Fp32('N', 'N', 2, 2, 2, 1.f, dA, dB, 0.5f, dBias,
                         dIn, dOut, Epilogue::ReluBias);
    const float expected[] = {24.f, 34.f, 32.f, 46.f};
    checkClose(download(dOut, 4).data(), expected, 4,
               "matmulDlf16Fp32 separate C", 0.f, 0.f);

    auto dInD = upload(std::vector<Dlf16>(4, Dlf16{1.f}));
    auto dOutD = upload(std::vector<Dlf16>(4, Dlf16{0.f}));
    blas.matmulDlf16Dlf16('N', 'N', 2, 2, 2, 1.f, dA, dB, 0.5f, dBiasD,
                          dInD, dOutD, Epilogue::ReluBias);
    const auto encoded = download(dOutD, 4);
    float decoded[4];
    for (int i = 0; i < 4; ++i)
      decoded[i] = static_cast<float>(encoded[i]);
    checkClose(decoded, expected, 4, "matmulDlf16Dlf16 separate C", 0.f,
               0.f);

    const std::vector<Dlf16> batchesB = {
        Dlf16{5.f}, Dlf16{6.f}, Dlf16{7.f}, Dlf16{8.f},
        Dlf16{1.f}, Dlf16{0.f}, Dlf16{0.f}, Dlf16{1.f}};
    auto dBatchesB = upload(batchesB);
    auto dBatchedOut = upload(std::vector<float>(8, 0.f));
    blas.matmulDlf16Fp32StridedBatched(
        'N', 'N', 2, 2, 2, 1.f, alpaka::getPtrNative(dA), 0,
        alpaka::getPtrNative(dBatchesB), 4, 0.f,
        static_cast<const float *>(nullptr), alpaka::getPtrNative(dBatchedOut),
        4, 2);
    const float expectedBatched[] = {23.f, 34.f, 31.f, 46.f,
                                     1.f, 2.f, 3.f, 4.f};
    checkClose(download(dBatchedOut, 8).data(), expectedBatched, 8,
               "matmulDlf16Fp32StridedBatched", 0.f, 0.f);

    // The two float32 products sum to a DLF16 midpoint in each batch.
    const std::vector<Dlf16> roundingA = {Dlf16{1.f + 0x1p-9f}, Dlf16{0.5f}};
    const std::vector<Dlf16> roundingB = {
        Dlf16{0.5f}, Dlf16{1.f}, Dlf16{-0.5f}, Dlf16{-1.f}};
    auto dRoundingA = upload(roundingA);
    auto dRoundingB = upload(roundingB);
    auto dMidpointOut = upload(std::vector<float>(1, 0.f));
    blas.matmulDlf16Fp32('N', 'N', 1, 1, 2, 1.f,
                          alpaka::getPtrNative(dRoundingA),
                          alpaka::getPtrNative(dRoundingB), 0.f,
                          static_cast<const float *>(nullptr),
                          alpaka::getPtrNative(dMidpointOut));
    const float expectedMidpoint[] = {1.f + 0x1p-10f};
    checkClose(download(dMidpointOut, 1).data(), expectedMidpoint, 1,
               "matmulDlf16Fp32 midpoint", 0.f, 0.f);

    auto dRoundedOut = upload(std::vector<Dlf16>(2, Dlf16{0.f}));
    blas.matmulDlf16Dlf16StridedBatched(
        'N', 'N', 1, 1, 2, 1.f, alpaka::getPtrNative(dRoundingA), 0,
        alpaka::getPtrNative(dRoundingB), 2, 0.f,
        static_cast<const Dlf16 *>(nullptr),
        alpaka::getPtrNative(dRoundedOut), 1, 2);
    constexpr std::uint16_t expectedRounded[] = {0x3e01, 0xbe01};
    checkDlf16Bits(download(dRoundedOut, 2).data(), expectedRounded, 2,
                   "matmulDlf16Dlf16StridedBatched midpoint");

    auto dResidual = upload(std::vector<Dlf16>{Dlf16{0.5f}, Dlf16{-0.5f}});
    auto dSeparateOut = upload(std::vector<Dlf16>(2, Dlf16{7.f}));
    blas.matmulDlf16Dlf16StridedBatched(
        'N', 'N', 1, 1, 2, 1.f, alpaka::getPtrNative(dRoundingA), 0,
        alpaka::getPtrNative(dRoundingB), 2, 1.f,
        static_cast<const Dlf16 *>(nullptr), alpaka::getPtrNative(dResidual),
        alpaka::getPtrNative(dSeparateOut), 1, 2);
    constexpr std::uint16_t expectedSeparate[] = {0x3f01, 0xbf01};
    constexpr std::uint16_t expectedResidual[] = {0x3c00, 0xbc00};
    checkDlf16Bits(download(dSeparateOut, 2).data(), expectedSeparate, 2,
                   "matmulDlf16Dlf16StridedBatched separate C");
    checkDlf16Bits(download(dResidual, 2).data(), expectedResidual, 2,
                   "matmulDlf16Dlf16StridedBatched C unchanged");
  }

  // ---- int8 output: float alpha, float bias, epilogue ----
  {
    // alpha = 1/3 never lands a whole-number sum on x.5, which keeps clear of
    // ties, whose rounding is not tested; alpha = 3 pushes 13 of the 32
    // results past 127 or below -128
    constexpr int M = 8, N = 4, K = 8;
    std::vector<int8_t> A(M * K), B(K * N);
    for (int i = 0; i < M * K; ++i)
      A[i] = static_cast<int8_t>(i * 5 % 17 - 8);
    for (int i = 0; i < K * N; ++i)
      B[i] = static_cast<int8_t>(i * 3 % 13 - 6);
    std::vector<float> bias(M);
    fillSeq(bias.data(), M, -6.f, 2.f);
    auto dA = upload(A);
    auto dB = upload(B);
    auto dBias = upload(bias);
    auto dC = alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(M * N));

    struct Case {
      char transA, transB;
      float alpha;
      Epilogue epilogue;
      bool rawPtrs;
      const char *name;
    };
    for (Case c :
         {Case{'N', 'N', 1.f / 3.f, Epilogue::Default, false, "NN"},
          Case{'T', 'N', 1.f / 3.f, Epilogue::Default, true, "TN raw pointers"},
          Case{'N', 'N', 3.f, Epilogue::Default, false, "saturated"}}) {
      const std::string name = std::string("int8Matmul int8 out ") + c.name;
      std::vector<int8_t> ref(M * N);
      std::vector<float> unroundedRef(M * N);
      refMatmulI8Out(ref.data(), A.data(), B.data(), bias.data(), M, N, K,
                     c.alpha, c.transA == 'T', c.transB == 'T', c.epilogue,
                     nullptr, unroundedRef.data());
      if (c.rawPtrs)
        blas.int8Matmul(c.transA, c.transB, M, N, K, c.alpha,
                        alpaka::getPtrNative(dA), alpaka::getPtrNative(dB),
                        alpaka::getPtrNative(dBias), alpaka::getPtrNative(dC),
                        c.epilogue);
      else
        blas.int8Matmul(c.transA, c.transB, M, N, K, c.alpha, dA, dB, dBias, dC,
                        c.epilogue);
      checkEqualI8Ties(download(dC, M * N).data(), ref.data(), unroundedRef.data(),
                       M * N, name);
    }
  }
}

// int8-output with a per-row alpha, strided-batched int8 and fp8 GEMMs. The
// int8 outputs are compared exactly with the same host reference as the CPU
// tests, so the two backends agree bit for bit on these inputs.
template <typename TTag>
static void runGpuQuantizedTests(BlasOptions options = {.quantization = true}) {
  std::cout << "\n=== " << __PRETTY_FUNCTION__
            << (options.forceNative ? " (native kernels)" : "") << " ===\n";

  using Acc = alpaka::TagToAcc<TTag, Dim1D, Idx>;
  using DevAcc = alpaka::Dev<Acc>;
  using PlatformAcc = alpaka::Platform<Acc>;
  using Blas = sofieBLAS<TTag>;
  using Fp8 = typename Blas::Fp8E4M3Type;
  using Bf16 = typename Blas::Bf16Type;
  static_assert(sizeof(Fp8) == 1 && sizeof(Bf16) == 2);
  // some hip architectures (e.g., gfx942) take FNUZ fp8 data, the others OCP: the reference follows
  constexpr bool fnuz = Blas::Fp8IsFnuz;
  std::cout << "  fp8 format: " << (fnuz ? "FNUZ" : "OCP") << "\n";

  PlatformAcc platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<DevAcc, alpaka::NonBlocking> queue{dev};
  checkQuantizationOption<Blas>(queue, "quantization option");
  Blas blas(queue, options);

  alpaka::PlatformCpu hostPlatform{};
  auto hostDev = alpaka::getDevByIdx(hostPlatform, 0u);

  auto upload = [&](const auto &v) {
    using T = typename std::decay_t<decltype(v)>::value_type;
    auto h = alpaka::allocBuf<T, Idx>(hostDev, static_cast<Idx>(v.size()));
    std::copy(v.begin(), v.end(), alpaka::getPtrNative(h));
    auto d = alpaka::allocAsyncBuf<T, Idx>(queue, static_cast<Idx>(v.size()));
    alpaka::memcpy(queue, d, h);
    alpaka::wait(queue);
    return d;
  };
  auto download = [&](auto &d, int n) {
    using T = std::remove_pointer_t<decltype(alpaka::getPtrNative(d))>;
    auto h = alpaka::allocBuf<T, Idx>(hostDev, static_cast<Idx>(n));
    alpaka::memcpy(queue, h, d);
    alpaka::wait(queue);
    return std::vector<T>(alpaka::getPtrNative(h), alpaka::getPtrNative(h) + n);
  };
  constexpr int M = 32, N = 16, K = 32, BATCH = 3;

  // ---- int8 output with a read-only C (a residual) and an output D ----
  {
    // alpha in 512ths, beta = 3/8 and integer A, B and C keep every
    // alpha * sum + beta * C exact in float; the bias is odd in 1024ths, so no
    // biased result lies on a tie. The bias fractions make a result rounded to
    // int8 before the bias differ from the one rounded once, which the test
    // checks happens on this data.
    std::vector<int8_t> A(M * K), B(K * N * BATCH), C0(M * N * BATCH);
    {
      std::vector<int8_t> B0(K * N);
      fillI8Pattern(A, B0);
      for (int i = 0; i < K * N * BATCH; ++i)
        B[i] = static_cast<int8_t>(i * 7 % 13 - 6);
    }
    for (int i = 0; i < M * N * BATCH; ++i)
      C0[i] = static_cast<int8_t>(i * 11 % 41 - 20);
    std::vector<float> bias(M), alphaVec(M);
    for (int i = 0; i < M; ++i) {
      bias[i] = static_cast<float>(i % 9 - 4) * 0.25f + 1.f / 1024.f;
      alphaVec[i] = static_cast<float>(8 + i % 5) / 512.f;
    }
    const float alpha = 9.f / 512.f;
    auto dA = upload(A);
    auto dB = upload(B);
    auto dC = upload(C0);
    auto dBias = upload(bias);
    auto dAlpha = upload(alphaVec);
    const std::vector<int8_t> sevens(M * N * BATCH, int8_t{7});
    int roundedBeforeBiasDiffers = 0;
    for (float beta : {0.f, 0.375f})
      for (Epilogue epi : {Epilogue::Default, Epilogue::Bias,
                           Epilogue::ReluBias, Epilogue::Relu}) {
        const std::string tag =
            " beta=" + std::to_string(beta).substr(0, 5) + " epilogue " +
            std::to_string(static_cast<int>(epi));
        // batch b of the reference: B and C of batch b, A shared
        auto reference = [&](int b, const float *alphas, std::vector<int8_t> &ref,
                             std::vector<float> &unrounded) {
          refMatmulI8Out(ref.data() + b * M * N, A.data(),
                         B.data() + b * K * N, bias.data(), M, N, K, alpha,
                         true, false, epi, alphas,
                         unrounded.data() + b * M * N, beta,
                         C0.data() + b * M * N);
        };
        auto checkCUnchanged = [&](const std::string &name) {
          const auto after = download(dC, M * N * BATCH);
          if (after == C0)
            std::cout << "  PASS  " << name << " C unchanged\n";
          else {
            std::cerr << "  FAIL [" << name << " C unchanged]\n";
            ++gFailures;
          }
        };
        std::vector<int8_t> ref(M * N * BATCH);
        std::vector<float> unrounded(M * N * BATCH);

        // scalar alpha, alpaka buffers and raw pointers
        reference(0, nullptr, ref, unrounded);
        for (bool raw : {false, true}) {
          auto dD = upload(std::vector<int8_t>(sevens.begin(),
                                               sevens.begin() + M * N));
          const std::string name = std::string("int8Matmul separate C") +
                                   (raw ? " raw pointers" : "") + tag;
          if (raw)
            blas.int8Matmul('T', 'N', M, N, K, alpha, alpaka::getPtrNative(dA),
                            alpaka::getPtrNative(dB), beta,
                            alpaka::getPtrNative(dBias),
                            static_cast<const int8_t *>(alpaka::getPtrNative(dC)),
                            alpaka::getPtrNative(dD), epi);
          else
            blas.int8Matmul('T', 'N', M, N, K, alpha, dA, dB, beta, dBias, dC,
                            dD, epi);
          checkEqualI8Ties(download(dD, M * N).data(), ref.data(),
                           unrounded.data(), M * N, name);
          checkCUnchanged(name);
        }
        if (beta != 0.f && epi == Epilogue::Bias) {
          // the same sums rounded to int8 before the bias is added
          std::vector<int8_t> noBias(M * N);
          std::vector<float> noBiasUnrounded(M * N);
          refMatmulI8Out(noBias.data(), A.data(), B.data(), bias.data(), M, N,
                         K, alpha, true, false, Epilogue::Default, nullptr,
                         noBiasUnrounded.data(), beta, C0.data());
          for (int e = 0; e < M * N; ++e) {
            const float twice = std::min(
                127.f, std::max(-128.f, std::nearbyint(
                                            static_cast<float>(noBias[e]) +
                                            bias[e % M])));
            roundedBeforeBiasDiffers += static_cast<int>(twice) != ref[e];
          }
        }

        // one alpha per row
        {
          std::vector<int8_t> refV(M * N * BATCH);
          std::vector<float> unroundedV(M * N * BATCH);
          reference(0, alphaVec.data(), refV, unroundedV);
          auto dD = upload(std::vector<int8_t>(sevens.begin(),
                                               sevens.begin() + M * N));
          const std::string name = "int8MatmulVectorAlpha separate C" + tag;
          blas.int8MatmulVectorAlpha('T', 'N', M, N, K, dAlpha, dA, dB, beta,
                                     dBias, dC, dD, epi);
          checkEqualI8Ties(download(dD, M * N).data(), refV.data(),
                           unroundedV.data(), M * N, name);
          checkCUnchanged(name);
        }

        // strided-batched: A shared, B, C and D per batch
        {
          for (int b = 0; b < BATCH; ++b)
            reference(b, nullptr, ref, unrounded);
          auto dD = upload(sevens);
          const std::string name = "int8MatmulStridedBatched separate C" + tag;
          blas.int8MatmulStridedBatched('T', 'N', M, N, K, alpha, dA, 0, dB,
                                        K * N, beta, dBias, dC, dD, M * N,
                                        BATCH, epi);
          checkEqualI8Ties(download(dD, M * N * BATCH).data(), ref.data(),
                           unrounded.data(), M * N * BATCH, name);
          checkCUnchanged(name);
        }
      }
    if (roundedBeforeBiasDiffers > 0)
      std::cout << "  PASS  int8 separate C data tells one rounding from two ("
                << roundedBeforeBiasDiffers << " differ)\n";
    else {
      std::cerr << "  FAIL [int8 separate C data tells one rounding from two]\n";
      ++gFailures;
    }
  }

  // ---- int8 output with ties, int8 output with a per-row alpha ----
  {
    std::vector<int8_t> A(M * K), B(K * N);
    fillI8Pattern(A, B);
    std::vector<float> bias(M), alphaVec(M);
    fillSeq(bias.data(), M, -6.f, 0.5f);
    for (int i = 0; i < M; ++i)
      alphaVec[i] = (i % 3 == 0) ? 0.5f : 0.0625f * static_cast<float>(i + 1);
    auto dA = upload(A);
    auto dB = upload(B);
    auto dBias = upload(bias);
    auto dAlpha = upload(alphaVec);
    auto dC = alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(M * N));

    for (Epilogue epi : {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias,
                         Epilogue::GeluBias, Epilogue::Relu, Epilogue::Gelu}) {
      const std::string tag =
          " TN epilogue " + std::to_string(static_cast<int>(epi));
      std::vector<int8_t> ref(M * N);
      std::vector<float> unroundedRef(M * N);
      auto check = [&](const int8_t *actual, const std::string &name) {
        checkEqualI8Ties(actual, ref.data(), unroundedRef.data(), M * N, name);
      };

      const std::string nameS = "int8Matmul int8 out alpha=0.5 (ties)" + tag;
      refMatmulI8Out(ref.data(), A.data(), B.data(), bias.data(), M, N, K,
                     0.5f, true, false, epi, nullptr, unroundedRef.data());
      blas.int8Matmul('T', 'N', M, N, K, 0.5f, alpaka::getPtrNative(dA),
                      alpaka::getPtrNative(dB), alpaka::getPtrNative(dBias),
                      alpaka::getPtrNative(dC), epi);
      check(download(dC, M * N).data(), nameS);

      const std::string nameV = "int8MatmulVectorAlpha" + tag;
      refMatmulI8Out(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 0.f,
                     true, false, epi, alphaVec.data(), unroundedRef.data());
      blas.int8MatmulVectorAlpha('T', 'N', M, N, K, dAlpha, dA, dB, dBias, dC,
                                 epi);
      check(download(dC, M * N).data(), nameV);
      blas.int8MatmulVectorAlpha(
          'T', 'N', M, N, K, alpaka::getPtrNative(dAlpha),
          alpaka::getPtrNative(dA), alpaka::getPtrNative(dB),
          epi == Epilogue::Default || epi == Epilogue::Relu ||
                  epi == Epilogue::Gelu
              ? nullptr
              : alpaka::getPtrNative(dBias),
          alpaka::getPtrNative(dC), epi);
      check(download(dC, M * N).data(), nameV + " raw");
    }
  }

  // ---- strided-batched int8, int32 and int8 output ----
  for (bool sharedA : {true, false}) {
    const long long strideA = sharedA ? 0 : M * K;
    const long long strideB = sharedA ? K * N : 0;
    std::vector<int8_t> A(M * K * (sharedA ? 1 : BATCH)),
        B(K * N * (sharedA ? BATCH : 1));
    fillI8Pattern(A, B);
    std::vector<float> bias(M);
    fillSeq(bias.data(), M, -6.f, 0.5f);
    auto dA = upload(A);
    auto dB = upload(B);
    auto dBias = upload(bias);
    auto dC32 =
        alpaka::allocAsyncBuf<int32_t, Idx>(queue, static_cast<Idx>(M * N * BATCH));
    auto dC8 =
        alpaka::allocAsyncBuf<int8_t, Idx>(queue, static_cast<Idx>(M * N * BATCH));
    const std::string tag = sharedA ? " A shared" : " B shared";

    std::vector<int32_t> ref32(M * N * BATCH);
    for (int b = 0; b < BATCH; ++b)
      refMatmulI8(ref32.data() + b * M * N, A.data() + b * strideA,
                  B.data() + b * strideB, M, N, K, true, false);
    const std::string name32 = "int8MatmulStridedBatched int32" + tag;
    blas.int8MatmulStridedBatched('T', 'N', M, N, K, dA, strideA, dB, strideB,
                                  dC32, M * N, BATCH);
    checkEqual(download(dC32, M * N * BATCH).data(), ref32.data(),
               M * N * BATCH, name32);

    for (Epilogue epi : {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias,
                         Epilogue::GeluBias, Epilogue::Relu, Epilogue::Gelu}) {
      std::vector<int8_t> ref8(M * N * BATCH);
      std::vector<float> unroundedRef8(M * N * BATCH);
      for (int b = 0; b < BATCH; ++b)
        refMatmulI8Out(ref8.data() + b * M * N, A.data() + b * strideA,
                       B.data() + b * strideB, bias.data(), M, N, K, 0.5f,
                       true, false, epi, nullptr, unroundedRef8.data() + b * M * N);
      const std::string name8 = "int8MatmulStridedBatched int8 epilogue " +
                                std::to_string(static_cast<int>(epi)) + tag;
      blas.int8MatmulStridedBatched(
          'T', 'N', M, N, K, 0.5f, alpaka::getPtrNative(dA), strideA,
          alpaka::getPtrNative(dB), strideB, alpaka::getPtrNative(dBias),
          alpaka::getPtrNative(dC8), M * N, BATCH, epi);
      checkEqualI8Ties(download(dC8, M * N * BATCH).data(), ref8.data(),
                       unroundedRef8.data(), M * N * BATCH, name8);
    }
  }

  // ---- fp8: float and E4M3 output, strided-batched ----
  {
    const float alpha = 0.5f;
    const std::vector<float> scales{0.25f, 2.f, 4.f}; // A, B, D
    auto bytesA = fp8Pattern(M * K * BATCH, 7u);
    auto bytesB = fp8Pattern(K * N * BATCH, 11u);
    std::vector<Fp8> A(bytesA.size()), B(bytesB.size());
    std::memcpy(static_cast<void *>(A.data()), bytesA.data(), bytesA.size());
    std::memcpy(static_cast<void *>(B.data()), bytesB.data(), bytesB.size());
    std::vector<float> bias(M);
    fillSeq(bias.data(), M, -4.f, 0.5f);
    std::vector<Bf16> biasBf16(M);
    for (int i = 0; i < M; ++i) {
      const uint16_t bits = bf16Bits(bias[i]);
      std::memcpy(static_cast<void *>(&biasBf16[i]), &bits, sizeof(bits));
    }
    auto dA = upload(A);
    auto dB = upload(B);
    auto dBias = upload(biasBf16);
    auto dScales = upload(scales);
    const float *sA = alpaka::getPtrNative(dScales);
    const float *sB = sA + 1, *sD = sA + 2;
    auto dCF =
        alpaka::allocAsyncBuf<float, Idx>(queue, static_cast<Idx>(M * N * BATCH));
    auto dC8 = alpaka::allocAsyncBuf<Fp8, Idx>(queue, static_cast<Idx>(M * N));

    for (Epilogue epi :
         {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias}) {
      const std::string tag =
          " TN epilogue " + std::to_string(static_cast<int>(epi));
      auto ref = refFp8Gemm(bytesA.data(), bytesB.data(), bias.data(), M, N, K,
                            alpha, scales[0], scales[1], true, false, epi, fnuz);
      blas.matmulFp8Fp32('T', 'N', M, N, K, alpha, alpaka::getPtrNative(dA), sA,
                         alpaka::getPtrNative(dB), sB,
                         alpaka::getPtrNative(dBias), alpaka::getPtrNative(dCF),
                         epi);
      // the download copies the whole (batch-sized) buffer
      checkClose(download(dCF, M * N * BATCH).data(), ref.data(), M * N,
                 "matmulFp8Fp32" + tag, 1e-3f, 1e-2f);

      // E4M3 output: scaleD * result, rounded, within half a step
      blas.matmulFp8Fp8('T', 'N', M, N, K, alpha, alpaka::getPtrNative(dA), sA,
                        alpaka::getPtrNative(dB), sB,
                        alpaka::getPtrNative(dBias), alpaka::getPtrNative(dC8),
                        sD, epi);
      const auto actual8 = download(dC8, M * N);
      std::vector<float> dec(M * N), expected(M * N);
      for (int i = 0; i < M * N; ++i) {
        uint8_t bits;
        std::memcpy(&bits, static_cast<const void *>(&actual8[i]), 1);
        dec[i] = refFp8ToFloat(bits, fnuz);
        expected[i] = std::max(-refFp8Max(fnuz),
                           std::min(refFp8Max(fnuz), scales[2] * ref[i]));
      }
      checkClose(dec.data(), expected.data(), M * N, "matmulFp8Fp8" + tag,
                 1.f / 16.f, std::ldexp(1.f, -10));
    }

    // strided-batched, A shared and B per batch, then the reverse
    for (bool sharedA : {true, false})
      for (Epilogue epi : {Epilogue::Default, Epilogue::ReluBias}) {
        const long long strideA = sharedA ? 0 : M * K;
        const long long strideB = sharedA ? K * N : 0;
        const std::string name =
            std::string("matmulFp8Fp32StridedBatched") +
            (sharedA ? " A shared" : " B shared") + " epilogue " +
            std::to_string(static_cast<int>(epi));
        std::vector<float> expected(M * N * BATCH);
        for (int b = 0; b < BATCH; ++b) {
          auto ref = refFp8Gemm(bytesA.data() + b * strideA,
                                bytesB.data() + b * strideB, bias.data(), M, N,
                                K, alpha, scales[0], scales[1], true, false,
                                epi, fnuz);
          std::copy(ref.begin(), ref.end(), expected.begin() + b * M * N);
        }
        blas.matmulFp8Fp32StridedBatched(
            'T', 'N', M, N, K, alpha, alpaka::getPtrNative(dA), sA, strideA,
            alpaka::getPtrNative(dB), sB, strideB, alpaka::getPtrNative(dBias),
            alpaka::getPtrNative(dCF), M * N, BATCH, epi);
        checkClose(download(dCF, M * N * BATCH).data(), expected.data(),
                   M * N * BATCH, name, 1e-3f, 1e-2f);
      }
  }
}
