// CPU backend tests, included from test.cc

static void runCpuTests() {
  std::cout << "\n=== CPU Tests ===\n";

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  sofieBLAS<alpaka::TagCpuSerial> blas(queue, {.quantization = true});

  constexpr int M = 4, N = 3, K = 5;

  // Allocate host buffers
  auto hA = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * K));
  auto hB = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * N));
  auto hC = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));
  auto hBias = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));

  float *A = alpaka::getPtrNative(hA);
  float *B = alpaka::getPtrNative(hB);
  float *C = alpaka::getPtrNative(hC);
  float *bias = alpaka::getPtrNative(hBias);

  fillSeq(A, M * K);
  fillSeq(B, K * N, 1.f, 0.5f);
  fillSeq(bias, M * N, 0.1f, 0.1f);

  std::vector<float> ref(M * N);

  // --- matmul NN ---
  fillVal(C, M * N, 0.f);
  blas.matmul('N', 'N', M, N, K, 1.f, hA, hB, 0.f, hC);
  std::copy(C, C + M * N, ref.data());
  std::fill(ref.begin(), ref.end(), 0.f);
  refMatmul(ref.data(), A, B, M, N, K, 1.f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::matmul NN");

  // --- matmul TN  (A^T: K×M physical → M×K logical) ---
  {
    auto hAt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * M));
    float *At = alpaka::getPtrNative(hAt);
    fillSeq(At, K * M);
    fillVal(C, M * N, 0.f);
    blas.matmul('T', 'N', M, N, K, 1.f, hAt, hB, 0.f, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refMatmul(ref.data(), At, B, M, N, K, 1.f, 0.f, true, false);
    checkClose(C, ref.data(), M * N, "cpu::matmul TN");
  }

  // --- matmul NT ---
  {
    auto hBt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(N * K));
    float *Bt = alpaka::getPtrNative(hBt);
    fillSeq(Bt, N * K, 1.f, 0.5f);
    fillVal(C, M * N, 0.f);
    blas.matmul('N', 'T', M, N, K, 1.f, hA, hBt, 0.f, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refMatmul(ref.data(), A, Bt, M, N, K, 1.f, 0.f, false, true);
    checkClose(C, ref.data(), M * N, "cpu::matmul NT");
  }

  // --- matmul TT ---
  {
    auto hAt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * M));
    auto hBt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(N * K));
    float *At = alpaka::getPtrNative(hAt);
    float *Bt = alpaka::getPtrNative(hBt);
    fillSeq(At, K * M);
    fillSeq(Bt, N * K, 1.f, 0.5f);
    fillVal(C, M * N, 0.f);
    blas.matmul('T', 'T', M, N, K, 1.f, hAt, hBt, 0.f, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refMatmul(ref.data(), At, Bt, M, N, K, 1.f, 0.f, true, true);
    checkClose(C, ref.data(), M * N, "cpu::matmul TT");
  }

  // --- matmul: alpha scaling ---
  fillVal(C, M * N, 0.f);
  blas.matmul('N', 'N', M, N, K, 2.5f, hA, hB, 0.f, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refMatmul(ref.data(), A, B, M, N, K, 2.5f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::matmul alpha=2.5");

  // --- matmul: beta accumulation ---
  fillSeq(C, M * N, 10.f); // unroundedRef-fill C
  blas.matmul('N', 'N', M, N, K, 1.f, hA, hB, 0.5f, hC);
  {
    std::vector<float> C0(M * N);
    fillSeq(C0.data(), M * N, 10.f);
    refMatmul(ref.data(), A, B, M, N, K, 1.f, 0.5f, false, false);
    std::copy(C0.begin(), C0.end(), ref.data());
    refMatmul(ref.data(), A, B, M, N, K, 1.f, 0.5f, false, false);
  }
  checkClose(C, ref.data(), M * N, "cpu::matmul beta=0.5");

  // --- gemm NN (beta=0, no prior accumulation) ---
  fillVal(C, M * N, 0.f);
  fillSeq(bias, M * N, 0.1f, 0.1f);
  blas.gemm('N', 'N', M, N, K, 1.f, hA, hB, 0.f, hBias, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemm(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::gemm NN beta=0");

  // --- gemm NN (beta=1 accumulation) ---
  fillVal(C, M * N, 0.f);
  blas.gemm('N', 'N', M, N, K, 1.f, hA, hB, 1.f, hBias, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemm(ref.data(), A, B, bias, M, N, K, 1.f, 1.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::gemm NN beta=1");

  // --- gemm TN ---
  {
    auto hAt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * M));
    float *At = alpaka::getPtrNative(hAt);
    fillSeq(At, K * M);
    fillVal(C, M * N, 0.f);
    blas.gemm('T', 'N', M, N, K, 1.f, hAt, hB, 0.f, hBias, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemm(ref.data(), At, B, bias, M, N, K, 1.f, 0.f, true, false);
    checkClose(C, ref.data(), M * N, "cpu::gemm TN");
  }

  // --- gemmrelu: all-positive matmul result stays unchanged ---
  {
    // A and B with positive values ensure result is positive before bias
    auto hAp = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * K));
    auto hBp = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * N));
    auto hBiasp = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));
    float *Ap = alpaka::getPtrNative(hAp);
    float *Bp = alpaka::getPtrNative(hBp);
    float *biasp = alpaka::getPtrNative(hBiasp);
    fillSeq(Ap, M * K, 0.1f, 0.1f);
    fillSeq(Bp, K * N, 0.1f, 0.1f);
    fillVal(biasp, M * N, 0.f);
    fillVal(C, M * N, 0.f);
    blas.gemmrelu('N', 'N', M, N, K, 1.f, hAp, hBp, 0.f, hBiasp, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemmRelu(ref.data(), Ap, Bp, biasp, M, N, K, 1.f, 0.f, false, false);
    checkClose(C, ref.data(), M * N, "cpu::gemmrelu all-positive");
  }

  // --- gemmrelu: negative values clamped to zero ---
  {
    // Use alpha=-1 to force negative results
    auto hBiasz = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));
    fillVal(alpaka::getPtrNative(hBiasz), M * N, 0.f);
    fillVal(C, M * N, 0.f);
    blas.gemmrelu('N', 'N', M, N, K, -1.f, hA, hB, 0.f, hBiasz, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemmRelu(ref.data(), A, B, alpaka::getPtrNative(hBiasz), M, N, K, -1.f,
                0.f, false, false);
    checkClose(C, ref.data(), M * N, "cpu::gemmrelu alpha=-1 (clamped)");
  }

  // --- gemmrelu with bias ---
  fillVal(C, M * N, 0.f);
  fillSeq(bias, M * N, -5.f, 2.f);
  blas.gemmrelu('N', 'N', M, N, K, 1.f, hA, hB, 0.f, hBias, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmRelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::gemmrelu with mixed bias");

  // --- gemmgelu NN ---
  fillVal(C, M * N, 0.f);
  fillVal(bias, M * N, 0.f);
  blas.gemmgelu('N', 'N', M, N, K, 1.f, hA, hB, 0.f, hBias, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmGelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::gemmgelu NN");

  // --- gemmgelu with bias ---
  fillVal(C, M * N, 0.f);
  fillSeq(bias, M * N, -2.f, 0.5f);
  blas.gemmgelu('N', 'N', M, N, K, 1.f, hA, hB, 0.f, hBias, hC);
  std::fill(ref.begin(), ref.end(), 0.f);
  refGemmGelu(ref.data(), A, B, bias, M, N, K, 1.f, 0.f, false, false);
  checkClose(C, ref.data(), M * N, "cpu::gemmgelu with bias");

  // --- gemmgelu TN ---
  {
    auto hAt = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(K * M));
    float *At = alpaka::getPtrNative(hAt);
    fillSeq(At, K * M);
    fillVal(C, M * N, 0.f);
    fillVal(bias, M * N, 0.f);
    blas.gemmgelu('T', 'N', M, N, K, 1.f, hAt, hB, 0.f, hBias, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    refGemmGelu(ref.data(), At, B, bias, M, N, K, 1.f, 0.f, true, false);
    checkClose(C, ref.data(), M * N, "cpu::gemmgelu TN");
  }

  // --- edge: zero matrix ---
  {
    auto hZ = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * K));
    fillVal(alpaka::getPtrNative(hZ), M * K, 0.f);
    fillVal(C, M * N, 99.f);
    fillVal(bias, M * N, 0.f);
    blas.matmul('N', 'N', M, N, K, 1.f, hZ, hB, 0.f, hC);
    std::fill(ref.begin(), ref.end(), 0.f);
    checkClose(C, ref.data(), M * N, "cpu::matmul zero-A");
  }

  // --- int8 matmul ---
  {
    auto hAi = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(M * K));
    auto hBi = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(K * N));
    auto hCi = alpaka::allocBuf<int32_t, Idx>(dev, static_cast<Idx>(M * N));
    int8_t *Ai = alpaka::getPtrNative(hAi);
    int8_t *Bi = alpaka::getPtrNative(hBi);
    int32_t *Ci = alpaka::getPtrNative(hCi);
    fillSeqI8(Ai, M * K, 1, 1);
    fillSeqI8(Bi, K * N, -2, 1);

    std::vector<int32_t> refI8(M * N);

    // --- int8 matmul NN ---
    refMatmulI8(refI8.data(), Ai, Bi, M, N, K, false, false);
    blas.int8Matmul('N', 'N', M, N, K, hAi, hBi, hCi);
    checkEqual(Ci, refI8.data(), M * N, "cpu::int8Matmul NN");

    // --- int8 matmul TN ---
    {
      auto hAit = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(K * M));
      int8_t *Ait = alpaka::getPtrNative(hAit);
      fillSeqI8(Ait, K * M, 1, 1);
      refMatmulI8(refI8.data(), Ait, Bi, M, N, K, true, false);
      blas.int8Matmul('T', 'N', M, N, K, hAit, hBi, hCi);
      checkEqual(Ci, refI8.data(), M * N, "cpu::int8Matmul TN");
    }

    // --- int8 matmul NT ---
    {
      auto hBit = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(N * K));
      int8_t *Bit = alpaka::getPtrNative(hBit);
      fillSeqI8(Bit, N * K, -2, 1);
      refMatmulI8(refI8.data(), Ai, Bit, M, N, K, false, true);
      blas.int8Matmul('N', 'T', M, N, K, hAi, hBit, hCi);
      checkEqual(Ci, refI8.data(), M * N, "cpu::int8Matmul NT");
    }

    // --- int8 matmul TT ---
    {
      auto hAit = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(K * M));
      auto hBit = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(N * K));
      int8_t *Ait = alpaka::getPtrNative(hAit);
      int8_t *Bit = alpaka::getPtrNative(hBit);
      fillSeqI8(Ait, K * M, 1, 1);
      fillSeqI8(Bit, N * K, -2, 1);
      refMatmulI8(refI8.data(), Ait, Bit, M, N, K, true, true);
      blas.int8Matmul('T', 'T', M, N, K, hAit, hBit, hCi);
      checkEqual(Ci, refI8.data(), M * N, "cpu::int8Matmul TT");
    }

    // --- int8 matmul: zero A ---
    {
      auto hZero = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(M * K));
      int8_t *Zero = alpaka::getPtrNative(hZero);
      std::fill(Zero, Zero + M * K, int8_t{0});
      std::fill(refI8.begin(), refI8.end(), 0);
      blas.int8Matmul('N', 'N', M, N, K, hZero, hBi, hCi);
      checkEqual(Ci, refI8.data(), M * N, "cpu::int8Matmul zero-A");
    }
  }

  // --- leading dimensions larger than the number of rows ---
  {
    std::vector<float> Bn(K * N), Bd(M * N);
    fillSeq(Bn.data(), K * N, 1.f, 0.5f);
    for (bool tA : {false, true}) {
      const int rowsA = tA ? K : M, colsA = tA ? M : K;
      const unsigned lda = rowsA + 3, ldb = K + 2;
      std::vector<float> An(M * K);
      fillSeq(An.data(), M * K, 0.3f, 0.2f);
      auto pA = padColMajor(An.data(), rowsA, colsA, lda);
      auto pB = padColMajor(Bn.data(), K, N, ldb);
      const std::string tag = std::string(tA ? "T" : "N") + "N";

      std::fill(ref.begin(), ref.end(), 0.f);
      refMatmul(ref.data(), An.data(), Bn.data(), M, N, K, 1.f, 0.f, tA, false);
      fillVal(C, M * N, 0.f);
      blas.matmul(tA ? 'T' : 'N', 'N', M, N, K, 1.f, pA.data(), lda, pB.data(),
                  ldb, 0.f, C);
      checkClose(C, ref.data(), M * N, "cpu::matmul ld " + tag);

      refGemmRelu(ref.data(), An.data(), Bn.data(), bias, M, N, K, 1.f, 0.f,
                  tA, false);
      blas.gemmrelu(tA ? 'T' : 'N', 'N', M, N, K, 1.f, pA.data(), lda,
                    pB.data(), ldb, 0.f, bias, C);
      checkClose(C, ref.data(), M * N, "cpu::gemmrelu ld " + tag);
    }
  }

  // --- batched multiply with a fused epilogue ---
  {
    constexpr int BATCH = 3, LDA = M + 2;
    for (bool sharedA : {true, false})
      for (Epilogue epi :
           {Epilogue::Bias, Epilogue::ReluBias, Epilogue::GeluBias,
            Epilogue::Relu, Epilogue::Gelu}) {
        const long long strideA = sharedA ? 0 : LDA * K;
        const long long strideB = sharedA ? K * N : 0;
        const long long strideBias = sharedA ? M : 0;
        std::vector<float> denseA(M * K * (sharedA ? 1 : BATCH));
        fillSeq(denseA.data(), static_cast<int>(denseA.size()), -1.f, 0.3f);
        std::vector<float> padA(LDA * K * (sharedA ? 1 : BATCH), 99.f);
        for (size_t b = 0; b < (sharedA ? 1u : BATCH); ++b)
          for (int p = 0; p < K; ++p)
            for (int i = 0; i < M; ++i)
              padA[b * LDA * K + p * LDA + i] = denseA[b * M * K + p * M + i];
        std::vector<float> Bb(K * N * (sharedA ? BATCH : 1));
        fillSeq(Bb.data(), static_cast<int>(Bb.size()), -2.f, 0.2f);
        std::vector<float> biasv(M * BATCH);
        fillSeq(biasv.data(), static_cast<int>(biasv.size()), -1.5f, 0.4f);
        std::vector<float> actual(M * N * BATCH), expected(M * N * BATCH);
        refBatchedEpilogue(expected.data(), denseA.data(), M, sharedA ? 0 : M * K,
                           Bb.data(), strideB, biasv.data(), strideBias, M, N,
                           K, BATCH, epi);
        blas.gemmStridedBatched('N', 'N', M, N, K, 1.f, padA.data(), LDA,
                                strideA, Bb.data(), K, strideB, 0.f, actual.data(),
                                M, M * N, BATCH, epi, biasv.data(), strideBias);
        checkClose(actual.data(), expected.data(), M * N * BATCH,
                   std::string("cpu::gemmStridedBatched epilogue ") +
                       (sharedA ? "A shared " : "B shared ") +
                       std::to_string(static_cast<int>(epi)));
      }
  }

  // --- edge: identity-like (square, known result) ---
  {
    constexpr int S = 3;
    auto hI = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(S * S));
    auto hX = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(S * S));
    auto hY = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(S * S));
    float *I = alpaka::getPtrNative(hI);
    float *X = alpaka::getPtrNative(hX);
    float *Y = alpaka::getPtrNative(hY);
    fillVal(I, S * S, 0.f);
    for (int i = 0; i < S; ++i)
      I[i * S + i] = 1.f;
    fillSeq(X, S * S);
    fillVal(Y, S * S, 0.f);
    blas.matmul('N', 'N', S, S, S, 1.f, hI, hX, 0.f, hY);
    checkClose(Y, X, S * S, "cpu::matmul identity×X=X");
  }
}

static void runCpuDlf16Tests() {
  std::cout << "\n=== CPU dlf16 tests ===\n";
  using Dlf16 = SofieDlf16;
  auto checkBits = [](float value, std::uint16_t expected) {
    const auto actual = sofieblas::dlf16::encode(value);
    if (actual != expected) {
      std::cerr << "  FAIL [dlf16 encode] expected 0x" << std::hex << expected
                << ", got 0x" << actual << std::dec << "\n";
      ++gFailures;
    }
  };
  checkBits(0.f, 0x0000);
  checkBits(-0.f, 0x0000);
  checkBits(1.f, 0x3e00);
  checkBits(-1.f, 0xbe00);
  checkBits(1.f + 0x1p-10f, 0x3e01); // halfway rounds up in magnitude
  checkBits(-1.f - 0x1p-10f, 0xbe01);
  checkBits(0x1p-31f, 0x0001); // 0x0000 is reserved for zero
  checkBits(0x1p-32f, 0x0000);
  checkBits(sofieblas::dlf16::fromBits(0x2f804000u), 0x0001);
  checkBits(std::numeric_limits<float>::infinity(), 0x7fff);
  checkBits(-std::numeric_limits<float>::infinity(), 0x7fff);
  checkBits(std::numeric_limits<float>::quiet_NaN(), 0x7fff);

  for (unsigned raw = 0; raw <= 0xffff; ++raw) {
    const unsigned magnitude = raw & 0x7fff;
    if (magnitude == 0 || magnitude == 0x7fff)
      continue;
    if (sofieblas::dlf16::encode(sofieblas::dlf16::decode(raw)) != raw) {
      std::cerr << "  FAIL [dlf16 roundtrip] bits 0x" << std::hex << raw
                << std::dec << "\n";
      ++gFailures;
      break;
    }
  }

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  sofieBLAS<alpaka::TagCpuSerial> blas(queue);
  static_assert(sizeof(typename decltype(blas)::Dlf16Type) == 2);
  const Dlf16 a[] = {Dlf16{1.f}, Dlf16{2.f}, Dlf16{3.f}, Dlf16{4.f}};
  const Dlf16 b[] = {Dlf16{5.f}, Dlf16{6.f}, Dlf16{7.f}, Dlf16{8.f}};
  const float bias[] = {0.5f, -0.5f};
  const Dlf16 biasD[] = {Dlf16{0.5f}, Dlf16{-0.5f}};
  const float input[] = {1.f, 1.f, 1.f, 1.f};
  const Dlf16 inputD[] = {Dlf16{1.f}, Dlf16{1.f}, Dlf16{1.f}, Dlf16{1.f}};
  const float expected[] = {24.f, 34.f, 32.f, 46.f};
  float out[4] = {};
  blas.matmulDlf16Fp32('N', 'N', 2, 2, 2, 1.f, a, b, 0.5f, bias,
                       input, out, Epilogue::ReluBias);
  checkClose(out, expected, 4, "cpu::matmulDlf16Fp32 separate C", 0.f, 0.f);
  Dlf16 outD[4] = {};
  blas.matmulDlf16Dlf16('N', 'N', 2, 2, 2, 1.f, a, b, 0.5f, biasD,
                        inputD, outD, Epilogue::ReluBias);
  float decoded[4];
  for (int i = 0; i < 4; ++i)
    decoded[i] = static_cast<float>(outD[i]);
  checkClose(decoded, expected, 4, "cpu::matmulDlf16Dlf16 separate C", 0.f,
             0.f);

  const Dlf16 batchesB[] = {Dlf16{5.f}, Dlf16{6.f}, Dlf16{7.f}, Dlf16{8.f},
                            Dlf16{1.f}, Dlf16{0.f}, Dlf16{0.f}, Dlf16{1.f}};
  float batchedOut[8] = {};
  blas.matmulDlf16Fp32StridedBatched('N', 'N', 2, 2, 2, 1.f, a, 0,
                                      batchesB, 4, 0.f,
                                      static_cast<const float *>(nullptr),
                                      batchedOut, 4, 2);
  const float expectedBatched[] = {23.f, 34.f, 31.f, 46.f,
                                   1.f, 2.f, 3.f, 4.f};
  checkClose(batchedOut, expectedBatched, 8,
             "cpu::matmulDlf16Fp32StridedBatched", 0.f, 0.f);

  // Each product is representable, but their sum is halfway between DLF16
  // values. The GEMM must accumulate in float32 and round only at the output.
  const Dlf16 roundingA[] = {Dlf16{1.f + 0x1p-9f}, Dlf16{0.5f}};
  const Dlf16 roundingB[] = {Dlf16{0.5f}, Dlf16{1.f},
                             Dlf16{-0.5f}, Dlf16{-1.f}};
  const float expectedMidpoint[] = {1.f + 0x1p-10f};
  float midpointOut[] = {0.f};
  blas.matmulDlf16Fp32('N', 'N', 1, 1, 2, 1.f, roundingA, roundingB,
                        0.f, static_cast<const float *>(nullptr), midpointOut);
  checkClose(midpointOut, expectedMidpoint, 1,
             "cpu::matmulDlf16Fp32 midpoint", 0.f, 0.f);

  constexpr std::uint16_t expectedRounded[] = {0x3e01, 0xbe01};
  Dlf16 roundedOut[2] = {};
  blas.matmulDlf16Dlf16StridedBatched(
      'N', 'N', 1, 1, 2, 1.f, roundingA, 0, roundingB, 2, 0.f,
      static_cast<const Dlf16 *>(nullptr), roundedOut, 1, 2);
  checkDlf16Bits(roundedOut, expectedRounded, 2,
                 "cpu::matmulDlf16Dlf16StridedBatched midpoint");

  const Dlf16 residual[] = {Dlf16{0.5f}, Dlf16{-0.5f}};
  Dlf16 separateOut[] = {Dlf16{7.f}, Dlf16{7.f}};
  blas.matmulDlf16Dlf16StridedBatched(
      'N', 'N', 1, 1, 2, 1.f, roundingA, 0, roundingB, 2, 1.f,
      static_cast<const Dlf16 *>(nullptr), residual, separateOut, 1, 2);
  constexpr std::uint16_t expectedSeparate[] = {0x3f01, 0xbf01};
  constexpr std::uint16_t expectedResidual[] = {0x3c00, 0xbc00};
  checkDlf16Bits(separateOut, expectedSeparate, 2,
                 "cpu::matmulDlf16Dlf16StridedBatched separate C");
  checkDlf16Bits(residual, expectedResidual, 2,
                 "cpu::matmulDlf16Dlf16StridedBatched C unchanged");
}

// int8-output, per-row alpha, strided-batched and fp8 GEMMs
static void runCpuQuantizedTests() {
  std::cout << "\n=== CPU quantized tests ===\n";

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  using Blas = sofieBLAS<alpaka::TagCpuSerial>;
  checkQuantizationOption<Blas>(queue, "cpu::quantization option");
  Blas blas(queue, {.quantization = true});
  using Fp8 = typename Blas::Fp8E4M3Type;
  using Bf16 = typename Blas::Bf16Type;
  static_assert(sizeof(Fp8) == 1 && sizeof(Bf16) == 2);

  // ---- int8 output: float alpha, float bias, epilogue ----
  {
    // alpha = 0.5 lands odd sums on x.5 (ties go to even), alpha = 3
    // saturates
    constexpr int M = 8, N = 4, K = 8;
    std::vector<int8_t> A(M * K), B(K * N);
    fillI8Pattern(A, B);
    std::vector<float> bias(M);
    fillSeq(bias.data(), M, -6.f, 2.f);
    auto hA = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(M * K));
    auto hB = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(K * N));
    auto hBias = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M));
    auto hC = alpaka::allocBuf<int8_t, Idx>(dev, static_cast<Idx>(M * N));
    std::copy(A.begin(), A.end(), alpaka::getPtrNative(hA));
    std::copy(B.begin(), B.end(), alpaka::getPtrNative(hB));
    std::copy(bias.begin(), bias.end(), alpaka::getPtrNative(hBias));

    struct Case {
      char transA, transB;
      float alpha;
      Epilogue epilogue;
      const char *name;
    };
    for (Case c : {Case{'N', 'N', 1.f / 3.f, Epilogue::Default, "NN"},
                   Case{'T', 'N', 0.5f, Epilogue::Default, "TN ties"},
                   Case{'N', 'T', 0.5f, Epilogue::Bias, "NT bias ties"},
                   Case{'T', 'T', 1.f / 3.f, Epilogue::ReluBias, "TT relu bias"},
                   Case{'N', 'N', 0.5f, Epilogue::Relu, "relu"},
                   Case{'N', 'N', 0.5f, Epilogue::Gelu, "gelu"},
                   Case{'N', 'N', 0.5f, Epilogue::Gelu, "gelu"},
                   Case{'N', 'N', 3.f, Epilogue::Default, "saturated"}}) {
      std::vector<int8_t> ref(M * N);
      std::vector<float> unroundedRef(M * N);
      refMatmulI8Out(ref.data(), A.data(), B.data(), bias.data(), M, N, K,
                     c.alpha, c.transA == 'T', c.transB == 'T', c.epilogue,
                     nullptr, unroundedRef.data());
      blas.int8Matmul(c.transA, c.transB, M, N, K, c.alpha, hA, hB, hBias, hC,
                      c.epilogue);
      checkEqualI8Ties(alpaka::getPtrNative(hC), ref.data(), unroundedRef.data(), M * N,
                       std::string("cpu::int8Matmul int8 out ") + c.name);
      std::vector<int8_t> raw(M * N);
      blas.int8Matmul(c.transA, c.transB, M, N, K, c.alpha, A.data(),
                      B.data(), bias.data(), raw.data(), c.epilogue);
      checkEqualI8Ties(raw.data(), ref.data(), unroundedRef.data(), M * N,
                       std::string("cpu::int8Matmul int8 out raw ") + c.name);
    }

    // ---- per-row alpha ----
    std::vector<float> alphaVec(M);
    for (int i = 0; i < M; ++i)
      alphaVec[i] = (i % 3 == 0) ? 0.5f : 0.125f * static_cast<float>(i + 1);
    auto hAlpha = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M));
    std::copy(alphaVec.begin(), alphaVec.end(), alpaka::getPtrNative(hAlpha));
    for (Epilogue epi : {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias,
                         Epilogue::GeluBias, Epilogue::Relu, Epilogue::Gelu}) {
      std::vector<int8_t> ref(M * N);
      std::vector<float> unroundedRef(M * N);
      refMatmulI8Out(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 0.f,
                     true, false, epi, alphaVec.data(), unroundedRef.data());
      blas.int8MatmulVectorAlpha('T', 'N', M, N, K, hAlpha, hA, hB, hBias, hC,
                                 epi);
      checkEqualI8Ties(alpaka::getPtrNative(hC), ref.data(), unroundedRef.data(), M * N,
                       "cpu::int8MatmulVectorAlpha epilogue " +
                           std::to_string(static_cast<int>(epi)));
    }
    {
      // no bias epilogue, null bias, raw pointers
      std::vector<int8_t> ref(M * N), actual(M * N);
      std::vector<float> unroundedRef(M * N);
      refMatmulI8Out(ref.data(), A.data(), B.data(), nullptr, M, N, K, 0.f,
                     false, false, Epilogue::Default, alphaVec.data(),
                     unroundedRef.data());
      blas.int8MatmulVectorAlpha('N', 'N', M, N, K, alphaVec.data(), A.data(),
                                 B.data(), nullptr, actual.data(),
                                 Epilogue::Default);
      checkEqualI8Ties(actual.data(), ref.data(), unroundedRef.data(), M * N,
                       "cpu::int8MatmulVectorAlpha raw, null bias");
    }
  }

  // ---- strided-batched int8 (int32 and int8 output) ----
  {
    constexpr int M = 8, N = 4, K = 8, BATCH = 3;
    for (bool sharedA : {true, false}) {
      const long long strideA = sharedA ? 0 : M * K;
      const long long strideB = sharedA ? K * N : 0;
      std::vector<int8_t> A(M * K * (sharedA ? 1 : BATCH)),
          B(K * N * (sharedA ? BATCH : 1));
      fillI8Pattern(A, B);
      std::vector<float> bias(M);
      fillSeq(bias.data(), M, -6.f, 2.f);
      const std::string tag = sharedA ? " A shared" : " B shared";

      std::vector<int32_t> actual32(M * N * BATCH), ref32(M * N * BATCH);
      std::vector<int8_t> actual8(M * N * BATCH), ref8(M * N * BATCH);
      std::vector<float> unroundedRef8(M * N * BATCH);
      for (int b = 0; b < BATCH; ++b) {
        refMatmulI8(ref32.data() + b * M * N, A.data() + b * strideA,
                    B.data() + b * strideB, M, N, K, true, false);
        refMatmulI8Out(ref8.data() + b * M * N, A.data() + b * strideA,
                       B.data() + b * strideB, bias.data(), M, N, K, 0.5f,
                       true, false, Epilogue::ReluBias, nullptr,
                       unroundedRef8.data() + b * M * N);
      }
      blas.int8MatmulStridedBatched('T', 'N', M, N, K, A.data(), strideA,
                                    B.data(), strideB, actual32.data(), M * N,
                                    BATCH);
      checkEqual(actual32.data(), ref32.data(), M * N * BATCH,
                 "cpu::int8MatmulStridedBatched int32" + tag);
      blas.int8MatmulStridedBatched('T', 'N', M, N, K, 0.5f, A.data(),
                                    strideA, B.data(), strideB, bias.data(),
                                    actual8.data(), M * N, BATCH,
                                    Epilogue::ReluBias);
      checkEqualI8Ties(actual8.data(), ref8.data(), unroundedRef8.data(), M * N * BATCH,
                       "cpu::int8MatmulStridedBatched int8 relu bias" + tag);
    }
  }

  // ---- int8 output with a read-only C (a residual) and an output D ----
  {
    // as the GPU test: alpha in 512ths, beta = 3/8, a bias odd in 1024ths
    constexpr int M = 8, N = 4, K = 8, BATCH = 3;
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
    for (float beta : {0.f, 0.375f})
      for (Epilogue epi : {Epilogue::Default, Epilogue::Bias,
                           Epilogue::ReluBias, Epilogue::Relu}) {
        const std::string tag =
            " beta=" + std::to_string(beta).substr(0, 5) + " epilogue " +
            std::to_string(static_cast<int>(epi));
        std::vector<int8_t> ref(M * N * BATCH), refV(M * N);
        std::vector<float> unrounded(M * N * BATCH), unroundedV(M * N);
        for (int b = 0; b < BATCH; ++b)
          refMatmulI8Out(ref.data() + b * M * N, A.data(),
                         B.data() + b * K * N, bias.data(), M, N, K, alpha,
                         true, false, epi, nullptr,
                         unrounded.data() + b * M * N, beta,
                         C0.data() + b * M * N);
        refMatmulI8Out(refV.data(), A.data(), B.data(), bias.data(), M, N, K,
                       alpha, true, false, epi, alphaVec.data(),
                       unroundedV.data(), beta, C0.data());
        auto checkC = [&](const std::vector<int8_t> &C, const std::string &name) {
          if (C == C0)
            std::cout << "  PASS  " << name << " C unchanged\n";
          else {
            std::cerr << "  FAIL [" << name << " C unchanged]\n";
            ++gFailures;
          }
        };

        std::vector<int8_t> C = C0, D(M * N * BATCH, int8_t{7});
        blas.int8Matmul('T', 'N', M, N, K, alpha, A.data(), B.data(), beta,
                        bias.data(), C.data(), D.data(), epi);
        checkEqualI8Ties(D.data(), ref.data(), unrounded.data(), M * N,
                         "cpu::int8Matmul separate C" + tag);
        checkC(C, "cpu::int8Matmul separate C" + tag);

        std::fill(D.begin(), D.end(), int8_t{7});
        blas.int8MatmulVectorAlpha('T', 'N', M, N, K, alphaVec.data(), A.data(),
                                   B.data(), beta, bias.data(), C.data(),
                                   D.data(), epi);
        checkEqualI8Ties(D.data(), refV.data(), unroundedV.data(), M * N,
                         "cpu::int8MatmulVectorAlpha separate C" + tag);
        checkC(C, "cpu::int8MatmulVectorAlpha separate C" + tag);

        std::fill(D.begin(), D.end(), int8_t{7});
        blas.int8MatmulStridedBatched('T', 'N', M, N, K, alpha, A.data(), 0,
                                      B.data(), K * N, beta, bias.data(),
                                      C.data(), D.data(), M * N, BATCH, epi);
        checkEqualI8Ties(D.data(), ref.data(), unrounded.data(), M * N * BATCH,
                         "cpu::int8MatmulStridedBatched separate C" + tag);
        checkC(C, "cpu::int8MatmulStridedBatched separate C" + tag);
      }
  }

  // ---- fp8 conversions ----
  {
    bool pass = true;
    for (int b = 0; b < 256; ++b) {
      const Fp8 v{static_cast<uint8_t>(b)};
      const float f = sofieblas::cpu::fp8E4M3ToFloat(v);
      const float r = refFp8ToFloat(static_cast<uint8_t>(b));
      if ((b & 0x7F) == 0x7F) {
        pass &= std::isnan(f) &&
                (sofieblas::cpu::floatToFp8E4M3(f).bits & 0x7F) == 0x7F;
        continue;
      }
      pass &= f == r && sofieblas::cpu::floatToFp8E4M3(f).bits == b;
    }
    struct Enc {
      float x;
      uint8_t bits;
    };
    for (Enc e : {Enc{448.f, 0x7E}, Enc{460.f, 0x7E}, Enc{1e6f, 0x7E},
                  Enc{-1e6f, 0xFE}, Enc{INFINITY, 0x7E},
                  Enc{1.0625f, 0x38},           // tie 1, 1.125 -> 1
                  Enc{1.1875f, 0x3A},           // tie 1.125, 1.25 -> 1.25
                  Enc{std::ldexp(1.f, -10), 0x00}, // tie 0, 2^-9 -> 0
                  Enc{std::ldexp(3.f, -10), 0x02}, // tie 2^-9, 2^-8 -> 2^-8
                  Enc{std::ldexp(15.5f, -10), 0x08}, // rounds up to 2^-6
                  Enc{-0.f, 0x80}}) {
      if (sofieblas::cpu::floatToFp8E4M3(e.x).bits != e.bits) {
        std::cerr << "  fp8 encode " << e.x << " -> "
                  << int(sofieblas::cpu::floatToFp8E4M3(e.x).bits)
                  << " expected " << int(e.bits) << "\n";
        pass = false;
      }
    }
    pass &= sofieblas::cpu::bf16ToFloat(Bf16{bf16Bits(-2.75f)}) == -2.75f;
    if (pass)
      std::cout << "  PASS  cpu::fp8 E4M3 / bf16 conversions\n";
    else {
      std::cerr << "  FAIL [cpu::fp8 E4M3 / bf16 conversions]\n";
      ++gFailures;
    }
  }

  // ---- fp8 GEMMs ----
  {
    constexpr int M = 16, N = 8, K = 32, BATCH = 3;
    const float alpha = 0.5f, scaleA = 0.25f, scaleB = 2.f, scaleD = 4.f;
    auto bytesA = fp8Pattern(M * K * BATCH, 7u);
    auto bytesB = fp8Pattern(K * N * BATCH, 11u);
    std::vector<Fp8> A(bytesA.size()), B(bytesB.size());
    std::memcpy(A.data(), bytesA.data(), bytesA.size());
    std::memcpy(B.data(), bytesB.data(), bytesB.size());
    std::vector<float> bias(M);
    fillSeq(bias.data(), M, -4.f, 0.5f);
    std::vector<Bf16> biasBf16(M);
    for (int i = 0; i < M; ++i)
      biasBf16[i] = Bf16{bf16Bits(bias[i])};

    for (Epilogue epi : {Epilogue::Default, Epilogue::Bias, Epilogue::ReluBias,
                         Epilogue::GeluBias, Epilogue::Relu, Epilogue::Gelu}) {
      const std::string tag = " epilogue " + std::to_string(static_cast<int>(epi));
      for (bool tA : {true, false}) {
        auto ref = refFp8Gemm(bytesA.data(), bytesB.data(), bias.data(), M, N,
                              K, alpha, scaleA, scaleB, tA, false, epi);
        std::vector<float> actual(M * N);
        blas.matmulFp8Fp32(tA ? 'T' : 'N', 'N', M, N, K, alpha, A.data(),
                           &scaleA, B.data(), &scaleB, biasBf16.data(),
                           actual.data(), epi);
        checkClose(actual.data(), ref.data(), M * N,
                   std::string("cpu::matmulFp8Fp32 ") + (tA ? "TN" : "NN") +
                       tag,
                   1e-5f, 1e-4f);

        // fp8 C: scaleD * result, rounded to E4M3: within half a step
        std::vector<Fp8> actual8(M * N);
        blas.matmulFp8Fp8(tA ? 'T' : 'N', 'N', M, N, K, alpha, A.data(),
                          &scaleA, B.data(), &scaleB, biasBf16.data(),
                          actual8.data(), &scaleD, epi);
        std::vector<float> dec(M * N), expected(M * N);
        for (int i = 0; i < M * N; ++i) {
          dec[i] = refFp8ToFloat(actual8[i].bits);
          expected[i] = std::max(-448.f, std::min(448.f, scaleD * ref[i]));
        }
        checkClose(dec.data(), expected.data(), M * N,
                   std::string("cpu::matmulFp8Fp8 ") + (tA ? "TN" : "NN") + tag,
                   1.f / 16.f, std::ldexp(1.f, -10));
      }
    }

    // strided-batched, A shared, bias shared
    std::vector<float> expected(M * N * BATCH), actual(M * N * BATCH);
    for (int b = 0; b < BATCH; ++b) {
      auto ref = refFp8Gemm(bytesA.data(), bytesB.data() + b * K * N,
                            bias.data(), M, N, K, alpha, scaleA, scaleB, true,
                            false, Epilogue::ReluBias);
      std::copy(ref.begin(), ref.end(), expected.begin() + b * M * N);
    }
    blas.matmulFp8Fp32StridedBatched('T', 'N', M, N, K, alpha, A.data(),
                                     &scaleA, 0, B.data(), &scaleB, K * N,
                                     biasBf16.data(), actual.data(), M * N, BATCH,
                                     Epilogue::ReluBias);
    checkClose(actual.data(), expected.data(), M * N * BATCH,
               "cpu::matmulFp8Fp32StridedBatched A shared, relu bias", 1e-5f,
               1e-4f);
  }
}

// fp16 GEMMs (not gated by the quantization option, as on the GPU)
static void runCpuFp16Tests() {
  std::cout << "\n=== CPU fp16 tests ===\n";

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  using Blas = sofieBLAS<alpaka::TagCpuSerial>;
  Blas blas(queue); // no {.quantization = true}
  using Fp16 = typename Blas::Fp16Type;
  static_assert(sizeof(Fp16) == 2);

  auto toHalf = [](const std::vector<float> &v) {
    std::vector<Fp16> h(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      h[i] = sofieblas::cpu::floatToFp16(v[i]);
    return h;
  };
  auto fromHalf = [](const std::vector<Fp16> &h) {
    std::vector<float> v(h.size());
    for (std::size_t i = 0; i < h.size(); ++i)
      v[i] = sofieblas::cpu::fp16ToFloat(h[i]);
    return v;
  };

  // ---- conversions, over every binary16 number ----
  {
    bool pass = true;
    auto fail = [&](const std::string &what, unsigned bits) {
      std::cerr << "  fp16 " << what << " at bits 0x" << std::hex << bits
                << std::dec << "\n";
      pass = false;
    };
    for (unsigned b = 0; b < 0x10000; ++b) {
      const float f = sofieblas::cpu::fp16ToFloat(Fp16{static_cast<uint16_t>(b)});
      if ((b & 0x7C00u) == 0x7C00u && (b & 0x3FFu)) {
        if (!std::isnan(f) || !std::isnan(sofieblas::cpu::fp16ToFloat(
                                  sofieblas::cpu::floatToFp16(f))))
          fail("NaN", b);
      } else if (sofieblas::cpu::floatToFp16(f).bits != b)
        fail("round trip", b);
    }
    // between two neighbours: the midpoint goes to the even one, a little
    // below it to the lower, a little above it to the upper
    for (unsigned b = 0; b < 0x7C00u; ++b) {
      const float lo = sofieblas::cpu::fp16ToFloat(Fp16{static_cast<uint16_t>(b)});
      const float hi =
          b + 1 == 0x7C00u
              ? 65536.f
              : sofieblas::cpu::fp16ToFloat(Fp16{static_cast<uint16_t>(b + 1)});
      const float mid = 0.5f * (lo + hi);
      const unsigned even = (b & 1u) ? b + 1 : b;
      if (sofieblas::cpu::floatToFp16(mid).bits != even)
        fail("tie", b);
      if (sofieblas::cpu::floatToFp16(std::nextafter(mid, 0.f)).bits != b)
        fail("round down", b);
      if (sofieblas::cpu::floatToFp16(std::nextafter(mid, 1e9f)).bits != b + 1)
        fail("round up", b);
      if (sofieblas::cpu::floatToFp16(-mid).bits != (0x8000u | even))
        fail("negative tie", b);
    }
    for (float x : {INFINITY, 1e9f, 65520.f})
      if (sofieblas::cpu::floatToFp16(x).bits != 0x7C00 ||
          sofieblas::cpu::floatToFp16(-x).bits != 0xFC00)
        fail("overflow", 0);
    if (sofieblas::cpu::floatToFp16(65519.f).bits != 0x7BFF)
      fail("largest", 0);
    if (sofieblas::cpu::floatToFp16(-0.f).bits != 0x8000)
      fail("negative zero", 0);
    if (pass)
      std::cout << "  PASS  cpu::fp16 conversions\n";
    else {
      std::cerr << "  FAIL [cpu::fp16 conversions]\n";
      ++gFailures;
    }
  }

  // ---- transposes, alpha and beta, epilogues ----
  {
    // multiples of 0.25 below 16: exact in half, and every sum is exact in float
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N), bias(M), C0(M * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    fillSeq(bias.data(), M, -4.f, 1.f);
    fillSeq(C0.data(), M * N, 1.f, 0.25f);
    const auto hA = toHalf(A), hB = toHalf(B), hBias = toHalf(bias);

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
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Bias, "bias"},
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

      std::vector<float> cF = C0;
      blas.matmulFp16Fp32(c.transA, c.transB, M, N, K, c.alpha, hA.data(),
                          hB.data(), c.beta, bias.data(), cF.data(),
                          c.epilogue);
      checkClose(cF.data(), ref.data(), M * N,
                 std::string("cpu::matmulFp16Fp32 ") + c.name, tol, tol);

      // a half C: the float result rounded to half
      auto cH = toHalf(C0);
      blas.matmulFp16Fp16(c.transA, c.transB, M, N, K, c.alpha, hA.data(),
                          hB.data(), c.beta, hBias.data(), cH.data(),
                          c.epilogue);
      checkClose(fromHalf(cH).data(), fromHalf(toHalf(ref)).data(), M * N,
                 std::string("cpu::matmulFp16Fp16 ") + c.name, tol, tol);
    }

    // the same through alpaka buffers
    auto bA = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(M * K));
    auto bB = alpaka::allocBuf<Fp16, Idx>(dev, static_cast<Idx>(K * N));
    auto bBias = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M));
    auto bC = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));
    std::copy(hA.begin(), hA.end(), alpaka::getPtrNative(bA));
    std::copy(hB.begin(), hB.end(), alpaka::getPtrNative(bB));
    std::copy(bias.begin(), bias.end(), alpaka::getPtrNative(bBias));
    fillVal(alpaka::getPtrNative(bC), M * N, 0.f);
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                false, false, Epilogue::ReluBias);
    blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, bA, bB, 0.f, bBias, bC,
                        Epilogue::ReluBias);
    checkClose(alpaka::getPtrNative(bC), ref.data(), M * N,
               "cpu::matmulFp16Fp32 alpaka buffers", 1e-6f, 1e-6f);
  }

  // ---- the sum is kept in float and rounded to half only at the end ----
  {
    // row 0 of A is 2048, 1, 1, ..., 1 and B is all ones, so the float sum is
    // 2055. Half numbers above 2048 are 2 apart, so a sum kept in half cannot
    // reach 2055; written as half, 2055 rounds to 2056.
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K, 0.f), B(K * N, 1.f);
    A[0] = 2048.f;
    for (int p = 1; p < K; ++p)
      A[p * M] = 1.f;
    std::vector<float> ref(M * N, 0.f);
    refMatmul(ref.data(), A.data(), B.data(), M, N, K, 1.f, 0.f, false, false);
    const auto hA = toHalf(A), hB = toHalf(B);
    const std::vector<float> zerosF(M * N, 0.f), biasF(M, 0.f);

    auto cF = zerosF;
    blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, hA.data(), hB.data(), 0.f,
                        biasF.data(), cF.data());
    checkClose(cF.data(), ref.data(), M * N,
               "cpu::matmulFp16Fp32 sum kept in float (2055)", 0.f, 0.f);

    auto cH = toHalf(zerosF);
    blas.matmulFp16Fp16('N', 'N', M, N, K, 1.f, hA.data(), hB.data(), 0.f,
                        toHalf(biasF).data(), cH.data());
    checkClose(fromHalf(cH).data(), fromHalf(toHalf(ref)).data(), M * N,
               "cpu::matmulFp16Fp16 rounded to half at the end (2056)", 0.f,
               0.f);
  }

  // ---- a null bias with an epilogue that adds none; one that needs it throws
  {
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    const auto hA = toHalf(A), hB = toHalf(B);
    std::vector<float> ref(M * N, 0.f), actual(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), nullptr, M, N, K, 1.f, 0.f,
                false, false, Epilogue::Relu);
    blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, hA.data(), hB.data(), 0.f,
                        static_cast<const float *>(nullptr), actual.data(),
                        Epilogue::Relu);
    checkClose(actual.data(), ref.data(), M * N, "cpu::matmulFp16Fp32 null bias",
               1e-6f, 1e-6f);
    auto cH = toHalf(actual);
    blas.matmulFp16Fp16('N', 'N', M, N, K, 1.f, hA.data(), hB.data(), 0.f,
                        static_cast<const Fp16 *>(nullptr), cH.data(),
                        Epilogue::Relu);
    checkClose(fromHalf(cH).data(), fromHalf(toHalf(ref)).data(), M * N,
               "cpu::matmulFp16Fp16 null bias", 1e-6f, 1e-6f);
    bool threw = false;
    try {
      blas.matmulFp16Fp32('N', 'N', M, N, K, 1.f, hA.data(), hB.data(), 0.f,
                          static_cast<const float *>(nullptr), actual.data(),
                          Epilogue::Bias);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (threw)
      std::cout << "  PASS  cpu::matmulFp16Fp32 bias epilogue without a bias throws\n";
    else {
      std::cerr << "  FAIL [cpu::matmulFp16Fp32 bias epilogue without a bias]\n";
      ++gFailures;
    }
  }

  // ---- strided-batched, A shared and B per batch, then the reverse ----
  {
    // the GPU test's data: exact float sums, most of them rounded to half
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
    const auto hA = toHalf(A), hB = toHalf(B), hBias = toHalf(bias);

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

          auto cF = C0;
          blas.matmulFp16Fp32StridedBatched('T', 'N', M, N, K, 1.f, hA.data(),
                                            strideA, hB.data(), strideB, beta,
                                            bias.data(), cF.data(), M * N,
                                            BATCH, epi);
          checkClose(cF.data(), ref.data(), M * N * BATCH,
                     "cpu::matmulFp16Fp32StridedBatched" + tag, 0.f, 0.f);

          auto cH = toHalf(C0);
          blas.matmulFp16Fp16StridedBatched('T', 'N', M, N, K, 1.f, hA.data(),
                                            strideA, hB.data(), strideB, beta,
                                            hBias.data(), cH.data(), M * N,
                                            BATCH, epi);
          checkClose(fromHalf(cH).data(), fromHalf(toHalf(ref)).data(),
                     M * N * BATCH,
                     "cpu::matmulFp16Fp16StridedBatched rounded once" + tag,
                     0.f, 0.f);

          // a separate read-only C: the result goes to D, C keeps its values
          const auto inF = C0;
          std::vector<float> outF(M * N * BATCH, 7.f);
          blas.matmulFp16Fp32StridedBatched('T', 'N', M, N, K, 1.f, hA.data(),
                                            strideA, hB.data(), strideB, beta,
                                            bias.data(), inF.data(),
                                            outF.data(), M * N, BATCH, epi);
          checkClose(outF.data(), ref.data(), M * N * BATCH,
                     "cpu::matmulFp16Fp32StridedBatched separate C" + tag, 0.f,
                     0.f);

          const auto inH = toHalf(C0);
          auto outH = toHalf(std::vector<float>(M * N * BATCH, 7.f));
          blas.matmulFp16Fp16StridedBatched('T', 'N', M, N, K, 1.f, hA.data(),
                                            strideA, hB.data(), strideB, beta,
                                            hBias.data(), inH.data(),
                                            outH.data(), M * N, BATCH, epi);
          checkClose(fromHalf(outH).data(), fromHalf(toHalf(ref)).data(),
                     M * N * BATCH,
                     "cpu::matmulFp16Fp16StridedBatched separate C" + tag, 0.f,
                     0.f);
          checkClose(fromHalf(inH).data(), C0.data(), M * N * BATCH,
                     "cpu::matmulFp16Fp16StridedBatched C unchanged" + tag, 0.f,
                     0.f);
        }
  }
}

// bf16 GEMMs (not gated by the quantization option either)
static void runCpuBf16Tests() {
  std::cout << "\n=== CPU bf16 tests ===\n";

  alpaka::PlatformCpu platform{};
  auto dev = alpaka::getDevByIdx(platform, 0u);
  alpaka::Queue<alpaka::DevCpu, alpaka::Blocking> queue{dev};
  using Blas = sofieBLAS<alpaka::TagCpuSerial>;
  Blas blas(queue); // no {.quantization = true}
  using Bf16 = typename Blas::Bf16Type;
  static_assert(sizeof(Bf16) == 2);

  auto toBf16 = [](const std::vector<float> &v) {
    std::vector<Bf16> h(v.size());
    for (std::size_t i = 0; i < v.size(); ++i)
      h[i] = sofieblas::cpu::floatToBf16(v[i]);
    return h;
  };
  auto fromBf16 = [](const std::vector<Bf16> &h) {
    std::vector<float> v(h.size());
    for (std::size_t i = 0; i < h.size(); ++i)
      v[i] = sofieblas::cpu::bf16ToFloat(h[i]);
    return v;
  };

  // ---- conversions, over every bfloat16 number ----
  {
    bool pass = true;
    auto fail = [&](const std::string &what, unsigned bits) {
      std::cerr << "  bf16 " << what << " at bits 0x" << std::hex << bits
                << std::dec << "\n";
      pass = false;
    };
    for (unsigned b = 0; b < 0x10000; ++b) {
      const float f = sofieblas::cpu::bf16ToFloat(Bf16{static_cast<uint16_t>(b)});
      if ((b & 0x7F80u) == 0x7F80u && (b & 0x7Fu)) {
        if (!std::isnan(f) || !std::isnan(sofieblas::cpu::bf16ToFloat(
                                  sofieblas::cpu::floatToBf16(f))))
          fail("NaN", b);
      } else if (sofieblas::cpu::floatToBf16(f).bits != b)
        fail("round trip", b);
    }
    // a float NaN with its payload only in the low half stays NaN, not
    // infinity
    const uint32_t lowNaNBits = 0x7F800001u;
    float lowNaN;
    std::memcpy(&lowNaN, &lowNaNBits, sizeof(lowNaN));
    if (!std::isnan(
            sofieblas::cpu::bf16ToFloat(sofieblas::cpu::floatToBf16(lowNaN))))
      fail("NaN with a low payload", lowNaNBits);
    // between two neighbours: the midpoint (the float with the low half
    // 0x8000) goes to the even one, a little below it to the lower, a little
    // above it to the upper; past the largest number that is infinity
    for (unsigned b = 0; b < 0x7F80u; ++b) {
      const uint32_t midBits = (b << 16) | 0x8000u;
      float mid;
      std::memcpy(&mid, &midBits, sizeof(mid));
      const unsigned even = (b & 1u) ? b + 1 : b;
      if (sofieblas::cpu::floatToBf16(mid).bits != even)
        fail("tie", b);
      if (sofieblas::cpu::floatToBf16(std::nextafter(mid, 0.f)).bits != b)
        fail("round down", b);
      if (sofieblas::cpu::floatToBf16(std::nextafter(mid, INFINITY)).bits !=
          b + 1)
        fail("round up", b);
      if (sofieblas::cpu::floatToBf16(-mid).bits != (0x8000u | even))
        fail("negative tie", b);
    }
    if (pass)
      std::cout << "  PASS  cpu::bf16 conversions\n";
    else {
      std::cerr << "  FAIL [cpu::bf16 conversions]\n";
      ++gFailures;
    }
  }

  // ---- transposes, alpha and beta, epilogues ----
  {
    // multiples of 0.25 below 16: exact in bf16, and every sum is exact in
    // float
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N), bias(M), C0(M * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    fillSeq(bias.data(), M, -4.f, 1.f);
    fillSeq(C0.data(), M * N, 1.f, 0.25f);
    const auto bA = toBf16(A), bB = toBf16(B), bBias = toBf16(bias);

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
                   Case{'N', 'N', 1.f, 0.f, Epilogue::Bias, "bias"},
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

      std::vector<float> cF = C0;
      blas.matmulBf16Fp32(c.transA, c.transB, M, N, K, c.alpha, bA.data(),
                          bB.data(), c.beta, bias.data(), cF.data(),
                          c.epilogue);
      checkClose(cF.data(), ref.data(), M * N,
                 std::string("cpu::matmulBf16Fp32 ") + c.name, tol, tol);

      // a bf16 C: the float result rounded to bf16
      auto cB = toBf16(C0);
      blas.matmulBf16Bf16(c.transA, c.transB, M, N, K, c.alpha, bA.data(),
                          bB.data(), c.beta, bBias.data(), cB.data(),
                          c.epilogue);
      checkClose(fromBf16(cB).data(), fromBf16(toBf16(ref)).data(), M * N,
                 std::string("cpu::matmulBf16Bf16 ") + c.name, tolBf16,
                 tolBf16);
    }

    // the same through alpaka buffers
    auto bufA = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(M * K));
    auto bufB = alpaka::allocBuf<Bf16, Idx>(dev, static_cast<Idx>(K * N));
    auto bufBias = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M));
    auto bufC = alpaka::allocBuf<float, Idx>(dev, static_cast<Idx>(M * N));
    std::copy(bA.begin(), bA.end(), alpaka::getPtrNative(bufA));
    std::copy(bB.begin(), bB.end(), alpaka::getPtrNative(bufB));
    std::copy(bias.begin(), bias.end(), alpaka::getPtrNative(bufBias));
    fillVal(alpaka::getPtrNative(bufC), M * N, 0.f);
    std::vector<float> ref(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), bias.data(), M, N, K, 1.f, 0.f,
                false, false, Epilogue::ReluBias);
    blas.matmulBf16Fp32('N', 'N', M, N, K, 1.f, bufA, bufB, 0.f, bufBias, bufC,
                        Epilogue::ReluBias);
    checkClose(alpaka::getPtrNative(bufC), ref.data(), M * N,
               "cpu::matmulBf16Fp32 alpaka buffers", 1e-6f, 1e-6f);
  }

  // ---- the sum is kept in float and rounded to bf16 only at the end ----
  {
    // row 0 of A is 256, 1, 1, ..., 1 and B is all ones, so the float sum is
    // 263. bf16 numbers above 256 are 2 apart, so a sum kept in bf16 cannot
    // reach 263; written as bf16, 263 rounds to 264.
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K, 0.f), B(K * N, 1.f);
    A[0] = 256.f;
    for (int p = 1; p < K; ++p)
      A[p * M] = 1.f;
    std::vector<float> ref(M * N, 0.f);
    refMatmul(ref.data(), A.data(), B.data(), M, N, K, 1.f, 0.f, false, false);
    const auto bA = toBf16(A), bB = toBf16(B);
    const std::vector<float> zerosF(M * N, 0.f), biasF(M, 0.f);

    auto cF = zerosF;
    blas.matmulBf16Fp32('N', 'N', M, N, K, 1.f, bA.data(), bB.data(), 0.f,
                        biasF.data(), cF.data());
    checkClose(cF.data(), ref.data(), M * N,
               "cpu::matmulBf16Fp32 sum kept in float (263)", 0.f, 0.f);

    auto cB = toBf16(zerosF);
    blas.matmulBf16Bf16('N', 'N', M, N, K, 1.f, bA.data(), bB.data(), 0.f,
                        toBf16(biasF).data(), cB.data());
    checkClose(fromBf16(cB).data(), fromBf16(toBf16(ref)).data(), M * N,
               "cpu::matmulBf16Bf16 rounded to bf16 at the end (264)", 0.f,
               0.f);
  }

  // ---- a null bias with an epilogue that adds none; one that needs it throws
  {
    constexpr int M = 8, N = 4, K = 8;
    std::vector<float> A(M * K), B(K * N);
    fillSeq(A.data(), M * K, -2.f, 0.25f);
    fillSeq(B.data(), K * N, -3.f, 0.25f);
    const auto bA = toBf16(A), bB = toBf16(B);
    std::vector<float> ref(M * N, 0.f), actual(M * N, 0.f);
    refEpilogue(ref.data(), A.data(), B.data(), nullptr, M, N, K, 1.f, 0.f,
                false, false, Epilogue::Relu);
    blas.matmulBf16Fp32('N', 'N', M, N, K, 1.f, bA.data(), bB.data(), 0.f,
                        static_cast<const float *>(nullptr), actual.data(),
                        Epilogue::Relu);
    checkClose(actual.data(), ref.data(), M * N, "cpu::matmulBf16Fp32 null bias",
               1e-6f, 1e-6f);
    auto cB = toBf16(actual);
    blas.matmulBf16Bf16('N', 'N', M, N, K, 1.f, bA.data(), bB.data(), 0.f,
                        static_cast<const Bf16 *>(nullptr), cB.data(),
                        Epilogue::Relu);
    checkClose(fromBf16(cB).data(), fromBf16(toBf16(ref)).data(), M * N,
               "cpu::matmulBf16Bf16 null bias", 1e-6f, 1e-6f);
    bool threw = false;
    try {
      blas.matmulBf16Bf16('N', 'N', M, N, K, 1.f, bA.data(), bB.data(), 0.f,
                          static_cast<const Bf16 *>(nullptr), cB.data(),
                          Epilogue::Bias);
    } catch (const std::invalid_argument &) {
      threw = true;
    }
    if (threw)
      std::cout << "  PASS  cpu::matmulBf16Bf16 bias epilogue without a bias throws\n";
    else {
      std::cerr << "  FAIL [cpu::matmulBf16Bf16 bias epilogue without a bias]\n";
      ++gFailures;
    }
  }

  // ---- strided-batched, A shared and B per batch, then the reverse ----
  {
    // the fp16 test's data, exact in bf16: exact float sums, most of them
    // rounded to bf16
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
    const auto bA = toBf16(A), bB = toBf16(B), bBias = toBf16(bias);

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

          auto cF = C0;
          blas.matmulBf16Fp32StridedBatched('T', 'N', M, N, K, 1.f, bA.data(),
                                            strideA, bB.data(), strideB, beta,
                                            bias.data(), cF.data(), M * N,
                                            BATCH, epi);
          checkClose(cF.data(), ref.data(), M * N * BATCH,
                     "cpu::matmulBf16Fp32StridedBatched" + tag, 0.f, 0.f);

          auto cB = toBf16(C0);
          blas.matmulBf16Bf16StridedBatched('T', 'N', M, N, K, 1.f, bA.data(),
                                            strideA, bB.data(), strideB, beta,
                                            bBias.data(), cB.data(), M * N,
                                            BATCH, epi);
          checkClose(fromBf16(cB).data(), fromBf16(toBf16(ref)).data(),
                     M * N * BATCH,
                     "cpu::matmulBf16Bf16StridedBatched rounded once" + tag,
                     0.f, 0.f);

          // a separate read-only C: the result goes to D, C keeps its values
          const auto inF = C0;
          std::vector<float> outF(M * N * BATCH, 7.f);
          blas.matmulBf16Fp32StridedBatched('T', 'N', M, N, K, 1.f, bA.data(),
                                            strideA, bB.data(), strideB, beta,
                                            bias.data(), inF.data(),
                                            outF.data(), M * N, BATCH, epi);
          checkClose(outF.data(), ref.data(), M * N * BATCH,
                     "cpu::matmulBf16Fp32StridedBatched separate C" + tag, 0.f,
                     0.f);

          const auto inB = toBf16(C0);
          auto outB = toBf16(std::vector<float>(M * N * BATCH, 7.f));
          blas.matmulBf16Bf16StridedBatched('T', 'N', M, N, K, 1.f, bA.data(),
                                            strideA, bB.data(), strideB, beta,
                                            bBias.data(), inB.data(),
                                            outB.data(), M * N, BATCH, epi);
          checkClose(fromBf16(outB).data(), fromBf16(toBf16(ref)).data(),
                     M * N * BATCH,
                     "cpu::matmulBf16Bf16StridedBatched separate C" + tag, 0.f,
                     0.f);
          checkClose(fromBf16(inB).data(), C0.data(), M * N * BATCH,
                     "cpu::matmulBf16Bf16StridedBatched C unchanged" + tag, 0.f,
                     0.f);
        }
  }
}
