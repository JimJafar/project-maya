// tests/glm_dsa/glm_loop_parity.cpp - glm-loop (GLM-5.4), label gpu: the fast decode path's two passes over the looped
// layers against the F32 reference path (src/core/glm_dsa_ref.cu, itself checked against ref/glm_loop.py by
// glm_dsa_model_test), on the synthetic PACKLOOP preset (quantized weights, loop [2, 10), window 8, top-k 96).
//
// Token by token over kTokens positions: past the top-k, so the second pass attends a real selection beside its window,
// and past the length of its ring, so its rows are used again.  Gates: mean KL < 1e-2 and top-1 >= 90 % over all
// positions, and over the positions after the ring wrapped (the fast path's q8_1 activations on random weights: the
// same layers without a loop, 22 of them for the loop's 22 visits, measure mean KL 1.4e-2 and top-1 90 %).  Those
// logits barely move when the window is a cell short, so the second pass's cell list is checked exactly as well,
// before, at and after a wrap.  Exits 77 without a device or without the fixture tools.
#include "maya/core/glm_model.hpp"
#include "maya/kernels/glmd_fast.hpp"

#include "glm_dsa_fixtures.hpp"
#include "glm_test_env.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
constexpr int kTokens = 200, kVocab = 1024;
constexpr int64_t kCtx = 256;

bool run(bool slow, const fs::path& pack, const std::vector<int32_t>& tokens, std::vector<std::vector<float>>& out,
         std::string& err) {
    if (slow) setenv("MAYA_GLM_SLOW", "1", 1);
    else unsetenv("MAYA_GLM_SLOW");
    maya::core::Glm5Model m;
    const bool ok = m.load_pack(pack.string(), kCtx, err);
    unsetenv("MAYA_GLM_SLOW");
    if (!ok) return false;
    if (slow == m.fast()) {
        err = "the wrong path loaded";
        return false;
    }
    std::vector<float> lg;
    for (const int32_t t : tokens) {
        if (!m.forward({t}, lg, err)) return false;
        out.push_back(lg);
    }
    return true;
}

/// glmd::loop_cells against the definition: the selection's live cells, then the rows of p, p - 1, ... in the ring.
int cells_check() {
    constexpr int K = 96, W = 8, R = 72, N = 1000;   // a ring that is no power of two
    int *dev = nullptr, bad = 0;
    if (cudaMalloc(&dev, (size_t) (2 * K + W + 2) * 4) != cudaSuccess) return 1;
    std::vector<int> sel(K), out(K + W);
    for (int i = 0; i < K; ++i) sel[(size_t) i] = 3 * i + 1;
    cudaMemcpy(dev, sel.data(), K * 4, cudaMemcpyHostToDevice);
    for (const int p : {0, 3, 7, 8, 70, 71, 72, 75, 79, 80, 143, 144, 500}) {
        const int pn[2] = {p, std::min(p + 1, K)};
        cudaMemcpy(dev + K, pn, 8, cudaMemcpyHostToDevice);
        glmd::LoopCells a;
        a.cells = dev;
        a.top_k = K;
        a.p_dev = dev + K;
        a.n_sel_dev = dev + K + 1;
        a.window = W;
        a.row_ring = R;
        a.row_base = N;
        a.out = dev + K + 2;
        bad += !glmd::loop_cells(a, nullptr);
        cudaMemcpy(out.data(), a.out, out.size() * 4, cudaMemcpyDeviceToHost);
        for (int i = 0; i < K; ++i) bad += out[(size_t) i] != (i < pn[1] ? sel[(size_t) i] : -1);
        for (int i = 0; i < W; ++i) bad += out[(size_t) (K + i)] != (p - i >= 0 ? N + (p - i) % R : -1);
    }
    cudaFree(dev);
    std::printf("  %s the second pass's cell list\n", bad ? "FAIL" : "ok  ");
    return bad != 0;
}
}  // namespace

int main() {
    std::printf("glm_loop_parity: the glm-loop fast path vs the F32 reference on PACKLOOP\n");
    std::string why;
    const fs::path gguf = glmfx::synth("PACKLOOP", why);
    const fs::path pack = gguf.empty() ? fs::path() : glmfx::pack(gguf, why);
    if (pack.empty()) return glmfx::fixture_missing("glm_loop_parity", why);
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    const std::vector<int32_t> tokens = glmfx::ref_tokens(kTokens, kVocab);
    std::vector<std::vector<float>> slow, fast;
    if (!run(true, pack, tokens, slow, why) || !run(false, pack, tokens, fast, why)) {
        std::printf("glm_loop_parity: FAIL - %s\n", why.c_str());
        return 1;
    }
    int fail = cells_check();
    for (const int from : {0, 96, maya::core::loop_ring_rows(8)}) {
        std::vector<float> want;
        std::vector<std::vector<float>> got(fast.begin() + from, fast.end());
        for (int t = from; t < kTokens; ++t) want.insert(want.end(), slow[(size_t) t].begin(), slow[(size_t) t].end());
        const glmfx::LogitStats s = glmfx::compare_rows(got, want.data(), kVocab);
        const bool ok = s.kl_mean < 1e-2 && s.top1 * 100 >= s.n * 90;
        std::printf("  %s from position %d: %s\n", ok ? "ok  " : "FAIL", from, s.line().c_str());
        fail += !ok;
    }
    std::printf("glm_loop_parity: %s\n", fail ? "FAILED" : "ok");
    return fail ? 1 : 0;
}
