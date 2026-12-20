// GGUF projections and embedding for a single Muse Glimmer slot.
#include "models/museglimmer/model.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

void native_embed(const Mat& m, const int32_t* tokens, int rows, float eps, float* out, cudaStream_t st) {
    bk::iq_embed_rows(m.type, m.w, bk::iq_row_bytes(m.type, m.K), tokens, rows, m.K, out, st);
    if (eps > 0.f) bk::rms_norm_weighted(out, nullptr, rows, m.K, eps, st);
}

void native_product(const Mat& m, const void* bf16, float* y, int64_t ld, int rows, cudaStream_t st) {
    auto& b = *m.native;
    const int K = (int) m.K, N = (int) m.rows;
    if (rows <= 0 || rows > kRows || K > 19968 || ld < N || (N != ld && N > 19968))
        throw std::invalid_argument("museglimmer: native window exceeds scratch");
    // Sibling projections on this stream consume the same rows of Q8_1.
    if (bf16) {
        bk::to_f32(static_cast<const uint16_t*>(bf16), b.x, (int64_t) rows * K, st);
        bk::quantize_q8_1_rows(b.x, rows, K, b.q8, st);
    }
    if (!native_iq(m.type) && N == ld) return bk::native_mmvq(m.type, m.w, b.q8, y, K, N, rows, st);
    if (bk::iq3_mmvq_aligned(m.type, m.w, b.q8, y, K, N, rows, ld, st)) return;
    float* dst = N == ld ? y : b.tmp;
    for (int i = 0; i < rows; i += 8) {
        const auto* q = static_cast<const uint8_t*>(b.q8) + i * (K / 32) * 36;
        const int n = std::min(rows - i, 8);
        if (native_iq(m.type)) bk::iq_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
        else bk::native_mmvq(m.type, m.w, q, dst + i * N, K, N, n, st);
    }
    if (dst != y && cudaMemcpy2DAsync(y, ld * sizeof(float), dst, N * sizeof(float), N * sizeof(float), rows,
                                     cudaMemcpyDeviceToDevice, st) != cudaSuccess)
        throw std::runtime_error("museglimmer: cannot assemble native projection");
}

void native_glu(const Mat& gate, const Mat& up, const void* bf16, void* act, float* h, int rows, cudaStream_t st) {
    auto& b = *gate.native;
    native_product(gate, bf16, b.gate, gate.rows, rows, st);
    native_product(up, nullptr, b.up, up.rows, rows, st);
    if (act) bk::swiglu_bf16(b.gate, b.up, act, rows, gate.rows, gate.rows, st);
    else bk::swiglu_scaled(b.gate, b.up, nullptr, nullptr, h, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
