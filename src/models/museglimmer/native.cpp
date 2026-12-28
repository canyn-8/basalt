// GGUF projections and embedding for a single Muse Glimmer slot.
#include "models/museglimmer/model.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <algorithm>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;

std::string native_settings(const Geometry& g, const model::LoadRequest& req, size_t cards) {
    if (!g.native) return {};
    if (req.sessions > 1 || req.vision) return "native Muse Glimmer requires a single text slot";
    if (cards > 1 && req.gpus.mode != program::GpuMode::Split) return "native Muse Glimmer requires --gpu-mode split on multiple cards";
    return {};
}

static bool native_matrix(const std::string& name, int type) {
    if (name.starts_with("dflash.")) return type == 12;
    if (name == "token_embd") return type == 12 || type == 21;
    if (name == "output") return type == 12 || type == 14;
    if (name.ends_with(".attn_gate")) return type == 12 || type == 18 || type == 21;
    if (name.ends_with(".attn_v")) return type == 12 || type == 13 || type == 14;
    if (name.ends_with(".ffn_down")) return type == 12 || type == 14 || type == 21;
    if (name.ends_with(".ffn_gate") || name.ends_with(".ffn_up")) return type == 12 || native_iq(type);
    return type == 12 || type == 13 || type == 21;  // attention Q, K and output
}

bool MuseGlimmerModel::allocate_native_blocks(int c, uint64_t bytes) {
    load_dev_ = device_of(c);
    NativeCard& card = native_[(size_t) c];
    card.left = bytes;
    card.blocks = (uint8_t*) device_buf(bytes);
    return card.blocks != nullptr;
}

model::Result MuseGlimmerModel::allocate_native(const model::LoadRequest& req) {
    const auto& g = pack_.geo;
    if (!g.native) return {};
    // Mat keeps a pointer to its card's work for the lifetime of the model.
    native_.resize((size_t) cut_.cards());
    const size_t n = (size_t) kRows * g.n_ff;
    for (int c = 0; c < cut_.cards(); ++c) {
        load_dev_ = device_of(c);
        auto* p = (float*) device_buf(native_work_bytes(g));
        if (!p) return {model::Status::Error, "no space for the native projection scratch"};
        native_[(size_t) c].work = {p, p + n, p + 2 * n, p + 3 * n, p + 4 * n};
    }
    if (!allocate_native_blocks(0, native_blocks(pack_, req.draft, cut_).fixed))
        return {model::Status::Error, "not enough VRAM for native weight blocks"};
    return {};
}

bool MuseGlimmerModel::allocate_native_layers(std::string& err) {
    const NativeBlocks bytes = native_blocks(pack_, flags_.draft, cut_);
    for (int c = 0; c < cut_.cards(); ++c) {
        if (!allocate_native_blocks(c, bytes.layers[(size_t) c])) {
            err = "not enough VRAM for native layer blocks";
            return false;
        }
    }
    return true;
}

bool MuseGlimmerModel::native_layer(const std::string& b, LayerWeights& w, core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    return mat(b + "attn_q", qd, E, reads, file, w.q, err) &&
           mat(b + "attn_gate", qd, E, reads, file, w.qgate, err) &&
           mat(b + "attn_k", kd, E, reads, file, w.k, err) &&
           mat(b + "attn_v", kd, E, reads, file, w.v, err) &&
           mat(b + "attn_output", E, qd, reads, file, w.o, err) &&
           mat(b + "ffn_gate", g.n_ff, E, reads, file, w.gate, err) &&
           mat(b + "ffn_up", g.n_ff, E, reads, file, w.up, err) &&
           mat(b + "ffn_down", E, g.n_ff, reads, file, w.down, err);
}

bool MuseGlimmerModel::native_mat(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mat& m, std::string& err) {
    const TensorRef* t = pack_.find(name + ".weight");
    const int type = t ? t->type : -1;
    if (!t || !native_matrix(name, type) || t->shape.size() != 2 || (int64_t) t->shape[0] != K ||
        (int64_t) t->shape[1] != rows || t->bytes != rows * kernels::iq_row_bytes(type, K)) {
        err = name + ": invalid native matrix";
        return false;
    }
    const uint64_t bytes = native_matrix_bytes(*t);
    NativeCard& card = native_[(size_t) cut_.weight_card(name)];
    if (bytes > card.left) {
        err = "matrix exceeds native weight allocation";
        return false;
    }
    auto* p = card.blocks;
    card.blocks += bytes;
    card.left -= bytes;
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = load_dev_;
    reads.add(it);
    m = {p, nullptr, rows, K, type, &card.work};
    weight_bytes_ += t->bytes;
    return true;
}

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

void native_glu(const Mat& gate, const Mat& up, const void* bf16, void* act, int rows, cudaStream_t st) {
    auto& b = *gate.native;
    native_product(gate, bf16, b.gate, gate.rows, rows, st);
    native_product(up, nullptr, b.up, up.rows, rows, st);
    bk::swiglu_bf16(b.gate, b.up, act, rows, gate.rows, gate.rows, st);
}
}  // namespace basalt::models::museglimmer
