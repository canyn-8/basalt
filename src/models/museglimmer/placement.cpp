// src/models/museglimmer/placement.cpp - weight allocations and embedding placement for one card or a layer split.
#include "models/museglimmer/model.hpp"

#include "models/museglimmer/drafter.hpp"

#include "basalt/core/alloc_granule.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"

namespace basalt::models::museglimmer {
namespace {

constexpr int kTypeBF16 = 30;
constexpr int kTypeNvfp4Planes = 45;

uint64_t align4k(uint64_t n) { return (n + 4095ull) & ~4095ull; }

int parse_blk_layer(const std::string& name) {
    if (!name.starts_with("blk.")) return -1;
    int l = 0;
    size_t i = 4;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        l = l * 10 + (name[i] - '0');
        ++i;
    }
    return (i > 4 && i < name.size() && name[i] == '.') ? l : -1;
}

bool is_layer_nvfp4_proj_weight(const std::string& name) {
    return name.ends_with(".attn_qgkv.weight") || name.ends_with(".attn_output.weight") ||
           name.ends_with(".ffn_gate.weight") || name.ends_with(".ffn_up.weight") ||
           name.ends_with(".ffn_down.weight");
}

// On a split the embedding, head and enabled drafter matrices share one block.
struct NativeFixed {
    uint64_t blocks = 0;
    uint64_t separate = 0;
};

NativeFixed native_fixed(const Pack& pack, bool draft) {
    NativeFixed fixed;
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("blk.") || (!draft && name.starts_with("dflash."))) continue;
        if (const uint64_t bytes = native_matrix_bytes(t)) fixed.blocks += bytes;
        else if (t.type == 0 || t.type == kTypeBF16) fixed.separate += core::cuda_malloc_bytes(t.bytes);
    }
    return fixed;
}

}  // namespace

int CardCut::weight_card(const std::string& name) const {
    const int l = parse_blk_layer(name);
    return l < 0 ? 0 : card_of(l);
}

NativeBlocks native_blocks(const Pack& pack, bool draft, const CardCut& cut) {
    NativeBlocks bytes;
    bytes.fixed = native_fixed(pack, draft).blocks;
    if (cut.split()) bytes.layers.resize((size_t) cut.cards());
    for (const auto& [name, t] : pack.tensors) {
        if (!name.starts_with("blk.")) continue;
        if (cut.split()) bytes.layers[(size_t) cut.weight_card(name)] += native_matrix_bytes(t);
        else bytes.fixed += native_matrix_bytes(t);
    }
    return bytes;
}

uint64_t split_main_weight_bytes(const Pack& pack, bool draft) {
    const Geometry& g = pack.geo;
    if (g.native) {
        const auto fixed = native_fixed(pack, draft);
        return core::cuda_malloc_bytes(fixed.blocks) + fixed.separate;
    }
    uint64_t n = 0;
    for (const char* t : {"token_embd.weight", "token_embd.scale", "output.weight", "output.scale"})
        if (const TensorRef* r = pack.find(t)) n += core::cuda_malloc_bytes(r->bytes);
    if (draft) n += drafter_card_bytes(pack);
    n += core::cuda_malloc_bytes((uint64_t) g.n_embd * 4);   // the final norm's factors
    return n;
}

LayerSlab make_layer_slab(const Geometry& g) {
    namespace nvfp4p = basalt::kernels::nvfp4p;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.hd, kd = (int64_t) g.n_kv * g.hd;
    const uint64_t b_qgkv = (uint64_t) nvfp4p::bytes(2 * qd + 2 * kd, E);
    const uint64_t b_o    = (uint64_t) nvfp4p::bytes(E, qd);
    const uint64_t b_gate = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_up   = (uint64_t) nvfp4p::bytes(g.n_ff, E);
    const uint64_t b_down = (uint64_t) nvfp4p::bytes(E, g.n_ff);
    LayerSlab s;
    s.off_qgkv   = 0;
    s.off_o      = align4k(s.off_qgkv + b_qgkv);
    s.off_gate   = align4k(s.off_o + b_o);
    s.off_up     = align4k(s.off_gate + b_gate);
    s.off_down   = align4k(s.off_up + b_up);
    s.slab_bytes = align4k(s.off_down + b_down);
    return s;
}

bool layer_nvfp4_packable(const Pack& pack, int l) {
    if (pack.mx8) return false;
    const std::string b = "blk." + std::to_string(l) + ".";
    for (const char* s : {"attn_qgkv.weight", "attn_output.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"}) {
        const TensorRef* t = pack.find(b + s);
        if (!t || t->type != kTypeNvfp4Planes) return false;
    }
    return true;
}

std::vector<uint64_t> packed_layer_weight_bytes(const Pack& pack) {
    const Geometry& g = pack.geo;
    const LayerSlab slab = make_layer_slab(g);
    std::vector<uint64_t> per_layer((size_t) g.n_layers, 0);
    std::vector<bool> packed((size_t) g.n_layers, false);
    for (int l = 0; l < g.n_layers; ++l) {
        if (layer_nvfp4_packable(pack, l)) {
            packed[(size_t) l] = true;
            per_layer[(size_t) l] += core::cuda_malloc_bytes(slab.slab_bytes);
        }
    }
    for (const auto& [name, t] : pack.tensors) {
        const int l = parse_blk_layer(name);
        if (l < 0 || l >= g.n_layers) continue;
        if (name.ends_with(".ffn_up.input_scale")) continue;   // prompt path reads gate's for both
        if (packed[(size_t) l] && t.type == kTypeNvfp4Planes && is_layer_nvfp4_proj_weight(name)) continue;
        const uint64_t block = g.native ? native_matrix_bytes(t) : 0;
        per_layer[(size_t) l] += block ? block : core::cuda_malloc_bytes(t.type == kTypeBF16 ? t.bytes * 2 : t.bytes);
    }
    return per_layer;
}

bool prompt_aliases_two(const Geometry& g, int64_t context, KvType kv) {
    const size_t kd = (size_t) g.n_kv * g.hd;
    const size_t min_b = host_vmm_alias_bytes(g, context, kv);
    const size_t min_floats = (min_b + sizeof(float) - 1) / sizeof(float);
    const size_t stage_bytes =
        std::max({(size_t) prompt_chunk(g) * (size_t) g.n_embd, ((size_t) context * kd + 1) / 2, min_floats}) * sizeof(float);
    const size_t cell_b = (size_t) kv_cell_bytes(kv, g.n_kv, g.hd);
    const size_t stride = (((size_t) context * cell_b) + 255) & ~(size_t) 255;
    return stride + (size_t) context * cell_b <= stage_bytes;
}

uint64_t shared_bytes(const Geometry& g, int64_t context, KvType kv, int sessions, bool drafter, bool has_stq, bool mx8,
                      int rows, bool kv_host_vmm, int kv_stage_slots, bool text_split) {
    Pack p;
    p.geo = g;
    p.has_stq = has_stq;
    p.mx8 = mx8;
    // The GGUF path uses MMQ and does not create the prompt path's cuBLAS handle.
    return attach_bytes(p, context, kv, sessions, drafter, rows, kv_host_vmm, kv_stage_slots, text_split) +
           (g.native ? 96 : 256) * (1ull << 20);
}

uint64_t packed_card_weight_bytes(const Pack& pack, const model::LoadRequest& req, int64_t want) {
    const Geometry& g = pack.geo;
    uint64_t w = core::cuda_malloc_bytes((uint64_t) rope_lo_floats(g.hd) * 4) + core::cuda_malloc_bytes((uint64_t) rope_hi_floats(g.hd, want) * 4);
    if (g.native) {
        // The loader packs all quantized matrices into one allocation and shares projection scratch.
        w += core::cuda_malloc_bytes(native_blocks(pack, req.draft, CardCut{}).fixed) + core::cuda_malloc_bytes(native_work_bytes(g));
        for (const auto& [name, t] : pack.tensors)
            if ((req.draft || !name.starts_with("dflash.")) && (t.type == 0 || t.type == kTypeBF16))
                w += core::cuda_malloc_bytes(t.bytes);
        return w;
    }
    for (const uint64_t lb : packed_layer_weight_bytes(pack)) w += lb;
    for (const auto& [name, t] : pack.tensors) {
        if (name.starts_with("dflash.") || name.starts_with("v.")) continue;   // drafter below; vision staged in RAM
        const int l = parse_blk_layer(name);
        if (l >= 0 && l < g.n_layers) continue;   // counted in packed_layer_weight_bytes
        if (t.type == kTypeBF16) {
            w += core::cuda_malloc_bytes(t.bytes * 2);
            continue;
        }
        if (name.ends_with(".ffn_up.input_scale")) continue;
        w += core::cuda_malloc_bytes(t.bytes);
    }
    if (req.draft && g.draft.layers > 0) w += drafter_card_bytes(pack);
    return w;
}

SingleCardPlacement decide_single_card_placement(const Pack& pack, uint64_t packed_weights, uint64_t workspace,
                                                 uint64_t reserve, uint64_t conv, uint64_t free_vram,
                                                 bool vram_known, std::optional<uint64_t> host_pinnable) {
    SingleCardPlacement out;
    out.gpu_weights = packed_weights;
    out.workspace = workspace;
    out.reserve = reserve;
    out.conv = conv;
    const uint64_t need = out.workspace + out.reserve + out.conv;
    const bool tight = vram_known && (out.gpu_weights > free_vram || need > free_vram - out.gpu_weights);
    if (tight && !pack.mx8) {
        if (const TensorRef* te = pack.find("token_embd.weight"); te && te->type == kTypeNvfp4Planes) {
            const uint64_t embd_vram = core::cuda_malloc_bytes(te->bytes);
            if (out.gpu_weights >= embd_vram && (!host_pinnable.has_value() || *host_pinnable >= te->bytes)) {
                out.gpu_weights -= embd_vram;
                out.host_embedding = te->bytes;
                out.map_embd_host = true;
            }
        }
    }
    return out;
}

}  // namespace basalt::models::museglimmer
