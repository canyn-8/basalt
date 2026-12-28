// src/models/museglimmer/split_pipeline_test.cpp - split pipeline workspace, placement and dispatch checks.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/split.hpp"
#include "models/museglimmer/split_run.hpp"
#include "models/museglimmer/session_internal.hpp"
#include "models/museglimmer/prompt.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>
#include <vector>

using namespace basalt::models::museglimmer;

void check_split_pipeline(void (*check)(bool, const char*)) {
    // A new cut replaces the GGUF layer allocations, keeping the embedding, head and optional drafter on card zero.
    {
        constexpr uint64_t kMiB = 1ull << 20;
        Pack gguf;
        gguf.geo.n_layers = 4;
        gguf.geo.n_kv = 2;
        gguf.geo.hd = 64;
        gguf.geo.window = 128;
        gguf.geo.swa = {true, true, true, false};
        gguf.geo.native = true;
        gguf.geo.n_embd = 6656;
        gguf.geo.n_ff = 19968;
        const auto matrix = [&](const char* name, int type, uint64_t bytes) {
            auto& t = gguf.tensors[name];
            t.type = type;
            t.bytes = bytes;
        };
        matrix("token_embd.weight", 12, 256);
        matrix("output.weight", 14, 513);
        matrix("dflash.blk.3.attn_v.weight", 12, 255);
        matrix("blk.2.attn_gate.weight", 12, 257);
        matrix("blk.3.ffn_down.weight", 14, 513);
        matrix("blk.3.attn_v.weight", 12, 256);
        matrix("blk.3.attn_norm.weight", 0, 256);
        basalt::model::GpuCards cards;
        cards.mode = basalt::program::GpuMode::Split;
        cards.cards.resize(2);
        const auto spec = split_spec_of(gguf, 4096, KvType::F16, cards, 3000, 200, 0);
        const uint64_t cell = kv_cell_bytes(KvType::F16, gguf.geo.n_kv, gguf.geo.hd);
        const uint64_t work = basalt::core::cuda_malloc_bytes(5ull * kRows * 19968 * sizeof(float));
        check(spec.fixed[0] == 3200 + work && spec.fixed[1] == 200 + work, "native projection scratch on both cards");
        check(spec.layer[3] == 1024 + basalt::core::cuda_malloc_bytes(256) + 2 * cell * 4096,
              "native matrices share a slab with 256-byte alignment, factors have their own allocations");
        CardCut cut;
        cut.first = {0, 3};
        cut.devices = {0, 1};
        cut.n_layers = gguf.geo.n_layers;
        CardCut one;
        one.n_layers = gguf.geo.n_layers;
        check(cut.weight_card("blk.2.attn_gate.weight") == 0 && cut.weight_card("blk.3.ffn_down.weight") == 1 &&
              cut.weight_card("blk.3.ffn_down") == 1 && one.weight_card("blk.3.ffn_down.weight") == 0,
              "GGUF allocation and matrix lookup follow the same cut");
        const auto first = native_blocks(gguf, true, cut);
        check(first.fixed == 1280 && first.layers == std::vector<uint64_t>{512, 1024}, "only target blocks follow the split");
        CardCut retry = cut;
        retry.first[1] = 2;
        const auto moved = native_blocks(gguf, true, retry);
        check(moved.fixed == first.fixed && moved.layers == std::vector<uint64_t>{0, 1536}, "retry follows the new cut");
        check(native_blocks(gguf, false, cut).fixed == 1024 && native_blocks(gguf, false, one).fixed == 2560,
              "no drafter blocks without the drafter, one allocation without a split");
        check(!split_ahead(gguf, cut, true) && !split_ahead(gguf, cut, false), "GGUF keeps its prompt buffers");

        // The main card's one fixed block crosses a page boundary only when the drafter is enabled.
        matrix("token_embd.weight", 12, 3 * kMiB);
        matrix("output.weight", 14, kMiB);
        matrix("output_norm.weight", 0, 6656 * 4);
        matrix("dflash.fc.0.weight", 12, kMiB + 1);
        matrix("dflash.norm.weight", 0, 6656 * 4);
        matrix("dflash.selector.pred", 30, 256);
        gguf.tensors["dflash.selector.pred"].shape = {1, 128};
        const uint64_t norm = basalt::core::cuda_malloc_bytes(6656 * 4);
        check(split_main_weight_bytes(gguf, false) == 4 * kMiB + norm, "the embedding and head share one allocation");
        check(split_main_weight_bytes(gguf, true) == 6 * kMiB + 2 * norm + 512,
              "DFlash matrices join the main block but F32 and BF16 weights allocate separately");
    }

    // Multi-session 2-card split balances layers and accounts for card-0 pipeline scratch.
    {
        int ndev = 0;
        if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
            Pack pb;
            pb.geo.n_layers = 52;
            pb.geo.n_embd = 6656;
            pb.geo.n_ff = 19968;
            pb.geo.n_head = 32;
            pb.geo.n_kv = 2;
            pb.geo.hd = 128;
            pb.geo.window = 2048;
            pb.geo.n_vocab = 202048;
            pb.geo.context_length = 262144;
            pb.geo.swa.assign(52, true);
            for (int l = 3; l < 52; l += 4) pb.geo.swa[(size_t) l] = false;
            for (int l = 0; l < 52; ++l) {
                TensorRef t;
                t.name = "blk." + std::to_string(l) + ".ffn_up";
                t.bytes = 256ull << 20;
                pb.tensors[t.name] = t;
            }
            TensorRef h;
            h.name = "output";
            h.bytes = 1024ull << 20;
            pb.tensors[h.name] = h;
            basalt::model::GpuCards gc;
            gc.mode = basalt::program::GpuMode::Split;
            gc.main_first = true;
            gc.cards.resize(2);
            basalt::model::MemoryAsk ask1;
            ask1.req.gpus = gc;
            ask1.req.draft = false;
            ask1.req.sessions = 1;
            ask1.cards.resize(2);
            for (auto& card : ask1.cards) card.free = card.total = 24ull << 30;
            basalt::model::MemoryPlan p1, p2, p4, p8;
            plan_split_memory(ask1, pb, 65536, KvType::I8, p1);
            basalt::model::MemoryAsk ask2 = ask1;
            ask2.req.sessions = 2;
            plan_split_memory(ask2, pb, 65536, KvType::I8, p2);
            basalt::model::MemoryAsk ask4 = ask1;
            ask4.req.sessions = 4;
            plan_split_memory(ask4, pb, 65536, KvType::I8, p4);
            basalt::model::MemoryAsk ask8 = ask1;
            ask8.req.sessions = 8;
            plan_split_memory(ask8, pb, 65536, KvType::I8, p8);
            const uint64_t pipe4 = split_pipe_bytes(pb.geo, 4, false, false);
            const uint64_t base_ws4 = shared_bytes(pb.geo, 0, KvType::I8, 4, false, false, false, kRows, false, 0, true, true);
            check(pipe4 > 0 && p4.cards.size() == 2 && p4.cards[0].workspace == base_ws4 + pipe4,
                  "2-card multi-session workspace includes split_pipe_bytes");
            check(p1.cards.size() == 2 && p4.cards.size() == 2 && p4.cards[0].weights < p1.cards[0].weights,
                  "2-card multi-session balances layers instead of packing card 0 first");
            // Dry-run KV/weights breakdown: sk.fixed counts 1 conversation's pool_fixed_bytes (aligned with
            // main_fixed_bytes), so multi-session plans do not misattribute (n - 1) * pool_fixed_bytes from
            // Card 0 weights to KV.
            const uint64_t fixed_kv = pool_fixed_bytes(pb.geo, false);
            uint64_t layer_kv_sum = 0;
            for (int l = 0; l < pb.geo.n_layers; ++l) {
                const bool ring = pb.geo.swa[(size_t) l];
                const uint64_t cell =
                    ((uint64_t) kv_cell_bytes(layer_kv(KvType::I8, ring), pb.geo.n_kv, pb.geo.hd) + 15) & ~(uint64_t) 15;
                layer_kv_sum += 2 * cell * (ring ? (uint64_t) ring_cells(pb.geo) : 65536ull);
            }
            const uint64_t expected_kv = fixed_kv + layer_kv_sum;
            const auto non_kv_total = [](const basalt::model::MemoryPlan& mp) {
                return mp.cards[0].weights + mp.cards[0].workspace + mp.cards[1].weights + mp.cards[1].workspace;
            };
            const uint64_t p1_non_kv = non_kv_total(p1);
            const auto check_breakdown = [&](int n_sess, const basalt::model::MemoryPlan& mp, const char* label) {
                const uint64_t kv_sum = mp.cards[0].kv + mp.cards[1].kv;
                const uint64_t expected_non_kv =
                    p1_non_kv +
                    (attach_bytes(pb, 0, KvType::I8, n_sess, false, kRows, false, 0, true, true) -
                     attach_bytes(pb, 0, KvType::I8, 1, false, kRows, false, 0, true, true)) +
                    (later_card_bytes(pb.geo, n_sess, false, false, false, kRows, 0, 0, 0) -
                     later_card_bytes(pb.geo, 1, false, false, false, kRows, 0, 0, 0)) +
                    split_pipe_bytes(pb.geo, n_sess, false, false) + 2 * (uint64_t) (n_sess - 1) * kSessionGraphs;
                check(mp.cards.size() == 2 && kv_sum == expected_kv && non_kv_total(mp) == expected_non_kv, label);
            };
            check(p1.cards[0].kv + p1.cards[1].kv == expected_kv, "1-session dry-run KV equals fixed region + layer KV");
            check_breakdown(2, p2, "2-session dry-run KV/weights breakdown matches main_fixed_bytes");
            check_breakdown(4, p4, "4-session dry-run KV/weights breakdown matches main_fixed_bytes");
            check_breakdown(8, p8, "8-session dry-run KV/weights breakdown matches main_fixed_bytes");
            // Same-device logical split (--diag-gpu-same) excludes pipeline scratch from workspace.
            basalt::model::MemoryAsk ask_same = ask4;
            ask_same.req.gpus.diag_same = true;
            basalt::model::MemoryPlan psame;
            plan_split_memory(ask_same, pb, 65536, KvType::I8, psame);
            check(psame.cards.size() == 2 && psame.cards[0].workspace == base_ws4,
                  "same-device logical split excludes split_pipe_bytes from workspace");
            // Host-VMM global KV (--kv-resident host) keeps split_pipe_bytes and 1-conversation sk.fixed aligned.
            if (basalt::core::vmm::host_granularity() > 0) {
                basalt::model::MemoryAsk ask4_host = ask4;
                ask4_host.req.kv_host_vmm = true;
                basalt::model::MemoryPlan p4_host;
                plan_split_memory(ask4_host, pb, 65536, KvType::I8, p4_host);
                const uint64_t base_ws4_host = shared_bytes(pb.geo, 65536, KvType::I8, 4, false, false, false, kRows, true, 1, true, true);
                uint64_t swa_kv_sum = 0;
                for (int l = 0; l < pb.geo.n_layers; ++l) {
                    if (!pb.geo.swa[(size_t) l]) continue;
                    const uint64_t cell =
                        ((uint64_t) kv_cell_bytes(layer_kv(KvType::I8, true), pb.geo.n_kv, pb.geo.hd) + 15) & ~(uint64_t) 15;
                    swa_kv_sum += 2 * cell * (uint64_t) ring_cells(pb.geo);
                }
                check(p4_host.cards.size() == 2 && p4_host.cards[0].workspace == base_ws4_host + pipe4,
                      "host-VMM 2-card multi-session workspace includes split_pipe_bytes");
                check(p4_host.cards.size() == 2 && p4_host.cards[0].kv + p4_host.cards[1].kv == fixed_kv + swa_kv_sum,
                      "host-VMM 2-card dry-run KV equals 1-conversation fixed region + SWA rings");
            }
        } else {
            cudaGetLastError();
        }
    }

    // One-row-slot threshold doubles when 2-card split pipelining is active (keeping round_rows and no_context aligned).
    check(Session::one_row_slots(false) == Session::kOneRowSlots &&
              Session::one_row_slots(true) == 2 * Session::kOneRowSlots,
          "one_row_slots doubles for 2-card split pipeline (16 -> 32)");

    // Split pipeline stage-0 capability guard: rejects active LoRA adapters, stale adapted_ state, and non-2-card/broken states.
    check(Session::stage0_capable(basalt::adapter::Bank::kBase, false, 2, 0, 1, 4, true, false),
          "stage0_capable accepts base multi-session 2-card split");
    check(!Session::stage0_capable(0, false, 2, 0, 1, 4, true, false) &&
              !Session::stage0_capable(0, true, 2, 0, 1, 4, true, false),
          "stage0_capable rejects sessions with an active runtime LoRA adapter");
    check(!Session::stage0_capable(basalt::adapter::Bank::kBase, true, 2, 0, 1, 4, true, false),
          "stage0_capable rejects a session with stale adapted_ state");
    check(!Session::stage0_capable(basalt::adapter::Bank::kBase, false, 2, 0, 0, 4, true, false) &&
              !Session::stage0_capable(basalt::adapter::Bank::kBase, false, 1, 0, 1, 4, true, false) &&
              !Session::stage0_capable(basalt::adapter::Bank::kBase, false, 3, 0, 1, 4, true, false) &&
              !Session::stage0_capable(basalt::adapter::Bank::kBase, false, 2, 0, 1, 1, true, false) &&
              !Session::stage0_capable(basalt::adapter::Bank::kBase, false, 2, 0, 1, 4, false, false) &&
              !Session::stage0_capable(basalt::adapter::Bank::kBase, false, 2, 0, 1, 4, true, true),
          "stage0_capable rejects same-device, non-2-card, single-session, disabled, or broken pipelines");
}
