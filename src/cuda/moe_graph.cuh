// moe_graph.cuh - P11-G: the MoE half of a decoded token lives INSIDE the
// captured step graphs (the P11-D A/B pair), served by the HOST through a
// pinned mailbox. The mechanism follows the reference engine's plain-decode
// token graph (Strata src/core/session.cpp session_run_token +
// src/kernels/cuda/*_window/native_moe kernels), with the staged PCIe tier
// taken from its verify-window code (flagA/plan, flagB/staged GEMV,
// flagR/CPU rows) because OUR engine runs that tier during decode too
// (pcie-frac 0.35, hot-arena first - unchanged policy).
//
//   per-layer graph nodes (recorded once, replayed every token):
//     router GEMV group + device top-10               (existing nodes)
//     mg_resplan - DEVICE checks the picks against the residency address
//                  tables; all-resident -> device plan + skip word, the host
//                  is never involved (resident_plan semantics)
//     mg_doorbell - publishes ids/weights/x to the mailbox unless skipped
//     shared-expert chain                             (existing nodes)
//     wait(flagA) + host-plan copy node
//     resident expert GEMVs (device-plan-bounded)
//     wait(flagB); staged expert GEMVs (device-plan-bounded)
//     wait(flagR); CPU-row copy node (pinned rows -> parts)
//     combine                                        (native_moe.cu order)
//
// Ring protocol (Strata session.cpp, per TOKEN, not per window): the host
// writes seq before launch; every flag/ring word for layer L compares
// >= seq*NL + L + 1. seq increases every token, so nothing is ever reset.
// The host MUST make a driver call (cudaStreamQuery) periodically while it
// spins: on this driver class a device write into pinned memory becomes
// host-visible only on driver entry (Strata graph.hpp NOTE 1, measured).
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <functional>
#include <cuda_runtime.h>
#include <vector>
#include "gemv_quant.cuh"   // VW_MAXT (window width bound) lives there

namespace fnx {
    namespace cuda {
        constexpr int MG_MAXK = 16;    // plan capacity (> n_expert_used = 10)
        constexpr int MG_MAXE = 4096;  // mailbox row width cap (> n_embd)
        constexpr int MG_NSTG = 16;    // = MG_MAXK: decode stages ALL misses (P11-D close-out)

        // The plan the bounded GEMV nodes read. Two copies: the pinned one
        // (written by the HOST) and the device one (written by the DEVICE
        // plan kernel, or by the plan-copy node after flagA). All indices
        // are pick slots (router order): entry j of a plane list is a pick
        // whose result row is dres[j]/dstg[j] in the shared parts buffer.
        struct MgPlan {
            int32_t nres, nstg;                    // bounded entry counts
            int32_t dres[MG_MAXK], dstg[MG_MAXK];  // parts row (pick index)
            int32_t isgpu[MG_MAXK];                // pick k written by the GPU
            uint64_t pr[MG_MAXK], pu[MG_MAXK], pd[MG_MAXK];  // blob addrs
            uint64_t sr[MG_MAXK], su[MG_MAXK], sd[MG_MAXK];  // staged addrs
            // Strata-shaped staged ingest: the host fills the PINNED staging
            // slots with plain memcpy (no CUDA call in the service path);
            // gh/uh/dh are those pinned sources, bG/bU/bD the per-plane byte
            // counts. The in-graph mg_stagecopy_kernel moves them into the
            // device slots (sr/su/sd) right after wait(flagA) - the shape of
            // the reference's copy_from_mapped kernel (session.cpp).
            uint64_t gh[MG_MAXK], uh[MG_MAXK], dh[MG_MAXK];
            uint32_t bG, bU, bD;
            // P11-E (Strata d_ptrs / "read by the GPU over PCIe"): bit k set =
            // staged entry k is HOST-MAPPED (cudaHostRegister'd arena) and is
            // read by the GEMV nodes DIRECTLY; sr/su/sd carry the source
            // addresses themselves and mg_stagecopy_kernel skips slot k.
            uint32_t sdir;
        };

        // ---- P11-H: window (verify-width) MoE --------------------------------
        // Same protocol as the T=1 path with T*K pick slots. Kept as SEPARATE
        // structs so the hot T=1 mailbox/plan layout (and every node that
        // reads it) stays byte-identical. Pick index p = row*K + pick.
        constexpr int MG_MAXKW = 8 * MG_MAXK;          // 128 pick slots
        struct MgPlanW {
            int32_t nres, nstg;
            int32_t dres[MG_MAXKW], dstg[MG_MAXKW];  // parts row (pick index)
            int32_t isgpu[MG_MAXKW];
            // per-ENTRY x-row index for moe_step_gu_dn (entries compact, so
            // not derivable from the entry index; dtsr = resident list,
            // dtsg = staged list - same split as the GEMV calls).
            int32_t dtsr[MG_MAXKW], dtsg[MG_MAXKW];
            uint64_t pr[MG_MAXKW], pu[MG_MAXKW], pd[MG_MAXKW];
            uint64_t sr[MG_MAXKW], su[MG_MAXKW], sd[MG_MAXKW];
            uint64_t gh[MG_MAXKW], uh[MG_MAXKW], dh[MG_MAXKW];
            uint32_t bG, bU, bD;
        };
        struct MgMailW {
            volatile uint32_t seq;
            volatile uint32_t doorbell;
            volatile uint32_t skipw;
            volatile uint32_t flagA;
            volatile uint32_t flagB;
            volatile uint32_t flagR;
            volatile uint32_t flagE;
            uint32_t pad0;
            int32_t ids[MG_MAXKW];
            float   w[MG_MAXKW];
            float   x[VW_MAXT][MG_MAXE];     // device -> host: per-row FFN input
            MgPlanW plan;
            float   rows[MG_MAXKW][MG_MAXE]; // host -> device: CPU results
        };
        // Mailbox: ONE host allocation, cudaHostAlloc'd, so the device and
        // the host share it without pointers inside (capture-legal: the
        // addresses are constants). The device writes ids/w/x/doorbell/skipw
        // (threadfence_system before the flag); the host writes plan/rows/
        // flagA/flagB/flagR. flagE is written by any wait that times out.
        struct MgMail {
            volatile uint32_t seq;         // host: token counter (1-based)
            volatile uint32_t doorbell;    // device: picks published
            volatile uint32_t skipw;       // device: layer needs no host
            volatile uint32_t flagA;       // host: plan published
            volatile uint32_t flagB;       // host: staged blobs landed
            volatile uint32_t flagR;       // host: CPU rows written
            volatile uint32_t flagE;       // device: a wait timed out (err)
            uint32_t pad0;
            int32_t ids[MG_MAXK];
            float   w[MG_MAXK];
            float   x[MG_MAXE];            // device -> host: FFN input row
            MgPlan  plan;
            float   rows[MG_MAXK][MG_MAXE];  // host -> device: CPU results
        };

        // ONE flag per layer (session_run_token: pool() fills everything,
        // then raises one flag). The verify-window MG_B/MG_R round-trips are
        // gone: staged weights and CPU rows are both published BEFORE the
        // single raise; the graph ingests them with kernels after its wait.
        enum MgFlag { MG_A = 0 };

        struct MgInit {
            int NL, NX, NU;                   // layers, experts, top-k
            int64_t E, FE, FSH;               // dims
            int64_t bytesG, bytesU, bytesD;   // per-expert blob bytes (all
                                            // experts of a layer share them)
            int HCn;                          // hyper-connection count: the
                                            // res row width is HCn*E (record
                                            // buffer sizing only; 0 = skip)
        };

        // Allocates everything (mailbox, device plan, staging slots, copy
        // stream). Idempotent. Returns false with a reason = graph MoE off.
        bool mg_init(const MgInit&, std::string& err);
        bool mg_armed();
        void mg_disarm();

        // Residency address tables [3][NL*NX]: ABSOLUTE device addresses of
        // the resident blobs (moe_down_offset values), 0 = not resident.
        // Uploaded once after the cache builds. Adaptive swaps record the
        // changed cells into the MAPPED pair buffer between tokens (Strata
        // res_sync/res_patch shape) and flush them with one stream-ordered
        // kernel; more than kMgResPatchCap cells: full mg_res_upload.
        bool mg_res_upload(const uint64_t* resG, const uint64_t* resU,
            const uint64_t* resD, std::string& err);
        constexpr int kMgResPatchCap = 16384;
        uint64_t* mg_res_pairs();   // kMgResPatchCap records of {idx,g,u,d}
        bool mg_res_patch(int n, std::string& err);

        // Byte-identity self-check of the PLAN path: one entry written into
        // the DEVICE plan by the device plan kernel, run through exactly the
        // moe_step_gu_dn launch the graph records; the caller byte-compares
        // against the proven host path (moe_gu_batch_submit).
        bool mg_selftest_pair(int L, int e, int gu_kind, int dn_kind,
            std::vector<float>& row_out, std::string& err);

        // ---- host service protocol (the session_run_token loop) ----------
        // Start a token: seq++ (pinned write BEFORE the graph launch).
        bool mg_token_begin(std::string& err);
        uint32_t mg_ring(int L);                 // seq*NL + L + 1
        // Wait for the layer to announce itself: -1 = error (graph died or
        // a wait timed out), 0 = all-resident (host does nothing),
        // 1 = host must serve. Spins on pinned words with a driver call
        // every ~2 ms (mandatory: see the header note).
        int mg_svc_arrive(int L, std::string& err);
        const int32_t* mg_svc_ids();             // mailbox picks (host view)
        const float* mg_svc_w();
        const float* mg_svc_x();                 // mailbox x row (host view)
        float* mg_svc_row(int pick);             // host -> CPU result row
        MgPlan* mg_plan_host();                  // host: fill, then raise A
        bool mg_svc_raise(int L, MgFlag f, std::string& err);

        // ---- staged (PCIe) tier ------------------------------------------
        // Fixed device slots [MG_NSTG] of bytesG+bytesU+bytesD each, carved
        // at mg_init, addressed by mg_stage_addr; PINNED mirror slots of the
        // same size (mg_stage_hbuf) are what the HOST touches - plain memcpy
        // only, no CUDA call in the service path. The in-graph
        // mg_stagecopy_kernel moves pinned -> device right after wait(flagA),
        // like the reference's copy_from_mapped kernel (session.cpp: a
        // kernel, never a copy-engine node). ONE flag per layer.
        int  mg_stage_hbuf(int slot, int part, char** out);  // pinned view
        uint64_t mg_stage_addr(int slot, int part);        // 0=g 1=u 2=d

        // ---- FNX_MG_VERIFY=1: one-shot graph MoE verifier ------------------
        // Latched at mg_init. Captures EXTRA D2H copy nodes in the walk so every
        // replay records each layer's real I/O into pinned buffers: the layer
        // input row (x), the device router ids/weights, the parts rows, the
        // combine output (blk), the shared-chain gate scalar + shared output, and
        // res after the layer's D2 combine. The host then recomputes, from the
        // RECORDED ids/w/x through the proven fused-dot path, what each layer's
        // parts rows and blk MUST be, and reports the first mismatching layer and
        // row. That pinpoints the broken stage (plan/GEMV tier vs combine weights)
        // on the FIRST graph-replayed token, without a second engine run.
        bool mg_verify_on();

        // ---- FNX_STAGE=1: GDN chain stage fingerprints (diagnostic) ------
        // Records the chain's intermediate device buffers into pinned slots
        // (capture: as graph nodes; eager: synchronously at FNX_STAGE_POS)
        // and prints identical "stage g/e" lines for a graph-vs-eager diff.
        bool mg_stage_reserve(std::string& err);  // reserve phase, pre-pin
        bool mg_stage_on();
        bool mg_stage_record(int L, int pos, const float* const* bufs,
            const int* nsz, int cnt);    // no-op unless enabled
        void mg_stage_graph_report(void); // print the first replay's record
        bool mg_record_capture(int L, const float* d_x, const float* d_blk,
            std::string& err);          // no-op unless verifying
        bool mg_record_res(int L, const float* d_res);   // no-op unless verifying
        int mg_v_active(int L);                 // 1 = this layer has a record
        const float* mg_v_x(int L);             // [E] layer input row
        bool mg_record_xpre(int L, const float* d_x, int slot); // 0/1/2 walk pos
        const float* mg_v_xpre(int L, int slot);// [E] snapshot at that position
        uint32_t mg_v_seq(int L);               // device seq at the xpre node
        uint32_t mg_v_ring(int L);              // ring from the walk-time seq
        void mg_arm_dbhash(int L);              // record graph node: hash mb->x from device
        uint64_t mg_v_dbhash(int L);
        uint32_t mg_seq_now();                  // host token counter
        uint32_t mg_mb_db();                    // raw mailbox doorbell
        const int32_t* mg_v_ids(int L);         // [NU] device router picks
        const float* mg_v_w(int L);             // [NU] device router weights
        const float* mg_v_parts(int L);         // [NU][E] rows, pick index
        const float* mg_v_blk(int L);           // [E] combine output
        float mg_v_shlogit(int L);
        const float* mg_v_sho(int L);           // [E] shared-expert output
        const float* mg_v_res(int L);           // [HCn*E] res after D2 combine
        void mg_v_off();                        // stop comparing (nodes stay)

        // False + reason once any in-graph wait timed out (check after the
        // token's stream sync; clears the word).
        bool mg_ok(std::string& err);

        // ---- capture-time recorders (called while the stream captures) ---
        float* mg_logits();                    // [NX]  router logits
        float* mg_shlogit();                   // [1]   shared-expert gate dot
        float* mg_shg();                       // [FE]
        float* mg_shu();                       // [FE]
        float* mg_shh();                       // [FE]  swiglu output
        float* mg_sho();                       // [E]   shared down output
        // DEVICE plan + doorbell (two kernel nodes). d_x = this layer's
        // device FFN input row, published for the host CPU tier.
        bool mg_resplan_pub(int L, const float* d_x);
        // wait(A)+plan copy, resident GEMVs, wait(B), staged GEMVs,
        // wait(R), CPU-row copy. d_x = device FFN input row (T=1).
        bool mg_moe_tiers(int L, const float* d_x, int gu_kind, int dn_kind);
        bool mg_step_sh_swiglu();
        // combine: k-ascending weighted sum of parts + sigmoid(gate_dot) *
        // shared row (the engine's moe_service order, native_moe.cu).
        bool mg_step_combine(float* d_blk, const float* d_topw);
        // ---- P11-H window variants (T rows; all addresses fixed at capture,
        // counts read from the device plan at launch). Buffer layout:
        //   ids/w  [T*K], per-row logits [T*NX], x/blk/sho [T*E],
        //   shared h [T*FE]; pick p = row*K + pick; dtsW[p] = p/K.
        bool mg_w_ready();
        // window scratch (device, owned by moe_graph; sized for VW_MAXT rows)
        float*   mg_w_ids();        // int32 storage [MG_MAXKW] (cast at call)
        float*   mg_w_w();          // weights      [MG_MAXKW]
        float*   mg_w_logits();     // router logits [VW_MAXT][NX]
        float*   mg_w_shlogit();    // per-row shared gate dots [VW_MAXT]
        float*   mg_w_shg();        // [VW_MAXT][FE]
        float*   mg_w_shu();
        float*   mg_w_shh();
        float*   mg_w_sho();        // [VW_MAXT][E]
        int32_t* mg_w_ids_i();      // ids as int32 (same storage)
        // device plan + doorbell for a window (d_x = contiguous [T][E]).
        bool mg_w_plan(int L, const float* d_x, int T);
        // wait(A)+plan copy, resident GEMVs, wait(B), staged GEMVs,
        // row copies. Same order as mg_moe_tiers with W-plan fields.
        bool mg_w_tiers(int L, const float* d_x, int gu_kind, int dn_kind,
            int T);
        bool mg_w_sh_swiglu(int T);
        // combine for one window row r: blk row + topw slice + shared row.
        bool mg_w_combine(int row, float* d_blk, const float* d_topw);
        // ---- window host service (own mailbox + seq counter) -------------
        bool mg_w_token_begin(std::string& err);   // seq++ for a window
        int  mg_w_svc_arrive(int L, std::string& err);
        // Strata verify: while the window graph's launch may still sit in
        // cudaGraphLaunch on its helper thread, the service poll must NOT
        // block on the driver - it queries the LAUNCH OBJECT (non-blocking)
        // at most once per 2 ms. Set before the service loop, cleared after.
        void mg_w_set_query(std::function<cudaError_t()> q);
        const int32_t* mg_w_svc_ids();
        const float* mg_w_svc_w();
        const float* mg_w_svc_x(int row);          // row base in the mailbox
        float* mg_w_svc_row(int pick);
        MgPlanW* mg_w_plan_host();
        bool mg_w_svc_raise(int L, std::string& err);
        bool mg_w_ok(std::string& err);
    }
}
