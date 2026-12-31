#pragma once
#include <cstdint>
#include <cstddef>
#include <mma.h>

namespace fnx {
    namespace cuda {

        // ---------------- IQ4_NL (legacy per-slot MoE path, currently unused) --------
        // Per-slot scratch: safe to call concurrently from distinct slots.
        static constexpr int IQ4NL_MAX_SLOTS = 64;
        bool iq4_nl_available();
        bool gemv_q6kMC_selftest();
        bool gemv_q8MC_selftest();
        bool gemv_q5MC_selftest();
        // P10d grouped-driver stage times (ms), HOST submission except G_SYNC.
        // 0 gather 1 copy 2 bcopy 3 gemm_gu 4 swiglu 5 gemm_dn
        // 6 rdA 7 rdMap 8 rdKern 9 rdD2H 10 rdPin 11 sync
        double moe_grp_ms(int i);
        double moe_grp_gpu_copy_ms();
        double moe_grp_gpu_gemm_ms();
        double moe_grp_w2_elig_ms();
        double moe_grp_w2_other_ms();
        bool iq4_nl_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool iq4_nl_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        void iq4_nl_shutdown();

        // ---------------- native dense pool ----------------------------------------
        // Weights stay in on-disk format in VRAM; dequant is fused into the GEMV.
        // Each cached tensor owns a persistent slot. x/y scratch is SHARED:
        // these entry points must be called from ONE thread at a time (the dense
        // path in forward_run is main-thread only).
        // Increased from 700 to 1024: dense_prewarm hit 700 and truncated the dense tail (2.90 GB
        // admitted vs the forward's 3.03 GB), leaving the last layers to upload
        // lazily AFTER the pin. Slots are table entries, not VRAM.
        static constexpr int NATIVE_MAX_SLOTS = 1024;
        bool native_available();
        bool native_selftest();

        // Stride helpers so callers never hardcode block sizes. -1 if invalid.
        int64_t q6k_row_bytes(int64_t cols);    // (cols/256)*210
        int64_t bf16_row_bytes(int64_t cols);   // cols*2
        int64_t q4k_row_bytes(int64_t cols);    // (cols/256)*144
        int64_t iq4xs_row_bytes(int64_t cols);  // (cols/256)*136
        int64_t q5k_row_bytes(int64_t cols);    // (cols/256)*176
        int64_t q8_0_row_bytes(int64_t cols);   // (cols/32)*34
        int64_t iq4nl_row_bytes(int64_t cols);  // (cols/32)*18

        bool q6k_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool q6k_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        // P10-T4: same GEMV + a stream-ordered device argmax of y; *top1 is
        // the greedy id (-1 if unavailable). Tie rule == a host '>' scan.
        bool q6k_gemv_top1(int slot, const float* x, float* y, int64_t rows, int64_t cols,
                           int32_t* top1);
        bool bf16_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool bf16_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        bool q4k_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool q4k_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        bool iq4xs_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool iq4xs_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        bool q5k_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool q5k_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        bool q8_0_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool q8_0_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);
        bool iq4nl_upload(int slot, const void* M_host, int64_t rows, int64_t cols);
        bool iq4nl_gemv(int slot, const float* x, float* y, int64_t rows, int64_t cols);

        // ---------------- diagnostics / A/B counters -------------------------------
        int64_t native_graph_builds();
        int64_t native_direct_calls();   // GEMVs executed (group of N counts N)
        int64_t native_pinned_calls();   // of those, how many used pinned staging
        int64_t native_group_calls();    // how many BATCHED submissions were made

        // P4c: merged same-kind group launches. multi_calls = merged launches
        // issued; multi_saved = individual launches avoided (n-1 each).
        int64_t native_multi_calls();
        int64_t native_multi_saved();
        int64_t native_hc_dev_calls();
        int64_t native_hc_dev_graphs();
        int64_t native_multi_asub();

        // Per-forward stage breakdown, in nanoseconds. Reading RESETS the counters.
        void native_stage_take(int64_t& h2d, int64_t& launch, int64_t& d2h, int64_t& sync);
        // P1b: per-size-class calls/elems/ms, per-step. Prints AND resets.
        void native_size_report(int passes);
        // GPU-busy ms/step on nat_run + gemv_group, from event pairs. Prints and resets.
        void native_gpu_busy_report(int passes);

        // Returns the native CUDA stream used by all GEMV/MoE operations.
        // Needed by graph capture to know which stream to record on.
        cudaStream_t native_stream();

        // P5a: MoE router on device. Port of Strata router_top10_kernel, bit-exact
        // to the CPU softmax+partial_sort path. Hardcoded 512 experts / top-10.
        // Returns false on any CUDA error; caller should fall back to CPU.
        bool native_router_top10(const float* h_logits, int32_t* h_ids, float* h_weights);
        // D10b C2: device-fed router for the step-graph walk (records the same
        // body, logits from a DEVICE buffer; publish node included).
        bool native_router_top10_dev(const float* d_logits);
        // P11-H: one window row's router (bit-exact same kernel, explicit
        // per-row output slice; no host mirror, no child graph).
        bool native_router_top10_row(const float* d_logits, int32_t* d_ids,
            float* d_weights);
        // P11-G graph MoE: device router outputs (valid after rt graph exists)
        // and the device expert data plane driven from device tables.
        const int32_t* native_router_dev_ids();
        const float* native_router_dev_weights();
        bool moe_step_ensure(int64_t E, int64_t FE, int cap);
        // P11-G: ncols/dsts = device plan indirection (moe_graph.cu); the
        // existing mg_selftest/mg_step_layer calls pass them explicitly.
        bool moe_step_gu_dn(int n, const size_t* planeG, const size_t* planeU,
            const size_t* planeD, const int* dts, const float* dx,
            int64_t E, int64_t FE, int gu_kind, int dn_kind,
            const int* ncols, const int* dsts);
        float* moe_step_h_dev();
        float* moe_step_o_dev();
        // D10b C2: whole-step capture state. gstep::capture owns the flag;
        // every CUDA wrapper records its body inline while it is set.
        void step_capture_begin();
        void step_capture_end();
        bool step_capture_active();

        // P10a.4: GDN recurrence on device. Port of Strata native_gdn.cu `step`.
        // ALL pointers are DEVICE. state is updated in place; out is [h_v][128].
        // state is OUR layout [h][j][i] (contract i, output j), so the strides are
        // fixed by the kernel; the two stride args are ignored and kept for ABI stability.
        // tiled=0 -> q_head = h % h_k (our VERIFIED hmap=1); 1 -> h/(h_v/h_k).
        // o carries NO 1/sqrt(Sk) scale — qsc is already folded into qn.
        // NOT bit-exact vs the CPU fp64 path: fp32 + butterfly reduction order.
        // A one-time selftest on first call reports max_abs / RMS vs a scalar
        // fp64 reference and refuses the kernel above 1e-4 RMS.
        bool native_gdn_step(float* d_state, const float* d_q, const float* d_k,
            const float* d_v, const float* d_a, const float* d_beta,
            float* d_out, int h_k, int h_v,
            int st_row_stride, int st_head_stride, int tiled);

        // The other three links of the GDN chain, T=1. All pointers DEVICE.
        // conv_silu: hist is [3][C] RAW qkv, shifted in place; wT is [4][C].
        // l2: rows of 128; after=1/sqrt(128) for q, 1.0f for k (our semantics).
        // epi: in place on o, sn is one shared 128-vector.
        bool native_gdn_conv_silu(float* d_hist, const float* d_in, const float* d_wT,
            float* d_out, int C);
        // T-batched: history taps / state shards held in registers across t.
        // in/out are [T][C] and [T][qkvD]; q/k [T][h_k*128]; v/a/beta/out [T][h_v*128]
        // and [T][h_v]. t is sequential inside each warp.
        bool native_gdn_conv_silu_T(float* d_hist, const float* d_in, const float* d_wT,
            float* d_out, int C, int T);
        bool native_gdn_l2_T(const float* d_src, size_t src_stride,
            float* d_dst, size_t dst_stride, int rows_per_t, int T,
            float eps, float after);
        // QSA partial RoPE. nr = rope_dims (only [0,nr) rotates), gj=0 split-half.
        // Host q/k in/out; T*(Hq+Hkv)*Dh*4 staged each way.
        bool native_rope_staged(float* h_q, float* h_k, int Hq, int Hkv, int Dh,
            int nr, int T, long long pos_start, double base, int gj);
        bool native_gdn_chain_T(int gidx, int Hk, int Hv, int Sk, int qkvD, int inner,
            int T, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o);
        // P11-H: verification-window chain. Never mutates hist/state; staged
        // outputs identical to sequential T=1 chains (ktest BIT-EXACT gate on
        // the kernels). commit_w advances exactly r = *d_rdev accepted rows.
        bool native_gdn_chain_w(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int inner, int T, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o,
            int ab_dev = 0);
        bool native_gdn_chain_w_fetch(float* h_o, int T, int inner);
        bool native_gdn_commit_w(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int T, int tiled, const int* d_rdev);

        // P10a: device-resident residual. [maxT][E] floats, mirrored to host.
        bool d_cur_reserve(int maxT, int E);
        float* d_cur_ptr(int t);      // device pointer for token t
        int d_cur_E();
        int d_cur_T();
        bool d_cur_upload(int t, const float* host_ptr);  // H2D one token
        bool d_cur_add_residual(int t, float* host_cur,
            const float* d_blk, const float* d_inj, float w);  // device add + D2H
        void d_cur_free();
        // v_stride is the PER-TOKEN stride of v in floats. v points into conv,
        // so pass qkvD; out is a separate contiguous [T][h_v*128] buffer.
        // ---- P11-H: verification-window primitives (see DESIGN in
        // progress.md). A T-row window NEVER mutates persistent state;
        // the commit graph advances the accepted prefix. Row counts are
        // read from DEVICE memory (rdev) so one capture serves any r.
        constexpr int VW_MAXT = 8;   // window widths T in {2,4,8} <= 8
        // Window conv: per-row silu(conv) outputs from the CURRENT history;
        // hist is read-only (rows stay staged until the commit).
        bool native_gdn_conv_win(const float* d_hist, const float* d_rows,
            const float* d_wT, float* d_out, int C, int T);
        // Commit conv history: advance exactly min(T,*rdev) rows (rdev may
        // be nullptr = all T). Bit-exact vs T sequential conv steps.
        bool native_gdn_hist_commit(float* d_hist, const float* d_rows,
            const int* d_rdev, int C, int T);
        // Bounded recurrence step: rows R=min(T,*rdev) advance the state;
        // writeback=0 leaves the state bytes untouched (window arm; it
        // still produces every R-row output from the untouched start).
        bool native_gdn_step_TR(float* d_state, const float* d_q,
            const float* d_k, const float* d_v, const float* d_a,
            const float* d_beta, float* d_out, int h_k, int h_v, int T,
            int tiled, size_t v_stride, const int* d_rdev, int writeback);
        // Per-row argmax: T logits rows -> T token ids into a HOST-MAPPED
        // int array (visible with no D2H after a stream sync).
        bool native_argmax_rows(const float* d_logits, int* d_idsMapped,
            int V, int T);
        // One shared pinned id buffer (VW_MAXT ints); returns host+device
        // views. nullptr on failure.
        bool vw_ids_pin(int** hostOut, int** devOut);
        // Unit gates for the primitives above (ktest calls it).
        bool vw_selftest();
        bool native_gdn_step_T(float* d_state, const float* d_q, const float* d_k,
            const float* d_v, const float* d_a, const float* d_beta, float* d_out,
            int h_k, int h_v, int T, int tiled, size_t v_stride);
        bool native_gdn_l2(float* d_rows, int nrows, float eps, float after);
        bool native_gdn_epi(float* d_o, const float* d_z, const float* d_sn,
            int nrows, float eps);

        // P10a.4 workspace. MUST be called from gpu_reserve_all, BEFORE the
        // arena is registered: cudaMalloc fails after the 44 GiB pin.
        // ~124 MB for this geometry, taken from REST, never from the expert cache.
        // Once reserved, the DEVICE state is authoritative -- ctx->gdn_state is
        // a staging copy and park_gather must D2H before reading it.
        // wcols (>0, = n_embd) also allocates the D9 weight mirror for the
        // device alpha/beta dots; 0 disables that feature. Optional: a failed
        // wab allocation does not fail the reserve.
        bool gdn_dev_reserve(int n_gdn, int Hv, int Hk, int Sk,
            int qkvD, int inner, int kern, int maxT, int wcols);
        bool   gdn_dev_ready();
        int    gdn_dev_maxT();
        float* gdn_dev_state(int gidx);   // [Hv][Sk][Sk], zeroed at reserve
        float* gdn_dev_hist(int gidx);    // [kern-1][qkvD] RAW qkv, zeroed
        float* gdn_dev_wT(int gidx);      // [kern][qkvD] transposed conv pack
        float* gdn_dev_sn(int gidx);      // [Sk]
        float* gdn_dev_dt(int gidx);      // [Hv]
        float* gdn_dev_sa(int gidx);      // [Hv]
        float* gdn_dev_qkv();             // T=1 scratch, [qkvD]
        float* gdn_dev_z();               // [inner]
        float* gdn_dev_conv();            // [qkvD]
        float* gdn_dev_qn();              // [Hk*Sk]
        float* gdn_dev_kn();              // [Hk*Sk]
        float* gdn_dev_o();               // [inner]
        float* gdn_dev_al();              // [Hv]
        float* gdn_dev_be();              // [Hv]
        float* gdn_dev_gg();              // [Hv]
        // P11-D D9 device alpha/beta dots (implementation: gdn_ab.cu).
        bool   gdn_dev_ab_ready();
        int    gdn_dev_ab_cols();
        bool   gdn_dev_ab_bound(int i);
        float* gdn_dev_ab_wa(int i);
        float* gdn_dev_ab_wb(int i);
        float* gdn_dev_ab_out();          // raw [2*Hv] (al then be)
        float* gdn_dev_ab_out_w();        // P11-H raw alpha rows [VW][Hv]
        int32_t* g_rdev_pin();            // P11-H mapped accepted-row count
        bool   gdn_dev_ab_bind(int i, const float* hwa, const float* hwb);
        // D2H dots to host + record event; wait only that event (keeps the
        // qkv/gate GEMV overlapping the host sig/splus transform).
        bool   gdn_dev_ab_fetch(cudaStream_t s, float* dst_a, float* dst_b, int Hv);
        bool   gdn_dev_ab_wait();
        void   gdn_dev_free();
        float* gdn_dev_x();               // [qkvD] device GEMV input
        float* gdn_dev_ssm();             // [qkvD] device ssm_out result
        // Uploads wT/sn/dt/sa once per layer. SYNCS -- call before any capture.
        bool gdn_dev_load(int gidx, const float* wT, size_t nwT,
            const float* sn, const float* dt, const float* sa);
        // Gate constants (dt, sa) only - needed before the GEMV group runs.
        bool gdn_dev_load_gate(int gidx, const float* dt, const float* sa);
        // FNX_GDN_GATE_DEV (default on): dots+sigmoid+softplus stay on device,
        // the chain/body graphs read dgg/dbe without an H2D node.
        bool gdn_gate_dev_wanted();
        // N GEMVs with x and every y on DEVICE. No copies, no sync, capture-safe.
        // Refuses if an async group is pending, or if R is unresolved while capturing.
        bool native_gemv_group_dev(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* d_x, float* const* d_ys);
        int64_t gdn_dev_calls();
        bool gdn_dev_verified();   // workspace ready AND step kernel gated OK
        // ktest-only: runs the QSA head split_norm gate standalone.
        bool qsa_head_selftest();
        // Ownership transfer of state + conv history. acquire pulls host->device
        // once; release pushes device->host before any CPU recurrence reads them.
        bool gdn_dev_acquire(int gidx, const float* h_state, const float* h_hist);
        void gdn_dev_release(int gidx, float* h_state, float* h_hist);
        void gdn_dev_mirror(int gidx, float* h_state, float* h_hist);  // D2H, keeps ownership
        void gdn_dev_invalidate();                                     // host authoritative
        // The whole T=1 chain as ONE graph per layer. Caller has already queued
        // the qkv/gate GEMV into gdn_dev_qkv()/gdn_dev_z() on the native stream.
        // gemm_t with device fp32 in and device fp32 out. No copies, no sync.
        // d_xs is [T][C] with xstride == C; d_ys[i] is [T][rows[i]] contiguous.
        bool native_gemm_t_dev(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* d_xs, int64_t xstride, float* const* d_ys, int T);
        // defer=true: return right after the graph launch (no host sync). The
        // in-graph D2H lands in the per-layer pinned slot; nothing on the host
        // may read h_o until native_gdn_chain_harvest() runs.
        bool native_gdn_chain(int gidx, int Hk, int Hv, int Sk, int qkvD, int inner,
            float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, float* h_o, bool defer = false);
        // D3b-2: whole attention body (chain + ssm_out GEMV + hc_combine) as
        // one graph per layer. Only for T==1 decode with the device residual
        // and the mix chain armed; refuses on any change -> step-by-step path.
        bool native_gdn_body(int gidx, int Hk, int Hv, int Sk, int qkvD,
            int inner, float eps, float qsc, int tiled,
            const float* h_gg, const float* h_be, const float* h_inj,
            int ssmSlot, int ssmKind, int64_t ssmRows, int64_t ssmCols, int hc);
        bool native_gdn_chain_harvest(int gidx, float* h_o);
        // P11-D D4a: QSA head chain on device at T=1: qkv group GEMV ->
        // split/rms_norm (bit-exact with forward.cpp rms_norm_w) -> rope
        // (device pos table) -> one D2H. dcur = device mixA residual row.
        bool native_qsa_head_dev_w(const int* sl, const int* kd, const int64_t* rr,
            const int64_t* cc, const float* d_xs, const float* h_nq, const float* h_nk,
            float eps, int Hq, int Hkv, int Dh, int nr, double rope_base, int gj,
            long long pos_start, int T,
            float* h_q, float* h_k, float* h_v, float* h_g,
            float** dq_out, float** dk_out, float** dv_out, float** dg_out);
        bool native_qsa_head_dev(const int* sl, const int* kd, const int64_t* rr,
            const int64_t* cc, const float* dcur, const float* h_nq, const float* h_nk,
            float eps, int Hq, int Hkv, int Dh, int nr, double rope_base, int gj,
            long long pos_start,
            float* h_q, float* h_k, float* h_v, float* h_g,
            float** dq_out = nullptr, float** dk_out = nullptr,
            float** dv_out = nullptr);

        // P11-D D10a-3: attention tail on device, capture-only. Un-rotates
        // and gates the fa2 device output (g_faO), then runs attn_out GEMV
        // straight into the device rc blk. Call only with the head chain of
        // THIS layer already queued (gate row at g_gd.ogq). T=1.
        bool qsa_attn_tail_dev(int slot, int kind, int64_t rows, int64_t cols,
            int Hq, int Dh);

        // P11-H: window tail (T rows). gate rows are the W frames written by
        // native_qsa_head_dev_w of THIS layer; attn_out GEMM writes the T
        // rc-blk rows at rc_blk_dev(0).
        bool qsa_attn_tail_dev_w(int slot, int kind, int64_t rows, int64_t cols,
            int Hq, int Dh, int T);

        // GDN device workspace. MUST be reserved pre-pin (gpu_reserve_all).
        // State is DEVICE-AUTHORITATIVE: park_gather needs gdn_dev_state_get,
        // park_scatter needs gdn_dev_state_put. ctx->gdn_state is staging only.
        bool   gdn_dev_ready();
        bool   gdn_dev_reserve(int n_layers, int Hv, int Hk, int Sk, int qkvD, int inner);
        float* gdn_dev_state(int idx);
        float* gdn_dev_hist(int idx);
        float* gdn_dev_wT(int idx);
        float* gdn_dev_const(int idx);   // [sn Sk][dt Hv][sa Hv]
        float* gdn_dev_buf(int which);   // 0 qkv 1 z 2 conv 3 qn 4 kn 5 o 6 al 7 be 8 gg
        bool   gdn_dev_upload(int idx, const float* h_wT, const float* h_sn,
            const float* h_dt, const float* h_sa);
        bool   gdn_dev_state_get(int idx, float* h_dst);
        bool   gdn_dev_state_put(int idx, const float* h_src);

        // Batched GEMV: N tensors sharing ONE input x. One H2D + N launches + N D2H
        // + ONE stream wait, instead of N of each. Kernels and their order are
        // unchanged -> bit-identical to N separate calls.
        bool native_gemv_group(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* x, float* const* ys);

        // P4d: submit-only group. H2D + launches + D2H queued on g_natS through
        // PINNED staging, no sync. ys[] must stay valid until finish(). One group
        // in flight. Declared here so definition order in the .cu does not matter.
        bool native_gemv_group_submit(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* x, float* const* ys);
        bool native_gemv_group_finish();

        // P6d: n tensors sharing ONE input block of T columns. xs is T x cols with
        // row stride xstride (must equal cols); ys[i] is T x rows[i], contiguous.
        // Columns are tiled internally, so scratch never reallocates mid-run and
        // g_natX/g_natY are untouched (captured HC graphs stay valid).
        // Requires uniform cols. Bit-exact vs T separate group calls.
        bool native_gemv_multi_t(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* xs, int64_t xstride,
            float* const* ys, int T);

        // P6e SPIKE. Q6_K slot only. Compares dequant->FP16 + one cuBLAS GEMM
        // against T native GEMVs on the same weights and the same T inputs.
        // rep[0]=dequant [1]=x-cvt [2]=gemm [3]=d2h [4]=spike total
        // rep[5]=baseline total [6]=max abs diff. All ms except [6].
        bool spike_dense_gemm(int slot, int kind, int64_t rows, int64_t cols,
            const float* xs, int T, float* ys, double* rep);

        // P6e expert spike. gufmt 0/1/2 = IQ3_XXS/IQ2_S/IQ3_S,
        // dfmt 3/4 = IQ4_NL/Q2_0. One expert, K tokens.
        // rep[0..7] = upload, dequant, x-cvt, gemm g+u, swiglu, gemm down,
        //             d2h, total (ms). ys = K*E floats.
        bool spike_moe_gemm(int gufmt, int dfmt, int64_t E, int64_t FE,
            const uint8_t* qg, const uint8_t* qu, const uint8_t* qd,
            int64_t gb, int64_t ub, int64_t db_,
            const float* xs, int K, float* ys, double* rep);

        // P6e: dequantise to FP16 + ONE cuBLAS GEMM per tensor over all T columns.
        // Same signature as native_gemv_multi_t so the caller can try either.
        // NOT bit-exact: FP16 rounding of weights AND activations (measured
        // max|diff| 1.46e-3 on blk.0.attn_qkv at T=512). Gated on ids + KL.
        // FNX_GEMM_T=1 enables. Requires uniform cols and xstride == cols.
        bool native_gemm_t(int n, const int* slots, const int* kinds,
            const int64_t* rows, const int64_t* cols,
            const float* xs, int64_t xstride,
            float* const* ys, int T);

        // P5a: whole HC mix on device, ONE graph per prefix.
        //   norm(x)*nw -> down/inject -> silu -> up -> gated-mean combine
        // Only `out` (E floats) and `inj` (hc floats) return to the host; xn and
        // gate stay resident. Key must be stable per (prefix) for graph reuse.
        // NOT bit-exact: fp64 block-reduction order on the norm sum, and device
        // expf != MSVC expf on the combine. Gate on greedy ids + RMS.
                // P5b: T-batched HC mix. Same kernels with a t index added, so the gate
        // is BYTE-IDENTICAL vs T single native_hc_mix calls (not vs the host
        // path -- native_hc_mix is already non-bit-exact there by design).
        bool native_hc_mix_T(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host, const float* x, float* out, float* inj,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, int T);
        void hc_T_free();

        bool native_hc_mix(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host,
            const float* x, float* out, float* inj,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, bool use_graph);

        // ---- P11-D D2: permanent device-residual chain (T=1 decode) ----
        // Graph-capturable edges over res/cur/blk/inj; fixed device buffers,
        // reserved in reserve_workspaces, never freed. The caller keeps the
        // host Act as a lazy mirror: it is refreshed by rc_res_download only
        // at the points where host code reads res (PLE, dumps, head, MoE
        // island entry). All chain traffic rides g_natS (native stream).
        bool    rc_chain_ok();
        // P11-H: rowoff selects a verification-window row (0 = the T=1 row,
        // the ONLY value every pre-existing caller passes).
        float*  rc_res_dev(int rowoff = 0);   // [VW_MAXT][HD_WR] residual
        float*  rc_cur_dev(int rowoff = 0);   // [VW_MAXT][HD_E]  mix output
        float*  rc_blk_dev(int rowoff = 0);   // [VW_MAXT][HD_E]  combine input
        float*  rc_inj_dev();                 // [8]     inject vector (row 0)
        bool    rc_res_upload(const float* h, int64_t n, int rowoff = 0);
        bool    rc_blk_upload(const float* h, int64_t n, int rowoff = 0);
        bool    rc_inj_upload(const float* h, int64_t hc, int rowoff = 0);
        bool    rc_res_download(float* h, int64_t n, int rowoff = 0);   // SYNCS
        // Chain variant of native_hc_mix: graph reads res on-device, writes
        // cur on-device; host out/inj mirrors are still filled. Returns false
        // (caller must fall back to the host path) if the chain is absent.
        bool native_hc_mix_dev(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host,
            const float* x, float* out, float* inj,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, bool use_graph, int rowoff = 0);
        // P11-G2b: pre-warm the first-call branch of the device (chain) mix
        // OUTSIDE the token capture: hd_ensure allocs, r_pick autotune, the
        // multi probe and the subgraph build all sync. Enqueues nothing.
        bool native_hc_mix_dev_warm(int sg, int kg, int si, int ki, int su, int ku,
            const char* key, const float* nw_host,
            int64_t lr, int64_t Wr, int64_t E, int64_t hc,
            float eps, float inv_hc, bool use_graph, int rowoff = 0);

        void native_shutdown();

        // ---------------- resident MoE down-projection cache -----------------------
        static constexpr int MOE_MAX_BATCH = 64;
        bool    native_mem_info(size_t& free_bytes, size_t& total_bytes);
        bool    moe_down_init(size_t budget_bytes);
        // Pre-pin reservation: allocate the MoE workspaces before the arena is
        // registered, so no cudaMalloc fires afterwards.
        bool    gl_pool_reserve(size_t bytes);
        bool    rd_buf_reserve(size_t na, size_t ns);
        // Reserve every grow-only workspace BEFORE the arena pin. maxT is the
        // largest core chunk the engine will run.
        // P11-B try-fit: free every T-scaled grow-only buffer so the next
        // chunk rung can be reserved clean. Call only before the arena pin.
        void    release_grown_workspaces();
        struct  MgInit;   // defined in moe_graph.cuh; opaque here
        bool    reserve_workspaces(int64_t E, int64_t FE, int64_t NU,
            int maxT, int64_t max_kv, const MgInit* mg = nullptr);
        // P2.4b: grow the PINNED host staging (ht_host, fa_host, GDN pins)
        // to the PLANNED chunk rows. Call once per run, after the chunk
        // plan is decided and before the arena pin. Grow-only.
        bool    reserve_pinned_staging(int64_t E, int rows);
        int64_t moe_down_slice_bytes(int kind, int64_t rows, int64_t cols); // 0=IQ4_NL 1=Q2_0
        int     moe_down_alloc(int64_t nbytes);
        void    moe_down_free(int slot, int64_t nbytes);   // P3d
        // T4: one [gate|up|down]+guard BLOB per resident expert; three
        // consecutive slot ids (su=sg+1, sd=sg+2) so every existing slot
        // consumer keeps working. Free ONLY with moe_down_free3.
        int     moe_down_alloc3(int64_t gb, int64_t ub, int64_t db, int64_t guard,
            int* sg, int* su, int* sd);
        void    moe_down_free3(int sg, int su, int sd, int64_t gb, int64_t ub,
            int64_t db, int64_t guard);
        bool    moe_down_upload(int slot, const void* host, int64_t nbytes);
        bool    moe_down_upload_async(int slot, const void* host, int64_t nbytes);
        bool    moe_down_uploads_sync();
        bool    moe_down_batch(int kind, const int* slots, int n,
            int64_t rows, int64_t cols, const float* x, float* y);
        size_t  moe_down_used();
        bool    moe_down_resize(size_t target_budget);
        bool    moe_down_valid();
        size_t  moe_down_capacity();
        void    vram_mark(const char* tag);
        bool    fwht256_rows(const float* src, float* dst, int64_t n_rows);
        bool    fwht256_selftest();
        bool    fa2_decode_reserve(int Hq, int nsplit_max);
        void    fa2_decode_free();
        bool    fa2_decode(const float* q, const float* K, const float* V,
            const uint8_t* K8, const uint8_t* V8, int row_bytes,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
             int64_t pos_start, float kqsc, int nsplit, float* ao_out,
             double* rep = nullptr,
             const uint8_t* dK8 = nullptr, const uint8_t* dV8 = nullptr, bool dev_args = false,
             bool mask_dev = false, const float* q_dev = nullptr);
        // P11-D: true once the DEVP (graph-safe) args path passed its
        // bit-exact selftest. Callers gate their dev_args choice on this.
        bool    fa2_dev_ready();
        bool     kv_dev_reserve(int n_layers, int n_cells, int row_bytes);
        uint8_t* kv_dev_ptr(int qidx, bool is_v, int cell);
        int      kv_dev_cells();
        bool     kv_dev_put(int qidx, bool is_v, int cell, const uint8_t* row);
        // P11-D D5a: device-side KV row quantization (Q8) straight from the
        // QSA head chain's device k/v. Writes the device window row and the
        // host pool row; self-gated once (byte-exact vs host pipeline).
        bool     qsa_kv_selftest();
        bool     qsa_kv_row_dev(int qidx, int cell, const float* dka,
            const float* dva, int Hkv, int Dh, uint8_t* h_poolK, uint8_t* h_poolV);
        void     kv_dev_free();
        void     kv_dev_reset();
        int      kv_stage_cells();
        size_t   kv_stage_bytes();
        bool     kv_stage_borrow();
        bool     kv_stage_reserve(int max_cells, int row_bytes);
        bool     fa2_sel_reserve(int maxT, int max_sel);
        bool     fa2_sel_selftest();
        bool     qsa_tau_selftest();
        bool     qsa_pick_selftest();
        bool     qsa_score_pick(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            int64_t pos_start, uint32_t kpool, int np, uint32_t* pick_out);
        // P11-D graph-safe arm: n_vis/pos_start read from the device step
        // block; n_stride is the frozen row stride (>= n_vis, caller-owned).
        bool     qsa_score_pick_dev(const float* q, const float* pooled,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out);
        bool     qsa_dev_selftest();
        // P11-D D10a-1: device pool mirror (see Progress.md P11-D4 design).
        bool     qsa_pool_reserve(int nQsaLayers, int poolRows);
        // Selftest + reserve combined (ktest smoke; engine gates inline).
        bool     qsa_pool_gate(int nQsaLayers, int poolRows);
        bool     qsa_idx_append_dev(int qi, long long pos,
            const float* ring_slot, const float* gamma, float eps,
            float inv_kp, int f16, double rope_base, int nr, int gj);
        bool     qsa_pool_ready(int qi, int64_t n);
        // Debug gate: byte-compare host-built pool row vs the device mirror.
        // -1 = helper failed; 0 = identical; else first differing index.
        int      qsa_pool_cmp_row(int qi, int b, const float* hostRow);
        const float* qsa_pool_ptr(int qi);
        void     qsa_pool_reset();
        bool     qsa_score_pick_dev_pool(const float* q, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out);
        // P11-D D10a-2: whole indexer chain (projections gemv + ring +
        // pool close + iqz) on device. d_x = device activation row;
        // slots/kinds/rows/cols = q_proj,k_proj pairs (order matters).
        // d_x==nullptr skips the gemv (selftest pre-loads the outputs).
    // P11-H: rowoff selects the WINDOW ROW (0..VW_MAXT-1): pos-derived
    // state (ring slot, block close, rope tables) is computed from
    // pos+rowoff, and the rope tables travel in that row's pinned slot.
    bool qsa_idx_dev_chain(int qi, const int* slots, const int* kinds,
        const int64_t* rows, const int64_t* cols, const float* d_x,
        const float* gamma_q, const float* gamma_k, float eps, int f16,
        double rope_base, int nr, int gj, long long pos,
        float* hostRing, float* hostPool, int rowoff = 0);
        // Rope'd iqz block (4 x 128 floats) for the scorer; nullptr if off.
        float*   qsa_idx_dev_q(int qi, int rowoff = 0);
        // False once the pos window exceeds the reserved pool rows.
        bool     qsa_idx_dev_fits(long long pos);
        bool     qsa_score_pick_dev_qdev(const float* dQ, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np, uint32_t* pick_out);
        // P11-D D10a: keep the pick in g_qsI (no D2H); qsa_mask_from_pick_dev
        // then writes the fill_mask-equivalent row straight into the fa2
        // window mask buffer. fetch/upload move the kept pick both ways.
        bool     qsa_score_pick_dev_qdev_keep(const float* dQ, int qi,
            int T, int64_t n_vis, int64_t n_stride, uint32_t n_head,
            uint32_t dim, float scale, int64_t pos_start, uint32_t kpool,
            int np);
        bool     qsa_pick_dev_fetch(int T, int np, uint32_t* out);
        bool     qsa_pick_dev_upload(int T, int np, const uint32_t* pick);
        // P11-D D10b: graph-safe g_step refresh (see gemv_quant.cu). The
        // mapped host block is 4 int32 slots: [0..1]=pos_start, [2]=n_vis,
        // [3]=n_kv, then nsplit/pad - layout mirrors StepParams.
        // P11-D (docs/Lazy_Allocs.md): pre-admit HC norm weights into the
        // hd_norm_dev device cache, then close all post-reserve growth in
        // this translation unit. After ws_mark_pinned every grow branch
        // REFUSES instead of cudaMalloc/cudaHostAlloc.
        bool     hc_norm_admit(const char* key, const float* host, int64_t n);
        void     ws_mark_pinned();
        bool     step_mapped_init();
        int32_t* step_mapped_host();
        // P11-E: per-token staging for the graph service loop (see
        // gemv_quant.cu). step_slot_write writes the StepParams image into
        // all mapped slots (no CUDA call); qsa_token_stage(pos) advances
        // the pool/window bookkeeping and mirrors the window rows into the
        // host pool cache (call AFTER the step's stream retired).
        bool     gemv_dev_prereg(int slot, int kind, int64_t rows, int64_t cols);
        void     step_slot_write(long long pos);
        int      kv_window_cap();
        bool     qsa_token_stage(long long pos);
        // Consumers use the ST_* slots (see gemv_quant.cu): 0=rope/chain,
        // 1=indexer (n_vis), 2=fa2 (n_kv/nsplit). step_copy_node records the
        // copy node for one mapped slot; step_upload writes a slot and
        // records the node during capture.
        bool     step_copy_node(cudaStream_t s, int slot = 0);
        // P11-D D3c/D10b: graph-mode mixF doorbell service + stream control.
        void     native_subm_set(cudaStream_t subm);
        bool     native_mixf_wait(uint32_t want);
        uint32_t native_mixf_seq();
        bool     hc_mix_mirror(float* out, float* inj, int64_t E, int64_t hc);
        // D10b whole-step graph: go flag + island/tail doorbell.
        bool     step_go_init();
        void     step_go_reset();
        void     step_go_raise(uint32_t j1);
        uint32_t* step_go_dev();
        bool     step_wait_node(uint32_t j1, cudaStream_t s);
        bool     step_out_init();
        const float* step_out_mapped();
        bool     step_out_node(cudaStream_t s);
        bool     step_in_node(cudaStream_t s);
        uint32_t step_out_seq();
        bool     step_out_wait(uint32_t want);
        void step_service_mode(bool on);
        bool     step_service_stream();
        bool     rc_uploads_finish();
        bool     step_go_init();
        void     step_go_reset();
        uint32_t native_mixf_seq();
        bool     step_wait_node(uint32_t j1, cudaStream_t s);
        bool     qsa_mask_dev_ok();
        bool     qsa_kv_gate();   // P11-G2b: run lazy kvq selftest pre-capture
        bool     qsa_mask_from_pick_dev(int n_kv, int64_t pos_start, uint32_t kpool,
            uint32_t np, uint32_t nv, uint32_t nt);
        bool     qsa_mask_from_pick_dev_w(int n_kv, int64_t pos_start, uint32_t kpool,
            uint32_t np, uint32_t nv, uint32_t nt, int rowoff);
        bool     qsa_mask_dev_fetch(uint8_t* out, int n_kv);
        bool     qsa_topk_tau(const float* s, int T, int nv, int np, float* tau_out);
        bool     fa2_prefill_sparse(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint32_t* cells, const uint32_t* coff,
            int T, int n_kv, int Hq, int Hkv, int DH, float kqsc, float* ao_out);
        bool     fa2_prefill_sel(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint32_t* cells, const uint32_t* coff,
            int T, int n_kv, int Hq, int Hkv, int DH, int64_t pos_start,
            float kqsc, float* ao_out);
        void     kv_stage_free();
        bool     fa2_decode_sel(const float* q, const uint8_t* hK8, const uint8_t* hV8,
            int row_bytes, const uint32_t* cells, int n, int Hq, int Hkv, int DH,
            float kqsc, int nsplit, float* ao_out, double* rep = nullptr);
        bool     kv_dev_ready(int qidx, int n_kv);
        void* moe_scratch_alloc(size_t bytes);
        bool    moe_scratch_reset();
        bool    moe_scratch_live();
        void    moe_slab_release();
        // T6 (row 1.2 item 6): the Strata lend rule. moe_slab_rollback makes
        // the released resident tail borrowable and sets the borrow mark;
        // moe_scratch_reset then rewinds to the MARK (never into kept cache);
        // moe_slab_unmark ends the prompt (refill completed). moe_scratch_gen
        // counts rewinds so region holders detect stale pointers.
        bool    moe_slab_rollback(uint64_t base_addr);
        void    moe_slab_unmark();
        bool    moe_slab_marked();
        uint64_t moe_scratch_gen();
        bool    moe_lend_selftest();   // T6 allocator contract (ktest)
        bool    moe_mmq_bound(int64_t* T_out);  // MQ layout bound? (ktest)
        bool    moe_region_lend_scenario_selftest();   // A3 lend->region (ktest)
        // ---- Row 1.3 A3 (2026-12-30): the §6.4 rule - a chunk's buffers
        // are paid for by the cache's LENT tail, exactly like Strata's
        // Prefill::relayout(carve from borrow).
        // ws_region_bytes(T): the exact bytes ws_region_acquire carves from
        // the lent slab (the §6.4 scan's price for the device ws family).
        // ws_region_acquire(T): carve + swap the ws backings for the
        // duration of one prefill; release restores them and rewinds the
        // slab to the pre-acquire cursors. At T <= the reserved 512 base
        // both are strict no-ops. Contract + T6 composition: ktest.
        bool    prefill_region_selftest();   // ktest: the region contract
        size_t ws_region_bytes(int T, int64_t E, int64_t FE, int64_t NU, int64_t max_kv);
        void moe_scratch_pool(size_t& used_out, size_t& cap_out);
        void moe_scratch_segments();
        bool    ws_region_acquire(int T, int64_t E, int64_t FE, int64_t NU, int64_t max_kv);
        void    ws_region_release();
        bool    ws_region_active();   // a region swap is in effect
        // A3 one-layout: moe_mmq_layer registers its layout taker so the
        // region pass carves the MMQ buffers in the SAME pass and order the
        // price counts (Strata relayout/bytes_needed, prefill.cpp:1671/1882).
        // suballoc: when acquiring INSIDE the shared phase region, the taker
        // must take its bytes from the region's MoE sub-cursor, not from a
        // second moe_scratch_alloc bump (Strata: the MoE set is one Alloc c
        // over the same base, prefill.cpp:2701-2702). null = standalone
        // borrow from the slab (the 512-arm walk).
        typedef bool (*MqRegionTaker)(int64_t T, int64_t E, int64_t FE,
            int64_t NU, bool acquire, size_t* bytes_out,
            void* (*suballoc)(size_t nb, void* ctx), void* subctx);
        void    mq_region_register(MqRegionTaker fn);
        // moe_mmq_layer.cu: exact device-slab bytes the MMQ borrow takes at
        // chunk T (the other half of the planner's price).
        size_t  moe_mmq_borrow_bytes(int64_t T, int64_t E, int64_t FE, int64_t NU);
        // Strata "mmq-direct n of N" engagement counters (row 1.2 item 4):
        // pairs served in-place vs total routed pairs since the last reset.
        void moe_mmq_direct_counts(uint64_t* nd, uint64_t* tot, bool reset);
        // T4: the resident-direct exports (moe_mmq_layer.cu). slot_guard = the
        // per-blob guard bytes the cache must reserve (mmq::kSlotGuard when
        // FNX_MQ_DIRECT=1, else 0); direct_eligible = the per-layer check of
        // Strata prefill.cpp:2070-2093 for one (gate/up, down) type pair.
        size_t  moe_mmq_slot_guard();
        bool    moe_mmq_direct_eligible(int gu_ty, int dn_ty, int64_t E, int64_t FE);
        // Tell the copy path where the arena's registered range ends.
        void    set_pinned_limit(const void* base, size_t bytes, int objects = 1);
        /// Read back the registered host range (see set_pinned_limit). Callers that
        /// stage H2D copies MUST use this: async copies from pageable host memory
        /// fail on this process (working set fully locked).
        void    get_pinned_limit(const void** base, size_t* bytes);
        bool    moe_down_gate_test();
        int64_t moe_down_gpu_calls();
        void    moe_down_shutdown();

        // ---------------- resident full-expert (gate+up+down) GPU path -------------
        // gu_kind:   0=IQ3_XXS(18) 1=IQ2_S(22) 2=IQ3_S(21)
        // down_kind: 0=IQ4_NL(20)  1=Q2_0(42)
        // submit is ASYNC on the native stream; finish() syncs and copies out.
        // y must stay alive until finish() returns. One batch in flight at a time.
        // ts[i] = which x row pair i reads; nx = number of x rows staged.
        // Defaults preserve the decode call site exactly: ts=nullptr -> all
        // zeros, nx=1 -> one shared x, bit-identical to the old behaviour.
        bool moe_gu_batch_submit(int gu_kind, int down_kind,
            const int* gs, const int* us, const int* ds, int n,
            int64_t E, int64_t FE, const float* x, float* y,
            const int* ts = nullptr, int64_t nx = 1);
        bool moe_gu_batch_finish();
        // Async single GEMV on the native stream (shared-expert down). No sync inside.
        // x is consumed at submit; y is filled by native_gemv_finish(). Both buffers
        // must stay valid until native_gemv_finish() returns. One in flight max;
        // returns false if busy/unsupported -> caller uses the sync path.
        // moe_gu_batch_finish() awaits the same stream, so after it, finish() is a memcpy.
        bool native_gemv_submit(int slot, int kind, const float* x, float* y,
            int64_t rows, int64_t cols);
        bool native_gemv_finish();

        // P6e grouped expert WMMA. ty 18/22/21 -> WK=256; 42/20 -> WK=128.
        // W = n_experts contiguous at expert_bytes stride; X (__half) and Y
        // (float) rows grouped by expert, bounds[n_experts+1].
        bool moe_grouped_gemm(int ty, const void* W, size_t expert_bytes, size_t row_bytes,
            int n_out, int K, const void* X, int ldx,
            const int32_t* bounds, int n_experts, int max_rows,
            float* Y, int ldy, cudaStream_t s);

        // P6e grouped spike. NG experts x K tokens. xs/yd = NG*K rows of E.
        // rep[0..6] = upload, xcvt, gemm_gu, swiglu, gemm_dn, d2h, total (ms).
        bool spike_moe_grouped(int gu_ty, int dn_ty, int64_t E, int64_t FE,
            const uint8_t* qg, const uint8_t* qu, const uint8_t* qd,
            int NG, int K, const float* xs, float* yd, double* rep);

        // Release the grouped driver's grow-only device pool (~151 MB).
        void moe_grouped_free();

        // P6e grouped driver: one layer. See the .cu for the layout contract.
        bool moe_grouped_layer(int gu_ty, int dn_ty, int64_t E, int64_t FE,
            const uint8_t* gbase, const uint8_t* ubase, const uint8_t* dbase,
            int64_t gstride, int64_t ustride, int64_t dstride,
            const int32_t* experts, int n_experts, const int32_t* cstart,
            const float* cur, int T, const int32_t* tok, int64_t ncr,
            float* part_out,
            const uint64_t* rowmap = nullptr, const float* sw = nullptr,
            int64_t NU = 0, float* acc_io = nullptr);

        // §23 row 1.2: prefill MoE through the ported strata::prefill::mmq (llama.cpp
        // MMQ). EXACT moe_grouped_layer contract; replaces it when supported+enabled.
        bool moe_mmq_supported(int gu_ty, int dn_ty, int64_t E, int64_t FE);
        bool moe_mmq_reserve(int64_t E, int64_t FE);   // Context/pool + streams, PRE-PIN
        void moe_mmq_free();
        bool moe_mmq_layer(int gu_ty, int dn_ty, int64_t E, int64_t FE,
            const uint8_t* gbase, const uint8_t* ubase, const uint8_t* dbase,
            int64_t gstride, int64_t ustride, int64_t dstride,
            const int32_t* experts, int n_experts, const int32_t* cstart,
            const uint64_t* resb,
            const float* cur, int T, const int32_t* tok, int64_t ncr,
            float* part_out,
            const uint64_t* rowmap = nullptr, const float* sw = nullptr,
            int64_t NU = 0, float* acc_io = nullptr);

        uint64_t moe_grp_bytes();
        uint64_t moe_grp_experts();
        void     moe_grp_reset();

        bool moe_gl_reserve(size_t bytes);

        void native_site_report(const char* tag);

        // P6a/P9d QSA pool scoring. Scores only; the caller sorts.
        // rep[0..3] = upload, kernel, d2h, total (ms).
        bool spike_qsa_score(const float* q, const float* pooled,
            int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            float* s_out, double* rep);
        // T-batched: pooled uploaded once, T*n_vis threads. s_out = T*n_vis.
        bool spike_qsa_score_T(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            float* s_out, double* rep);
        // Production T-batched scoring, per-query visibility masked on device.
        bool qsa_score_T(const float* q, const float* pooled,
            int T, int64_t n_vis, uint32_t n_head, uint32_t dim, float scale,
            int64_t pos_start, uint32_t kpool, float* s_out);
        void qsa_score_free();
        // Pre-pin reserve of the score/top-k/pick scratch for the worst prefill
        // shape (T x nv scores, T x top_pool picks). Run BEFORE ws_mark_pinned:
        // post-pin growth is refused by design (row 1.2, 2026-12-28).
        bool qsa_reserve(int T, int64_t nv_max, uint32_t n_head, uint32_t dim,
            uint32_t top_pool);

        bool fa2_prefill_q8(const float* q, const uint8_t* K8, const uint8_t* V8,
            int row_bytes, const uint8_t* mk, int T, int n_kv, int Hq, int Hkv,
            int DH, int64_t pos_start, float kqsc, float* ao_out);

        // P6f FA2 prefill, production. Fail-closed: false -> caller keeps CPU.
        bool fa2_prefill(const float* q, const float* K, const float* V,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
            int64_t pos_start, float kqsc, float* ao_out);
        void fa2_free();

        // P6f FA2 prefill spike. DH must be 256, Hq == Hkv*12.
        // rep[0..3] = upload, kernel, d2h, total (ms).
        bool spike_fa2(const float* q, const float* K, const float* V,
            const uint8_t* mk, int T, int n_kv, int Hq, int Hkv, int DH,
            int64_t pos_start, float kqsc, float* ao_out, double* rep);

        // GDN preprocessing: conv_silu, l2_norm, beta_gate, gate, out_norm
        bool native_gdn_l2_norm(float* d_rows, int rows, float eps, float scale_after);
        bool native_gdn_beta_gate(float* d_beta, int count);
        bool native_gdn_gate(const float* d_alpha, const float* d_dt, const float* d_ssm_a,
            float* d_gate, int count);
        bool native_gdn_out_norm(const float* d_input, const float* d_z, const float* d_gamma,
            float* d_output, int heads, float eps);

    } // namespace cuda
} // namespace fnx