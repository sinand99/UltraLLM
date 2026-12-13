#include "model_spec.h"
#include "log.h"
#include "expert_arena.h"
#include "../cuda/host_pin.cuh"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>

#include <cstdio>
#include <cstring>
#include <algorithm>
#include <thread>
#include <atomic>
#include <mutex>
#include <list>
#include <chrono>
#include <cstdlib>

namespace fnx {

    // ---------------- ggml type tables ----------------
    const char* spec_type_name(uint32_t t) {
        switch (t) {
        case 0: return "F32";     case 1: return "F16";
        case 2: return "Q4_0";    case 3: return "Q4_1";
        case 6: return "Q5_0";    case 7: return "Q5_1";
        case 8: return "Q8_0";    case 9: return "Q8_1";
        case 10:return "Q2_K";    case 11:return "Q3_K";
        case 12:return "Q4_K";    case 13:return "Q5_K";
        case 14:return "Q6_K";    case 15:return "Q8_K";
        case 16:return "IQ2_XXS"; case 17:return "IQ2_XS";
        case 18:return "IQ3_XXS"; case 19:return "IQ1_S";
        case 20:return "IQ4_NL";  case 21:return "IQ3_S";
        case 22:return "IQ2_S";   case 23:return "IQ4_XS";
        case 24:return "I8";      case 25:return "I16";
        case 26:return "I32";     case 27:return "I64";
        case 28:return "F64";     case 29:return "IQ1_M";
        case 30:return "BF16";    case 34:return "TQ1_0";
        case 35:return "TQ2_0";   case 39:return "MXFP4";
        case 40:return "NVFP4";   case 41:return "Q1_0";
        case 42:return "Q2_0";    case 43:return "F8_E4M3";
        default: return "UNKNOWN";
        }
    }

    int64_t spec_block_size(uint32_t t) {
        switch (t) {
        case 0: case 1: case 24: case 25: case 26:
        case 27: case 28: case 30: case 43: return 1;
        case 2: case 3: case 6: case 7: case 8:
        case 9: case 20: case 39:           return 32;
        case 40: case 42:                   return 64;
        case 41:                            return 128;
        default:                            return 256;
        }
    }

    int64_t spec_type_bytes(uint32_t t) {
        switch (t) {
        case 0: return 4;   case 1: return 2;   case 30:return 2;
        case 2: return 18;  case 3: return 20;  case 6: return 22;
        case 7: return 24;  case 8: return 34;  case 9: return 36;
        case 10:return 84;  case 11:return 110; case 12:return 144;
        case 13:return 176; case 14:return 210; case 15:return 292;
        case 16:return 66;  case 17:return 74;  case 18:return 98;
        case 19:return 50;  case 20:return 18;  case 21:return 110;
        case 22:return 82;  case 23:return 136; case 24:return 1;
        case 25:return 2;   case 26:return 4;   case 27:return 8;
        case 28:return 8;   case 29:return 56;  case 34:return 54;
        case 35:return 66;  case 39:return 17;  case 40:return 36;
        case 41:return 18;  case 42:return 18;  case 43:return 1;
        default: return 0;
        }
    }

    uint64_t spec_row_bytes(uint32_t t, int64_t ne0) {
        const int64_t bs = spec_block_size(t);
        const int64_t tb = spec_type_bytes(t);
        if (bs <= 0 || tb <= 0 || ne0 <= 0) return 0;
        if (ne0 % bs != 0) return 0;
        return (uint64_t)(ne0 / bs) * (uint64_t)tb;
    }

    // ---------------- bounded cursor over mapped bytes ----------------
    namespace {

        struct Cur {
            const uint8_t* p = nullptr;
            const uint8_t* end = nullptr;
            bool ok = true;

            bool need(size_t n) {
                if (!ok) return false;
                if ((size_t)(end - p) < n) { ok = false; return false; }
                return true;
            }
            uint8_t  u8() { if (!need(1)) return 0; return *p++; }
            uint16_t u16() { if (!need(2)) return 0; uint16_t v; memcpy(&v, p, 2); p += 2; return v; }
            uint32_t u32() { if (!need(4)) return 0; uint32_t v; memcpy(&v, p, 4); p += 4; return v; }
            uint64_t u64() { if (!need(8)) return 0; uint64_t v; memcpy(&v, p, 8); p += 8; return v; }
            int8_t   i8() { return (int8_t)u8(); }
            int16_t  i16() { return (int16_t)u16(); }
            int32_t  i32() { return (int32_t)u32(); }
            int64_t  i64() { return (int64_t)u64(); }
            float    f32() { if (!need(4)) return 0.f; float v; memcpy(&v, p, 4); p += 4; return v; }
            double   f64() { if (!need(8)) return 0.0; double v; memcpy(&v, p, 8); p += 8; return v; }

            std::string str() {
                uint64_t n = u64();
                if (!ok || n > (1ull << 32) || !need((size_t)n)) { ok = false; return std::string(); }
                std::string s((const char*)p, (size_t)n);
                p += n;
                return s;
            }
            void skip(uint64_t n) { if (!need((size_t)n)) return; p += n; }

            uint64_t uint_of(uint32_t t) {
                switch (t) {
                case 0: return u8();
                case 1: return (uint64_t)(int64_t)i8();
                case 2: return u16();
                case 3: return (uint64_t)(int64_t)i16();
                case 4: return u32();
                case 5: return (uint64_t)(int64_t)i32();
                case 10:return u64();
                case 11:return (uint64_t)i64();
                default: ok = false; return 0;
                }
            }
            double real_of(uint32_t t) {
                if (t == 6)  return (double)f32();
                if (t == 12) return f64();
                return (double)uint_of(t);
            }

            void skip_array(uint32_t et, uint64_t n) {
                if (et == 8) { for (uint64_t i = 0; i < n && ok; ++i) { uint64_t L = u64(); skip(L); } return; }
                if (et == 9) { for (uint64_t i = 0; i < n && ok; ++i) { uint32_t e2 = u32(); uint64_t c2 = u64(); skip_array(e2, c2); } return; }
                int sz = 0;
                switch (et) {
                case 0: case 1: case 7: sz = 1; break;
                case 2: case 3:         sz = 2; break;
                case 4: case 5: case 6: sz = 4; break;
                case 10:case 11:case 12:sz = 8; break;
                default: ok = false; return;
                }
                skip(n * (uint64_t)sz);
            }
            void skip_value(uint32_t t) {
                if (t == 8) { uint64_t L = u64(); skip(L); return; }
                if (t == 9) { uint32_t et = u32(); uint64_t n = u64(); skip_array(et, n); return; }
                int sz = 0;
                switch (t) {
                case 0: case 1: case 7: sz = 1; break;
                case 2: case 3:         sz = 2; break;
                case 4: case 5: case 6: sz = 4; break;
                case 10:case 11:case 12:sz = 8; break;
                default: ok = false; return;
                }
                skip((uint64_t)sz);
            }
            std::vector<int32_t> arr_i32() {
                uint32_t et = u32(); uint64_t n = u64();
                std::vector<int32_t> v;
                if (!ok || n > (1ull << 24)) { ok = false; return v; }
                v.reserve((size_t)n);
                for (uint64_t i = 0; i < n && ok; ++i) v.push_back((int32_t)uint_of(et));
                return v;
            }
            std::vector<uint64_t> arr_u64() {
                uint32_t et = u32(); uint64_t n = u64();
                std::vector<uint64_t> v;
                if (!ok || n > (1ull << 24)) { ok = false; return v; }
                v.reserve((size_t)n);
                for (uint64_t i = 0; i < n && ok; ++i) v.push_back(uint_of(et));
                return v;
            }
        };

    } // anonymous namespace

    // ---------------- mapping ----------------
    static bool map_file(ModelSpec::Shard& s, std::string& err) {
        HANDLE hf = CreateFileA(s.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hf == INVALID_HANDLE_VALUE) { err = "CreateFile failed: " + s.path; return false; }
        LARGE_INTEGER sz;
        if (!GetFileSizeEx(hf, &sz)) { CloseHandle(hf); err = "GetFileSizeEx failed: " + s.path; return false; }
        s.file_size = (uint64_t)sz.QuadPart;
        HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hm) { CloseHandle(hf); err = "CreateFileMapping failed: " + s.path; return false; }
        void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
        if (!view) { CloseHandle(hm); CloseHandle(hf); err = "MapViewOfFile failed: " + s.path; return false; }
        s.hfile = hf; s.hmap = hm; s.base = (const uint8_t*)view;
        return true;
    }

    void ModelSpec::close() {
        ple_store_close();
        for (auto& s : shards) {
            if (s.base)  UnmapViewOfFile(s.base);
            if (s.hmap)  CloseHandle(s.hmap);
            if (s.hfile) CloseHandle(s.hfile);
            s.base = nullptr; s.hmap = nullptr; s.hfile = nullptr;
        }
        shards.clear();
        tensors.clear();
        index.clear();
        kv_keys_seen.clear();
    }

    // ---------------- load ----------------
    bool ModelSpec::load(const std::vector<std::string>& paths, std::string& err) {
        close();
        if (paths.empty()) { err = "no shard paths given"; return false; }

        shards.resize(paths.size());
        for (size_t i = 0; i < paths.size(); ++i) {
            shards[i].path = paths[i];
            if (!map_file(shards[i], err)) { close(); return false; }
        }

        for (size_t si = 0; si < shards.size(); ++si) {
            Shard& s = shards[si];
            Cur c; c.p = s.base; c.end = s.base + s.file_size;

            char magic[4];
            if (!c.need(4)) { err = "file too small: " + s.path; close(); return false; }
            memcpy(magic, c.p, 4); c.p += 4;
            if (memcmp(magic, "GGUF", 4) != 0) { err = "bad magic: " + s.path; close(); return false; }

            uint32_t version = c.u32();
            uint64_t n_tensors = c.u64();
            uint64_t n_kv = c.u64();
            if (!c.ok || version < 2 || version > 3) { err = "unsupported gguf version"; close(); return false; }

            LOGI("spec: shard %zu  v%u  tensors=%llu  kv=%llu  (%.2f GiB)",
                si, version, (unsigned long long)n_tensors, (unsigned long long)n_kv,
                (double)s.file_size / (1024.0 * 1024.0 * 1024.0));

            // ---- KV ----
            for (uint64_t k = 0; k < n_kv; ++k) {
                std::string key = c.str();
                uint32_t vt = c.u32();
                if (!c.ok) { err = "KV parse overrun in " + s.path; close(); return false; }
                kv_keys_seen.push_back(key);

                const std::string P = "qwen4exp.";
                if (key == "general.architecture")                hp.architecture = c.str();
                else if (key == "general.file_type")                   hp.file_type = (uint32_t)c.uint_of(vt);
                else if (key == "general.quantization_version")        hp.quant_version = (uint32_t)c.uint_of(vt);
                else if (key == "general.alignment")                   s.alignment = (uint32_t)c.uint_of(vt);
                else if (key == "split.no")                            s.split_no = (int)c.uint_of(vt);
                else if (key == P + "block_count")                       hp.n_layers = (uint32_t)c.uint_of(vt);
                else if (key == P + "context_length")                    hp.n_ctx_train = (uint32_t)c.uint_of(vt);
                else if (key == P + "embedding_length")                  hp.n_embd = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.head_count")              hp.n_head = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.head_count_kv")           hp.n_head_kv = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.key_length")              hp.head_dim = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.value_length")            hp.v_head_dim = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.layer_norm_rms_epsilon")  hp.rms_eps = (float)c.real_of(vt);
                else if (key == P + "rope.freq_base")                    hp.rope_base = (float)c.real_of(vt);
                else if (key == P + "rope.dimension_count")              hp.rope_dims = (uint32_t)c.uint_of(vt);
                else if (key == P + "rope.dimension_sections") {
                    std::vector<int32_t> v = c.arr_i32();
                    for (size_t j = 0; j < 4 && j < v.size(); ++j) hp.rope_sections[j] = v[j];
                }
                else if (key == P + "full_attention_interval")           hp.full_attn_interval = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.compress_ratios")         hp.compress_ratios = c.arr_i32();
                else if (key == P + "expert_count")                      hp.n_expert = (uint32_t)c.uint_of(vt);
                else if (key == P + "expert_used_count")                 hp.n_expert_used = (uint32_t)c.uint_of(vt);
                else if (key == P + "expert_feed_forward_length")        hp.n_ff_exp = (uint32_t)c.uint_of(vt);
                else if (key == P + "expert_shared_feed_forward_length") hp.n_ff_shexp = (uint32_t)c.uint_of(vt);
                else if (key == P + "ssm.conv_kernel")                   hp.ssm_conv = (uint32_t)c.uint_of(vt);
                else if (key == P + "ssm.state_size")                    hp.ssm_state = (uint32_t)c.uint_of(vt);
                else if (key == P + "ssm.group_count")                   hp.ssm_groups = (uint32_t)c.uint_of(vt);
                else if (key == P + "ssm.time_step_rank")                hp.ssm_dt_rank = (uint32_t)c.uint_of(vt);
                else if (key == P + "ssm.inner_size")                    hp.ssm_inner = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.indexer.head_count")      hp.idx_heads = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.indexer.key_length")      hp.idx_head_dim = (uint32_t)c.uint_of(vt);
                else if (key == P + "attention.indexer.top_k")           hp.idx_top_k = (uint32_t)c.uint_of(vt);
                else if (key == P + "hyper_connection.count")            hp.hc_count = (uint32_t)c.uint_of(vt);
                else if (key == P + "hyper_connection.low_rank")         hp.hc_low_rank = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.layers")                        hp.ple_layers = c.arr_i32();
                else if (key == P + "ple.ngram_size")                    hp.ple_ngram = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.heads_per_ngram")               hp.ple_heads_per_ngram = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.conv_kernel")                   hp.ple_conv = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.eos_token_id")                  hp.ple_eos = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.image_token_id")                hp.ple_image_token = (uint32_t)c.uint_of(vt);
                else if (key == P + "embedding_length_per_layer_input")  hp.n_embd_ple = (uint32_t)c.uint_of(vt);
                else if (key == P + "ple.layer_multipliers")             hp.ple_mult = c.arr_u64();
                else if (key == P + "ple.head_offsets")                  hp.ple_offsets = c.arr_u64();
                else if (key == P + "ple.head_vocab_sizes")              hp.ple_vocab = c.arr_u64();
                else if (key == "tokenizer.ggml.bos_token_id")         hp.bos_id = (int32_t)c.uint_of(vt);
                else if (key == "tokenizer.ggml.eos_token_id")         hp.eos_id = (int32_t)c.uint_of(vt);
                else if (key == "tokenizer.ggml.padding_token_id")     hp.pad_id = (int32_t)c.uint_of(vt);
                else if (key == "tokenizer.ggml.add_bos_token")        hp.add_bos = (c.u8() != 0);
                else                                                   c.skip_value(vt);

                if (!c.ok) { err = "KV value parse failed at key '" + key + "'"; close(); return false; }
            }
            if (s.alignment == 0) s.alignment = 32;

            // ---- tensor info ----
            s.n_tensors = 0;
            for (uint64_t i = 0; i < n_tensors; ++i) {
                Tensor t;
                t.name = c.str();
                t.n_dims = c.u32();
                if (!c.ok || t.n_dims == 0 || t.n_dims > 4) {
                    err = "bad tensor n_dims in " + s.path;
                    close(); return false;
                }
                t.nelem = 1;
                for (uint32_t d = 0; d < t.n_dims; ++d) {
                    t.ne[d] = (int64_t)c.u64();
                    t.nelem *= t.ne[d];
                }
                t.type = c.u32();
                t.offset = c.u64();
                if (!c.ok) { err = "tensor-info overrun in " + s.path; close(); return false; }

                t.nrows = 1;
                for (uint32_t d = 1; d < t.n_dims; ++d) t.nrows *= t.ne[d];
                t.row_bytes = spec_row_bytes(t.type, t.ne[0]);
                if (t.row_bytes == 0) {
                    err = "unsupported type " + std::string(spec_type_name(t.type)) + " for " + t.name;
                    close(); return false;
                }
                t.nbytes = t.row_bytes * (uint64_t)t.nrows;
                t.shard = (int)si;
                tensors.push_back(std::move(t));
                ++s.n_tensors;
            }

            uint64_t here = (uint64_t)(c.p - s.base);
            s.data_off = ((here + s.alignment - 1) / s.alignment) * s.alignment;
            LOGI("spec: shard %zu data_off=%llu (align %u)", si,
                (unsigned long long)s.data_off, s.alignment);
        }

        // ---- resolve pointers + build index ----
        for (size_t i = 0; i < tensors.size(); ++i) {
            Tensor& t = tensors[i];
            const Shard& s = shards[(size_t)t.shard];
            if (s.data_off + t.offset + t.nbytes > s.file_size) {
                err = "tensor out of bounds: " + t.name;
                close(); return false;
            }
            t.data = s.base + s.data_off + t.offset;
            index[t.name] = (int)i;
        }

        // ---- derived quantities ----
        if (const Tensor* te = find("token_embd.weight"))           hp.n_vocab = (uint32_t)te->ne[1];
        if (const Tensor* pl = find("per_layer_token_embd.weight")) hp.ple_table_rows = (uint64_t)pl->ne[1];

        // llama.cpp: ple_n_heads = (ngram_size - 1) * heads_per_ngram
        if (hp.ple_ngram >= 1 && hp.ple_heads_per_ngram > 0)
            hp.ple_n_heads = (hp.ple_ngram - 1) * hp.ple_heads_per_ngram;
        else
            hp.ple_n_heads = 0;

        // P6a: QSA k-pool geometry. Transcribed from the reference loader, which
         // throws on a mixed ratio, a ratio of 1, or one that does not divide the
         // budget. Verified against this GGUF: ratios are 4 at L=3,7,...,47 and
         // 0 elsewhere, top_k=2048 -> 512 pools -> 2048 cells + <=3 tail.
        hp.idx_kpool = 0;
        for (int32_t r : hp.compress_ratios) {
            if (r <= 0) continue;
            if (hp.idx_kpool != 0 && (uint32_t)r != hp.idx_kpool) {
                err = "QSA layers must share one compress ratio"; close(); return false;
            }
            hp.idx_kpool = (uint32_t)r;
        }
        if (hp.idx_kpool == 1 ||
            (hp.idx_kpool > 0 && hp.idx_top_k % hp.idx_kpool != 0)) {
            err = "QSA needs a compress ratio above 1 that divides indexer.top_k";
            close(); return false;
        }
        if (hp.idx_kpool > 0) {
            LOGI("spec: QSA kpool=%u top_k=%u cells -> %u pools, dense-exact to %u tokens",
                hp.idx_kpool, hp.idx_top_k, hp.idx_top_pool(),
                hp.idx_top_pool() * hp.idx_kpool + hp.idx_kpool - 1);
        }
        LOGI("spec: %zu tensors indexed across %zu shards, %.2f GiB weights",
            tensors.size(), shards.size(),
            (double)total_weight_bytes() / (1024.0 * 1024.0 * 1024.0));
        LOGI("spec: derived ple_n_heads=%u  ple_width=%u (n_embd=%u)",
            hp.ple_n_heads, hp.ple_width(), hp.n_embd);
        return true;
    }

    // ---------------- lookup ----------------
    const ModelSpec::Tensor* ModelSpec::find(const std::string& name) const {
        auto it = index.find(name);
        if (it == index.end()) return nullptr;
        return &tensors[(size_t)it->second];
    }

    const ModelSpec::Tensor* ModelSpec::blk(uint32_t L, const std::string& suffix) const {
        char buf[32];
        snprintf(buf, sizeof buf, "blk.%u.", L);
        return find(std::string(buf) + suffix);
    }

    const uint8_t* ModelSpec::row(const Tensor& t, int64_t i1, int64_t i2) const {
        if (t.pinned_ptr) { // EXPERT ARENA
            // Experts are 3D: [cols, rows, experts]. s is the expert index.
            return t.pinned_ptr + ((size_t)i2 * t.ne[1] + i1) * t.row_bytes;
        }
        if (!t.data) return nullptr;
        if (i1 < 0 || i1 >= t.ne[1]) return nullptr;
        if (t.n_dims >= 3) { if (i2 < 0 || i2 >= t.ne[2]) return nullptr; }
        else if (i2 != 0) return nullptr;
        const uint64_t r = (uint64_t)i2 * (uint64_t)t.ne[1] + (uint64_t)i1;
        return t.data + r * t.row_bytes;
    }

    uint64_t ModelSpec::total_weight_bytes() const {
        uint64_t n = 0;
        for (const auto& t : tensors) n += t.nbytes;
        return n;
    }
    uint64_t ModelSpec::total_mapped_bytes() const {
        uint64_t n = 0;
        for (const auto& s : shards) n += s.file_size;
        return n;
    }

    // ---------------- validation ----------------
    bool ModelSpec::validate(std::vector<std::string>& problems,
        std::vector<std::string>& notes) const {
        problems.clear(); notes.clear();

        auto req = [&](const std::string& name, int64_t a, int64_t b = -1, int64_t c = -1) {
            const Tensor* t = find(name);
            if (!t) { problems.push_back("MISSING  " + name); return; }
            bool bad = (t->ne[0] != a);
            if (b >= 0 && t->ne[1] != b) bad = true;
            if (c >= 0 && t->ne[2] != c) bad = true;
            if (bad) {
                char buf[256];
                snprintf(buf, sizeof buf, "SHAPE    %s  got [%lld,%lld,%lld] want [%lld,%lld,%lld]",
                    name.c_str(),
                    (long long)t->ne[0], (long long)t->ne[1], (long long)t->ne[2],
                    (long long)a, (long long)b, (long long)c);
                problems.push_back(buf);
            }
            };

        auto need_hp = [&](const char* nm, uint32_t v) {
            if (v == 0) problems.push_back(std::string("HP ZERO  ") + nm);
            };
        need_hp("block_count", hp.n_layers);
        need_hp("embedding_length", hp.n_embd);
        need_hp("head_count", hp.n_head);
        need_hp("head_count_kv", hp.n_head_kv);
        need_hp("key_length", hp.head_dim);
        need_hp("value_length", hp.v_head_dim);
        need_hp("expert_count", hp.n_expert);
        need_hp("expert_used_count", hp.n_expert_used);
        need_hp("expert_ff_len", hp.n_ff_exp);
        need_hp("expert_shared_ff", hp.n_ff_shexp);
        need_hp("ssm.conv_kernel", hp.ssm_conv);
        need_hp("ssm.state_size", hp.ssm_state);
        need_hp("ssm.group_count", hp.ssm_groups);
        need_hp("ssm.time_step_rank", hp.ssm_dt_rank);
        need_hp("ssm.inner_size", hp.ssm_inner);
        need_hp("hc.count", hp.hc_count);
        need_hp("hc.low_rank", hp.hc_low_rank);
        need_hp("indexer.head_count", hp.idx_heads);
        need_hp("indexer.key_length", hp.idx_head_dim);
        need_hp("indexer.top_k", hp.idx_top_k);
        need_hp("rope.dimension_count", hp.rope_dims);
        if (hp.rms_eps <= 0.f)   problems.push_back("HP ZERO  rms_epsilon");
        if (hp.rope_base <= 0.f) problems.push_back("HP ZERO  rope.freq_base");
        if (hp.n_vocab == 0)     problems.push_back("HP ZERO  n_vocab (token_embd missing?)");
        if (hp.architecture != "qwen4exp")
            notes.push_back("architecture is '" + hp.architecture + "', expected 'qwen4exp'");

        if (hp.compress_ratios.size() != hp.n_layers)
            problems.push_back("compress_ratios length != block_count");

        // ---- PLE consistency ----
        const bool has_ple = !hp.ple_layers.empty();
        if (has_ple) {
            need_hp("ple.ngram_size", hp.ple_ngram);
            need_hp("ple.heads_per_ngram", hp.ple_heads_per_ngram);
            need_hp("ple.conv_kernel", hp.ple_conv);
            need_hp("ple_n_heads (derived)", hp.ple_n_heads);
            need_hp("embedding_length_per_layer_input", hp.n_embd_ple);
            if (hp.ple_ngram < 2)
                problems.push_back("ple.ngram_size must be >= 2");
            if (hp.ple_n_heads != hp.ple_vocab.size())
                problems.push_back("ple_n_heads (" + std::to_string(hp.ple_n_heads) +
                    ") != head_vocab_sizes length (" +
                    std::to_string(hp.ple_vocab.size()) + ")");
            if (hp.ple_offsets.size() != hp.ple_vocab.size())
                problems.push_back("ple head_offsets / head_vocab_sizes length mismatch");
            if (hp.ple_mult.size() < hp.ple_ngram)
                problems.push_back("ple.layer_multipliers shorter than ngram_size");
            if (hp.ple_width() != hp.n_embd)
                problems.push_back("ple_width (" + std::to_string(hp.ple_width()) +
                    ") != n_embd (" + std::to_string(hp.n_embd) + ")");
            for (int32_t L : hp.ple_layers) {
                if (L < 0 || (uint32_t)L >= hp.n_layers)
                    problems.push_back("PLE layer out of range: " + std::to_string(L));
                else if (hp.is_full_attn((uint32_t)L))
                    problems.push_back("PLE layer " + std::to_string(L) + " is not a GDN layer");
            }
        }
        notes.push_back("ple head count = " + std::to_string(hp.ple_n_heads));

        const int64_t E = hp.n_embd;
        const int64_t HC = hp.hc_width();
        const int64_t LR = hp.hc_low_rank;
        const int64_t NX = hp.n_expert;
        const int64_t FE = hp.n_ff_exp;
        const int64_t FS = hp.n_ff_shexp;

        req("token_embd.weight", E, hp.n_vocab);
        req("output.weight", E, hp.n_vocab);
        req("output_hc_norm.weight", HC);
        req("output_hc_down.weight", HC, LR);
        req("output_hc_up.weight", LR, HC);
        if (has_ple)
            req("per_layer_token_embd.weight", hp.n_embd_ple, (int64_t)hp.ple_table_rows);

        if (!hp.ple_offsets.empty() && !hp.ple_vocab.empty()) {
            uint64_t expect = hp.ple_offsets.back() + hp.ple_vocab.back();
            if (expect != hp.ple_table_rows) {
                char buf[192];
                snprintf(buf, sizeof buf,
                    "PLE table rows: tensor=%llu  offsets+vocab=%llu  delta=%lld (converter padding)",
                    (unsigned long long)hp.ple_table_rows,
                    (unsigned long long)expect,
                    (long long)((int64_t)hp.ple_table_rows - (int64_t)expect));
                notes.push_back(buf);
            }
            uint64_t run = 0;
            for (size_t i = 0; i < hp.ple_vocab.size(); ++i) {
                if (hp.ple_offsets[i] != run) {
                    problems.push_back("PLE head_offsets not cumulative at head " + std::to_string(i));
                    break;
                }
                run += hp.ple_vocab[i];
            }
        }

        uint32_t n_full = 0, n_gdn = 0, n_ple = 0;
        for (uint32_t L = 0; L < hp.n_layers; ++L) {
            const bool full = hp.is_full_attn(L);
            if (full) ++n_full; else ++n_gdn;
            const std::string B = "blk." + std::to_string(L) + ".";

            req(B + "ffn_gate_inp.weight", E, NX);
            req(B + "ffn_gate_inp_shexp.weight", E);
            req(B + "ffn_gate_exps.weight", E, FE, NX);
            req(B + "ffn_up_exps.weight", E, FE, NX);
            req(B + "ffn_down_exps.weight", FE, E, NX);
            req(B + "ffn_gate_shexp.weight", E, FS);
            req(B + "ffn_up_shexp.weight", E, FS);
            req(B + "ffn_down_shexp.weight", FS, E);

            req(B + "hc_attn_norm.weight", HC);
            req(B + "hc_attn_down.weight", HC, LR);
            req(B + "hc_attn_up.weight", LR, HC);
            req(B + "hc_attn_inject.weight", HC, hp.hc_count);
            req(B + "hc_ffn_norm.weight", HC);
            req(B + "hc_ffn_down.weight", HC, LR);
            req(B + "hc_ffn_up.weight", LR, HC);
            req(B + "hc_ffn_inject.weight", HC, hp.hc_count);

            if (full) {
                req(B + "attn_q.weight", E, 2LL * hp.qsa_q_dim());
                req(B + "attn_k.weight", E, hp.n_head_kv * hp.head_dim);
                req(B + "attn_v.weight", E, hp.n_head_kv * hp.v_head_dim);
                req(B + "attn_output.weight", hp.qsa_q_dim(), E);
                req(B + "attn_q_norm.weight", hp.head_dim);
                req(B + "attn_k_norm.weight", hp.head_dim);
                req(B + "indexer.q_proj.weight", E, hp.idx_heads * hp.idx_head_dim);
                req(B + "indexer.k_proj.weight", E, hp.idx_head_dim);
                req(B + "indexer.q_norm.weight", hp.idx_head_dim);
                req(B + "indexer.k_norm.weight", hp.idx_head_dim);
            }
            else {
                req(B + "attn_qkv.weight", E, hp.gdn_qkv());
                req(B + "attn_gate.weight", E, hp.ssm_inner);
                req(B + "ssm_conv1d.weight", hp.ssm_conv, hp.gdn_qkv());
                req(B + "ssm_dt.bias", hp.ssm_dt_rank);
                req(B + "ssm_a", hp.ssm_dt_rank);
                req(B + "ssm_alpha.weight", E, hp.ssm_dt_rank);
                req(B + "ssm_beta.weight", E, hp.ssm_dt_rank);
                req(B + "ssm_norm.weight", hp.ssm_state);
                req(B + "ssm_out.weight", hp.ssm_inner, E);
            }

            if (hp.has_ple(L)) {
                ++n_ple;
                req(B + "ple_conv1d.weight", hp.ple_conv, HC);
                req(B + "ple_key.weight", E, HC);
                req(B + "ple_value.weight", E, E);
                req(B + "ple_norm_conv.weight", HC);
                req(B + "ple_norm_key.weight", HC);
                req(B + "ple_norm_query.weight", HC);
            }
        }

        char buf[256];
        snprintf(buf, sizeof buf, "layers: %u total, %u full-attention (QSA), %u GDN, %u with PLE",
            hp.n_layers, n_full, n_gdn, n_ple);
        notes.push_back(buf);

        snprintf(buf, sizeof buf, "derived: hc_width=%u  gdn q/k/v=%u/%u/%u (qkv=%u)  qsa q=%u kv=%u",
            hp.hc_width(), hp.gdn_q_dim(), hp.gdn_k_dim(), hp.gdn_v_dim(),
            hp.gdn_qkv(), hp.qsa_q_dim(), hp.qsa_kv_dim());
        notes.push_back(buf);

        static const char* known[] = {
            "attn_gate.weight","attn_qkv.weight","attn_q.weight","attn_k.weight","attn_v.weight",
            "attn_output.weight","attn_q_norm.weight","attn_k_norm.weight",
            "indexer.q_proj.weight","indexer.k_proj.weight","indexer.q_norm.weight","indexer.k_norm.weight",
            "ssm_a","ssm_alpha.weight","ssm_beta.weight","ssm_conv1d.weight","ssm_dt.bias",
            "ssm_norm.weight","ssm_out.weight",
            "ffn_gate_inp.weight","ffn_gate_inp_shexp.weight","ffn_gate_exps.weight",
            "ffn_up_exps.weight","ffn_down_exps.weight","ffn_gate_shexp.weight",
            "ffn_up_shexp.weight","ffn_down_shexp.weight",
            "hc_attn_norm.weight","hc_attn_down.weight","hc_attn_up.weight","hc_attn_inject.weight",
            "hc_ffn_norm.weight","hc_ffn_down.weight","hc_ffn_up.weight","hc_ffn_inject.weight",
            "ple_conv1d.weight","ple_key.weight","ple_value.weight",
            "ple_norm_conv.weight","ple_norm_key.weight","ple_norm_query.weight"
        };
        int unknown = 0;
        for (const auto& t : tensors) {
            if (t.name.compare(0, 4, "blk.") != 0) continue;
            size_t dot = t.name.find('.', 4);
            if (dot == std::string::npos) { ++unknown; continue; }
            std::string sfx = t.name.substr(dot + 1);
            bool hit = false;
            for (const char* k : known) if (sfx == k) { hit = true; break; }
            if (!hit) { ++unknown; notes.push_back("UNSCHEMA tensor: " + t.name); }
        }
        if (unknown == 0) notes.push_back("all block tensors covered by schema");

        return problems.empty();
    }

    // ---------------- expert arena load: parallel sequential read ----------------
    namespace {

        struct ArenaJob {
            uint8_t* dst = nullptr;
            int      shard = -1;
            uint64_t offset = 0;   // absolute file offset
            uint64_t bytes = 0;
            int      tensor_index = -1;
        };

        static int arena_read_threads() {
            static int v = -1;
            if (v < 0) {
                v = 4;                                  // NVMe wants queue depth
                if (const char* e = getenv("FNX_ARENA_THREADS")) {
                    const int n = atoi(e);
                    if (n >= 1 && n <= 16) v = n;
                }
            }
            return v;
        }

        // Strata reads the expert arena UNBUFFERED ("0 of 16 probe reads from
        // the file cache"). Ours used SEQUENTIAL_SCAN, pulling all 50 GB through
        // the system cache while the destination is page-locked. Opt-in A/B.
        static bool arena_unbuffered_wanted() {
            static int v = -1;
            if (v < 0) {
                const char* e = getenv("FNX_ARENA_UNBUFFERED");
                v = (e && *e) ? atoi(e) : 0;
            }
            return v != 0;
        }

        // One handle per (thread, shard). OVERLAPPED carries an explicit offset, so
        // threads never share a file pointer. SEQUENTIAL_SCAN enables read-ahead
        // inside each thread's contiguous range. We never touch the mmap for experts,
        // so those pages stay out of the standby list entirely.
        struct ArenaReader {
            const std::vector<ModelSpec::Shard>* shards = nullptr;
            std::vector<HANDLE> h;
            // NO_BUFFERING needs a sector-aligned buffer; arena offsets and
            // thread split points are arbitrary, so read the enclosing aligned
            // span here and copy out the requested slice.
            uint8_t* bounce = nullptr;
            size_t   bounce_n = 0;
            static const uint64_t SEC = 4096;   // covers 512e and 4Kn

            void init(const std::vector<ModelSpec::Shard>* s) {
                shards = s;
                h.assign(s->size(), INVALID_HANDLE_VALUE);
            }
            ~ArenaReader() {
                for (HANDLE x : h) if (x != INVALID_HANDLE_VALUE) CloseHandle(x);
                if (bounce) { VirtualFree(bounce, 0, MEM_RELEASE); bounce = nullptr; }
            }

            bool read(int shard, uint64_t off, void* dst, uint64_t bytes) {
                HANDLE& f = h[(size_t)shard];
                const bool nb = arena_unbuffered_wanted();
                if (f == INVALID_HANDLE_VALUE) {
                    f = CreateFileA((*shards)[(size_t)shard].path.c_str(),
                        GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                        nb ? FILE_FLAG_NO_BUFFERING
                        : (FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN),
                        nullptr);
                    if (f == INVALID_HANDLE_VALUE) return false;
                }
                const uint64_t CHUNK = 16ULL * 1024 * 1024;
                if (nb && !bounce) {
                    bounce_n = (size_t)CHUNK + 2 * (size_t)SEC;
                    bounce = (uint8_t*)VirtualAlloc(nullptr, bounce_n,
                        MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                    if (!bounce) return false;   // VirtualAlloc is page-aligned
                }
                uint8_t* p = (uint8_t*)dst;
                uint64_t done = 0;
                while (done < bytes) {
                    uint64_t want = bytes - done;
                    if (want > CHUNK) want = CHUNK;
                    const uint64_t pos = off + done;
                    DWORD got = 0;
                    if (!nb) {
                        OVERLAPPED ov{};
                        ov.Offset = (DWORD)(pos & 0xFFFFFFFFULL);
                        ov.OffsetHigh = (DWORD)((pos >> 32) & 0xFFFFFFFFULL);
                        if (!ReadFile(f, p + done, (DWORD)want, &got, &ov) || got == 0)
                            return false;
                        done += got;
                        continue;
                    }
                    const uint64_t apos = pos & ~(SEC - 1);
                    const uint64_t head = pos - apos;
                    const uint64_t span = ((head + want + SEC - 1) / SEC) * SEC;
                    OVERLAPPED ov{};
                    ov.Offset = (DWORD)(apos & 0xFFFFFFFFULL);
                    ov.OffsetHigh = (DWORD)((apos >> 32) & 0xFFFFFFFFULL);
                    // Short read is legal at EOF; only the requested slice must land.
                    if (!ReadFile(f, bounce, (DWORD)span, &got, &ov) ||
                        (uint64_t)got < head + want)
                        return false;
                    memcpy(p + done, bounce + head, (size_t)want);
                    done += want;
                }
                return true;
            }
        };

    } // anonymous namespace

    bool ModelSpec::pin_experts(ExpertArena& arena, std::string& err) {
        // Phase 1 (main thread): reserve arena space, build the job list.
        std::vector<ArenaJob> jobs;
        uint64_t total = 0;
        for (size_t i = 0; i < tensors.size(); ++i) {
            Tensor& t = tensors[i];
            if (t.n_dims < 3) continue;
            if (t.name.find("ffn_gate_exps.weight") == std::string::npos &&
                t.name.find("ffn_up_exps.weight") == std::string::npos &&
                t.name.find("ffn_down_exps.weight") == std::string::npos) continue;
            if (t.shard < 0 || (size_t)t.shard >= shards.size()) {
                err = "bad shard index for " + t.name; return false;
            }
            const uint64_t bytes =
                (uint64_t)t.ne[2] * (uint64_t)t.ne[1] * t.row_bytes;
            uint8_t* dst = arena.alloc((size_t)bytes);
            if (!dst) { err = "ExpertArena out of space at " + t.name; return false; }

            ArenaJob j;
            j.dst = dst;
            j.shard = t.shard;
            j.offset = shards[(size_t)t.shard].data_off + t.offset;
            j.bytes = bytes;
            j.tensor_index = (int)i;
            jobs.push_back(j);
            total += bytes;
        }
        if (jobs.empty()) { LOGI("spec: no expert tensors to pin"); return true; }

        // Phase 2: split the byte stream evenly across readers.
        std::vector<uint64_t> pref(jobs.size() + 1, 0);
        for (size_t i = 0; i < jobs.size(); ++i) pref[i + 1] = pref[i] + jobs[i].bytes;

        const int nt = arena_read_threads();
        std::atomic<bool> bad{ false };
        std::mutex em;
        std::string first_err;
        auto fail = [&](const std::string& m) {
            bool expected = false;
            if (bad.compare_exchange_strong(expected, true)) {
                std::lock_guard<std::mutex> g(em);
                first_err = m;
            }
            };

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        th.reserve((size_t)nt);
        for (int tid = 0; tid < nt; ++tid) {
            th.emplace_back([&, tid] {
                ArenaReader rd;
                rd.init(&shards);
                const uint64_t lo = (total * (uint64_t)tid) / (uint64_t)nt;
                const uint64_t hi = (total * (uint64_t)(tid + 1)) / (uint64_t)nt;
                if (lo >= hi) return;
                for (size_t i = 0; i < jobs.size() && !bad.load(); ++i) {
                    const uint64_t a = pref[i], b = pref[i + 1];
                    if (b <= lo || a >= hi) continue;
                    // WDDM materialises the GPU mapping as pages are FIRST
                    // touched. This is the only unprobed operation between the
                    // healthy post-register state and the dead post-write one.
                    // One thread, every 16 jobs, so the curve is readable.
                    if (tid == 0 && (i % 2) == 0 &&
                        getenv("FNX_WRITE_PROBE") != nullptr) {
                        char tag[96];
                        snprintf(tag, sizeof tag, "write job %zu/%zu (%.1f GB)",
                            i, jobs.size(), (double)a / 1e9);
                        cuda::probe_state(tag);
                        cuda::probe_vram_segments(tag);
                    }
                    const uint64_t s = (lo > a ? lo : a);
                    const uint64_t e = (hi < b ? hi : b);
                    const uint64_t skip = s - a, len = e - s;
                    if (!rd.read(jobs[i].shard, jobs[i].offset + skip,
                        jobs[i].dst + skip, len)) {
                        fail("ReadFile failed for " +
                            tensors[(size_t)jobs[i].tensor_index].name);
                        return;
                    }
                }
                });
        }
        for (auto& t : th) t.join();
        cuda::probe_state("arena write complete (all readers joined)");
        if (bad.load()) { err = first_err; return false; }

        for (const auto& j : jobs) tensors[(size_t)j.tensor_index].pinned_ptr = j.dst;
        arena_ptr = &arena;

        // Name the giants. Shard 1 holds ONE tensor of 50.66 GiB that is not
        // among the 144 arena-backed experts, so its view stays mapped for the
        // whole run. Identify it before deciding whether it can be released.
        for (size_t i = 0; i < tensors.size(); ++i) {
            const Tensor& t = tensors[i];
            if (t.nbytes < (1ull << 30)) continue;
            LOGI("spec: giant[%zu] shard=%d %.2f GiB pinned=%s %s",
                i, t.shard, (double)t.nbytes / 1073741824.0,
                t.pinned_ptr ? "yes" : "NO", t.name.c_str());
        }

        // Release any shard whose EVERY tensor now reads from the arena.
        // row() prefers pinned_ptr (model_spec.cpp:414, model_spec.h:32), so
        // such a view is dead address space. runtime.cpp:544 does exactly this
        // before its own pinning phase; this path held 101.71 GiB of views live
        // through registration. Self-verifying: a shard with even one unpinned
        // tensor is KEPT, so no pointer can dangle.
        for (size_t si = 0; si < shards.size(); ++si) {
            if (!shards[si].base) continue;
            size_t n = 0; bool all_pinned = true;
            for (const auto& t : tensors) {
                if (t.shard < 0 || (size_t)t.shard != si) continue;
                ++n;
                if (!t.pinned_ptr) { all_pinned = false; break; }
            }
            if (!n || !all_pinned) continue;
            const double gb = (double)shards[si].file_size / 1e9;
            UnmapViewOfFile(shards[si].base);
            if (shards[si].hmap)  CloseHandle(shards[si].hmap);
            if (shards[si].hfile) CloseHandle(shards[si].hfile);
            shards[si].base = nullptr;
            shards[si].hmap = nullptr;
            shards[si].hfile = nullptr;
            LOGI("spec: shard %zu released (%.2f GB, %zu tensors all arena-backed)",
                si, gb, n);
        }

        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        LOGI("spec: pinned %zu expert tensors (%.2f GB) in %.1f s (%.2f GB/s, %d readers)",
            jobs.size(), (double)total / 1e9, ms / 1000.0,
            (double)total / 1e9 / (ms / 1000.0), nt);
        return true;
    }

    // ---------------- release views across registration ----------------
    // MEASURED: shard 1 is ONE tensor, per_layer_token_embd.weight, 50.66 GiB
    // (the PLE table, read 16 rows/token). Shard 0 is another 51.05 GiB, fully
    // in RAM. Both stay mapped for the whole run, so the process occupies
    // ~150 GiB of address space while cudaHostRegister runs -- and every
    // registration needs a GPU alias range in that same space (Strata guards
    // this on HIP: pinned.cu claim_alias, #3431). Release both across
    // registration, restore from the still-open handles: the remap is lazy and
    // costs no I/O. t.data is recomputed because it points into the view.
    bool ModelSpec::finalize_arena(ExpertArena& arena) {
        // FIRST observation after pin_experts wrote 50 GB into the registered
        // arena, before any unmap. The previous "after unmapping" probe was
        // already downstream of the write, which is what it actually caught.
        cuda::probe_state("after pin_experts wrote the arena, before any unmap");
        std::vector<const uint8_t*> old(shards.size(), nullptr);
        for (size_t si = 0; si < shards.size(); ++si) {
            old[si] = shards[si].base;
            if (!shards[si].base) continue;
            if (!UnmapViewOfFile(shards[si].base)) {
                LOGE("spec: unmap shard %zu failed (err=%lu)", si, GetLastError());
                return false;
            }
            shards[si].base = nullptr;
        }
        LOGI("spec: %zu views released across registration", shards.size());
        cuda::probe_state("after unmapping both shard views");

        arena.finalize();
        {
            // Is the error already latched by registration itself? If this says
            // "out of memory", no amount of pre-allocation in the engine helps --
            // the pin consumed the budget and the driver is already in error.
            cuda::probe_state("immediately after arena.finalize (POST-pin)");
            {
                // Is the pin REAL? Pinned reads ~25 GB/s, pageable ~10-15.
                // 256 MiB from the arena base, and from the tail, so a partial
                // pin cannot masquerade as a whole one.
                const size_t P = 256ull << 20;
                uint8_t* b = arena.base();
                const size_t u = arena.used();
                if (b && u >= 2 * P) {
                    const double g0 = cuda::h2d_bandwidth(b, P, 4);
                    const double g1 = cuda::h2d_bandwidth(b + u - P, P, 4);
                    LOGI("arena pin: H2D from arena base %.2f GB/s, tail %.2f GB/s "
                        "(pinned ~25, pageable ~10-15)", g0, g1);
                }
            }
            LOGI("spec: CUDA error state after registration: %s",
                cuda::last_error_string());
            cuda::probe_state("after clearing the latched error");
        }

        bool ok = true;
        for (size_t si = 0; si < shards.size(); ++si) {
            if (!old[si]) continue;
            void* v = shards[si].hmap
                ? MapViewOfFile(shards[si].hmap, FILE_MAP_READ, 0, 0, 0) : nullptr;
            if (!v) {
                LOGE("spec: REMAP shard %zu FAILED (err=%lu)", si, GetLastError());
                ok = false;
                continue;
            }
            shards[si].base = (const uint8_t*)v;
        }
        for (auto& t : tensors) {
            if (t.shard < 0 || (size_t)t.shard >= shards.size()) continue;
            const Shard& s = shards[(size_t)t.shard];
            if (s.base) t.data = s.base + s.data_off + t.offset;
        }
        LOGI("spec: views restored (%s)", ok ? "all" : "FAILED");
        return ok;
    }

    // ---------------- page-lock a capped arena prefix ----------------
    // ORDER IS THE FIX. pin_experts() runs before any CUDA work; locking 50 GB
    // there starved WDDM and the dense upload fell back to CPU fp32
    // (2026-11-21 22:45: resident=0.00 GB, fallback=33816, 6.5 s/token).
    // This runs from moe_cache_build(), i.e. after the 641 dense tensors are
    // resident, and locks a bounded prefix in page-aligned chunks.
    //
    // Chunks are 64 MiB and the arena base is page-aligned (VirtualAlloc), so
    // every registered range is page-aligned by construction. The registered
    // region is a CONTIGUOUS prefix, so any sub-range inside it is fully pinned
    // -- a future per-expert DMA can never straddle a pinned/unpinned boundary
    // as long as it stays below registered_bytes().
    //
    // LIMITATION: pin_experts allocates in tensor order, so a 6 GiB prefix covers
    // roughly the first five layers. Routing-ranked placement is a later step.
    void ModelSpec::register_pinned_arena() {
        static bool done = false;
        if (done) return;
        done = true;

        if (!arena_ptr) return;
        const size_t used = arena_ptr->used();
        if (used == 0) return;

        double gib = 6.0;
        if (const char* e = getenv("FNX_ARENA_PIN_GIB")) {
            const double v = atof(e);
            if (v >= 0.0 && v <= 64.0) gib = v;
        }
        if (gib <= 0.0) { LOGI("arena pin: disabled (FNX_ARENA_PIN_GIB=0)"); return; }

        // Headroom. ullTotalPageFile is the COMMIT LIMIT (RAM + pagefile),
        // ullAvailPageFile is commit headroom. Every WDDM cudaMalloc is charged
        // against it, so refuse to pin into a tight commit budget.
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) {
            const double commit_free = (double)ms.ullAvailPageFile / 1e9;
            const double phys_free = (double)ms.ullAvailPhys / 1e9;
            LOGI("arena pin: commit headroom %.2f GB, physical available %.2f GB",
                commit_free, phys_free);
            if (commit_free < 2.0 || phys_free < 4.0) {
                LOGW("arena pin: SKIPPED, headroom too low (need commit>=2, phys>=4)");
                return;
            }
            // leave physical room for later WDDM allocations
            const double cap = phys_free - 2.0;
            if (gib > cap) {
                LOGI("arena pin: budget %.2f -> %.2f GiB (physical headroom cap)", gib, cap);
                gib = cap;
            }
        }

        size_t budget = (size_t)(gib * 1024.0 * 1024.0 * 1024.0);
        if (budget > used) budget = used;

        const size_t CHUNK = 64ull * 1024 * 1024;   // page-aligned by construction
        uint8_t* base = arena_ptr->base();
        size_t off = 0;
        int chunks = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (off + CHUNK <= budget) {
            if (!cuda::host_register(base + off, CHUNK)) {
                LOGW("arena pin: chunk %d failed at %.2f GiB, stopping",
                    chunks, (double)off / 1e9);
                break;
            }
            off += CHUNK;
            ++chunks;
        }
        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        m_pinned_bytes = off;

        if (off == 0) { LOGW("arena pin: nothing registered"); return; }
        LOGI("arena pin: %.2f GiB in %d chunks, %.1f s (%.2f GiB/s)",
            (double)off / 1e9, chunks, sec, (double)off / 1e9 / (sec > 0 ? sec : 1));

        // The decisive measurement for the PCIe tier: pinned vs pageable H2D.
        // 64 MiB device buffer, allocated and FREED here so the expert-cache
        // slab is sized afterwards with the same free VRAM it sees today.
        const size_t PROBE = 64ull * 1024 * 1024;
        if (off >= PROBE && used >= 2 * PROBE) {
            const double gp = cuda::h2d_bandwidth(base, PROBE, 8);
            const double gu = cuda::h2d_bandwidth(base + used - PROBE, PROBE, 8);
            LOGI("arena pin: H2D pinned %.2f GB/s | pageable %.2f GB/s | ratio %.2fx",
                gp, gu, (gu > 0.0 ? gp / gu : 0.0));
        }
    }

    // ---------------- P6b probe: head reload cost (measurement only) --------
    // P6b is DEFERRED. Strata's prefill head alias only engages with MTP and we
    // have no drafter; our large activation scratch is host-side (Act), so there
    // is no device buffer to overlay. This measures the one number that decides
    // whether head aliasing is viable on this card at all: the H2D rate for
    // output.weight (521,472,000 B) from a PAGE-LOCKED source.
    //
    // Recipe copied from build_hot_arena(), VERIFIED on this box:
    // VirtualAlloc(PAGE_READWRITE) -> memcpy -> ONE host_register range.
    // map_file() maps shards PAGE_READONLY, so registering the mapping directly
    // is untested here; a private writable copy sidesteps that question.
    //
    // Freed before returning: no permanent cost, no behaviour change.
    static void probe_head_reload(const ModelSpec& m) {
        if (!getenv("FNX_HEAD_RELOAD_PROBE")) return;
        const ModelSpec::Tensor* t = m.find("output.weight");
        if (!t || t->n_dims != 2) { LOGW("head probe: output.weight missing or !2D"); return; }
        const uint8_t* src = m.row(*t, 0, 0);
        const size_t bytes = (size_t)t->nbytes;
        if (!src || bytes == 0) { LOGW("head probe: no source"); return; }

        SYSTEM_INFO si; GetSystemInfo(&si);
        const size_t pg = (size_t)si.dwPageSize;
        const size_t rounded = ((bytes + pg - 1) / pg) * pg;

        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) {
            const double avail = (double)ms.ullAvailPhys / 1e9;
            if (avail < (double)rounded / 1e9 + 2.0) {
                LOGW("head probe: SKIPPED, availPhys %.2f GB < %.2f + 2.0 reserve",
                    avail, (double)rounded / 1e9);
                return;
            }
        }

        const auto t0 = std::chrono::steady_clock::now();
        void* p = VirtualAlloc(nullptr, rounded, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) { LOGW("head probe: VirtualAlloc %.2f GB failed", (double)rounded / 1e9); return; }
        memcpy(p, src, bytes);
        const double copy_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();

        // 64 MiB temp device buffer, allocated and freed inside h2d_bandwidth.
        // output.weight is not yet resident here, so free VRAM is ~0.82 GB;
        // a 521 MB temp would be tight. The rate is size-insensitive on this
        // box: hot arena 2 MB x32 = 25.58, main arena 64 MB x8 = 26.30 GB/s.
        const size_t PROBE = 64ull * 1024 * 1024;
        const bool locked = cuda::host_register(p, rounded);
        const double lock_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count() - copy_s;
        if (!locked) LOGW("head probe: host_register FAILED -> measuring PAGEABLE");

        const double gp = cuda::h2d_bandwidth(p, PROBE, 8);
        const double reload_ms = gp > 0.0 ? (double)bytes / (gp * 1e9) * 1e3 : 0.0;
        LOGI("head probe: %.1f MB, copy %.2f s, lock %.2f s (%s), H2D %.2f GB/s",
            (double)bytes / 1e6, copy_s, lock_s, locked ? "pinned" : "pageable", gp);
        LOGI("head probe: DERIVED reload %.1f ms for %.1f MB (gate <40) -> %s",
            reload_ms, (double)bytes / 1e6,
            (locked && gp > 0.0 && reload_ms < 40.0) ? "VIABLE" : "NOT VIABLE");

        if (locked) cuda::host_unregister(p);
        VirtualFree(p, 0, MEM_RELEASE);
    }

    // ---------------- hot-miss arena: ranked, page-locked ----------------
    // The main arena is tensor-ordered, so pinning a prefix of it covers only
    // the first few layers. This copies the highest-routed NON-resident experts
    // into a small contiguous buffer and locks that instead, so the PCIe tier
    // can reach them. Runs after moe_cache_build, which has both the routing
    // profile and the resident set.
    bool ModelSpec::build_hot_arena(const std::vector<uint32_t>& miss_route) {
        static bool done = false;
        if (done) return m_hot_base != nullptr;
        done = true;

        const uint32_t NL = hp.n_layers;
        const int32_t  NX = (int32_t)hp.n_expert;
        if (NL == 0 || NX <= 0) return false;
        if (miss_route.size() != (size_t)NL * (size_t)NX) return false;

        // 2.5 GiB = 2.68 GB. MEASURED 2026-11-28 Sweep B (f pinned at 0.30,
        // apps closed, redirected): 2.0 / 2.5 / 3.0 / 3.5 GiB gave medians of
        // ~63-64 ms/step with NO ordering by size. The 12 ms spread in the
        // means was entirely pool-wake outliers, and those were ANTI-correlated
        // with free RAM (2.0 GiB had the most free RAM and the most stalls),
        // so they are not attributable to arena size.
        //
        // At f=0.30 the split asks for 30% of misses and 2.5 GiB already
        // covers 47.5% of non-resident routes, so the extra coverage of a
        // larger arena is never used -- f caps it first. 2.5 frees 1.07 GB
        // versus 3.5 at no measured cost, and makes the size deterministic
        // down to availPhys 5.18 GB instead of 6.26 GB.
        // 2.0 GiB = 2.15 GB. Sweep B measured 2.0/2.5/3.0/3.5 GiB as
        // performance-neutral at f=0.30 (medians all ~63-64 ms; the spread in
        // the means was pool-wake outliers, anti-correlated with free RAM).
        // 40.1% route coverage at 2.0 GiB still exceeds the 30% the split asks
        // for, so the ceiling binds before coverage does. Choosing the smallest
        // neutral size returns 0.53 GB vs 2.5 and 1.61 GB vs 3.5, and makes the
        // arena size deterministic down to availPhys 4.15 GB.
        double gib = 2.0;
        if (const char* e = getenv("FNX_HOT_GIB")) {
            const double v = atof(e);
            if (v >= 0.0 && v <= 16.0) gib = v;
        }
        if (gib <= 0.0) { LOGI("hot arena: disabled (FNX_HOT_GIB=0)"); return false; }

        size_t budget = (size_t)(gib * 1073741824.0);
        // 2.5, not 2.0: ~0.5 GB is consumed between arena build and decode steady
        // state (build avail 7.25 -> pin 3.76 -> decode 3.00, measured). With the
        // elastic ceiling, reserve 2.0 would land decode at ~1.5 GB -- the trim
        // zone where ws fell 4.3 GB and faults rose 30-60x. 2.5 lands at ~2.0 GB.
        double reserve_gib = 2.5;
        if (const char* e = getenv("FNX_HOT_RESERVE_GIB")) {
            const double v = atof(e);
            if (v >= 0.5 && v <= 8.0) reserve_gib = v;
        }
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof ms;
        if (GlobalMemoryStatusEx(&ms)) {
            const double avail = (double)ms.ullAvailPhys;
            const double cap = avail - reserve_gib * 1e9;
            LOGI("hot arena: physical available %.2f GB, reserve %.2f GB, cap %.2f GB",
                avail / 1e9, reserve_gib, (cap > 0 ? cap : 0) / 1e9);
            if (cap < 0.5e9) { LOGW("hot arena: SKIPPED, physical headroom too low"); return false; }
            // FNX_HOT_GIB is a CEILING, clamped down by cap. Downward elasticity
            // was always present (0.54 GB taken when cap was 0.57); it never
            // failed for want of 3.5 GiB.
            //
            // Upward elasticity MEASURED AND REJECTED 2026-11-28 (p4d_D/E):
            // filling the whole cap gave 4.43 GB / 2170 experts / 65.3% coverage
            // but dropped decode availPhys 2.86 -> 2.00 GB and cost ~3.5 ms
            // (65.5 -> 69.0 ms wall at fixed overlap). The CPU expert leg slowed
            // from 19.3 to 17.2 GB/s while doing FEWER bytes. ws stayed flat, so
            // this is headroom pressure, not the working-set trim storm.
            // FNX_HOT_ELASTIC=1 opts in on a machine with more free RAM.
            const bool elastic = getenv("FNX_HOT_ELASTIC") != nullptr;
            if (elastic) budget = (size_t)cap;
            else if ((double)budget > cap) budget = (size_t)cap;
        }
        budget &= ~(size_t)(64ull * 1024 * 1024 - 1);   // 64 MiB multiple
        if (budget < 64ull * 1024 * 1024) { LOGW("hot arena: budget too small"); return false; }

        void* p = VirtualAlloc(nullptr, budget, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!p) { LOGW("hot arena: VirtualAlloc %.2f GB failed", (double)budget / 1e9); return false; }
        m_hot_base = (uint8_t*)p;
        m_hot_cap = budget;
        m_hot_used = 0;

        // Per-layer tensor pointers, resolved once.
        struct LT { const Tensor* g = nullptr; const Tensor* u = nullptr; const Tensor* d = nullptr; };
        std::vector<LT> lt(NL);
        for (uint32_t L = 0; L < NL; ++L) {
            const std::string B = "blk." + std::to_string(L) + ".";
            lt[L].g = find(B + "ffn_gate_exps.weight");
            lt[L].u = find(B + "ffn_up_exps.weight");
            lt[L].d = find(B + "ffn_down_exps.weight");
        }

        struct Cand { uint32_t n; uint32_t L; int32_t e; };
        std::vector<Cand> c;
        uint64_t total_routes = 0;
        for (uint32_t L = 0; L < NL; ++L)
            for (int32_t e = 0; e < NX; ++e) {
                const uint32_t n = miss_route[(size_t)L * NX + e];
                if (!n) continue;
                total_routes += n;
                c.push_back(Cand{ n, L, e });
            }
        if (c.empty()) { LOGI("hot arena: no non-resident routes"); return true; }
        std::sort(c.begin(), c.end(), [](const Cand& a, const Cand& b) {
            if (a.n != b.n) return a.n > b.n;
            if (a.L != b.L) return a.L < b.L;
            return a.e < b.e;
            });

        const auto t0 = std::chrono::steady_clock::now();
        uint64_t covered = 0;
        int kept = 0;
        for (const auto& x : c) {
            const LT& t = lt[x.L];
            if (!t.g || !t.u || !t.d) continue;
            if (t.g->n_dims < 3 || t.u->n_dims < 3 || t.d->n_dims < 3) continue;
            const size_t gb = (size_t)t.g->ne[1] * t.g->row_bytes;
            const size_t ub = (size_t)t.u->ne[1] * t.u->row_bytes;
            const size_t db = (size_t)t.d->ne[1] * t.d->row_bytes;
            const size_t need = (gb + ub + db + 255) & ~(size_t)255;
            if (m_hot_used + need > m_hot_cap) continue;   // keep filling: sizes vary
            const uint8_t* sg = row(*t.g, 0, x.e);
            const uint8_t* su = row(*t.u, 0, x.e);
            const uint8_t* sd = row(*t.d, 0, x.e);
            if (!sg || !su || !sd) continue;
            uint8_t* dst = m_hot_base + m_hot_used;
            memcpy(dst, sg, gb);
            memcpy(dst + gb, su, ub);
            memcpy(dst + gb + ub, sd, db);
            HotEntry he;
            he.off = m_hot_used;
            he.gb = (uint32_t)gb; he.ub = (uint32_t)ub; he.db = (uint32_t)db;
            m_hot_index[((uint64_t)x.L << 32) | (uint32_t)x.e] = he;
            m_hot_used += need;
            covered += x.n;
            ++kept;
        }

        // P3b / F13: register the hot arena as ONE region. A streamed expert is
        // copied as one contiguous gate|up|down block; if that block straddles a
        // cudaHostRegister boundary, compute-sanitizer rejects the copy
        // ("Copy is larger than memobj size") and the WDDM driver is only
        // tolerating it by accident. The arena is a few GB, far below the
        // ~34 GB single-range limit that fails on Windows, so one lock is safe
        // and makes every expert copy lie inside a single memobj.
        SYSTEM_INFO si; GetSystemInfo(&si);
        const size_t pg = (size_t)si.dwPageSize;
        const size_t used_pg = ((m_hot_used + pg - 1) / pg) * pg;
        size_t off = 0; int chunks = 0;

        if (used_pg <= m_hot_cap && cuda::host_register(m_hot_base, used_pg)) {
            off = used_pg;          // whole arena locked as one range
            chunks = 1;
        }
        else {
            // Fallback: 64 MiB chunks (only if the single lock is refused).
            LOGW("hot arena: single-region register failed -> 64 MiB chunk fallback");
            const size_t CHUNK = 64ull * 1024 * 1024;
            while (off + CHUNK <= m_hot_used) {
                if (!cuda::host_register(m_hot_base + off, CHUNK)) {
                    LOGW("hot arena: register failed at chunk %d, stopping", chunks);
                    break;
                }
                off += CHUNK; ++chunks;
            }
            if (off < m_hot_used) {
                const size_t tail = ((m_hot_used - off) + pg - 1) & ~(pg - 1);
                if (off + tail <= m_hot_cap &&
                    cuda::host_register(m_hot_base + off, tail)) {
                    off += tail; ++chunks;
                }
                else {
                    LOGW("hot arena: TAIL %.2f MB NOT registered -> pageable",
                        (double)tail / 1e6);
                }
            }
        }
        const double sec = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t0).count();
        LOGI("hot arena: %d experts, %.2f GB used of %.2f GB, %d chunks, %.2f s",
            kept, (double)m_hot_used / 1e9, (double)m_hot_cap / 1e9, chunks, sec);
        LOGI("hot arena: registered %.2f GB of %.2f GB used, pageable tail %.1f MB",
            (double)off / 1e9, (double)m_hot_used / 1e9,
            (double)(m_hot_used > off ? m_hot_used - off : 0) / 1e6);
        LOGI("hot arena: route coverage %.1f%% of non-resident routes (%llu/%llu)",
            total_routes ? 100.0 * (double)covered / (double)total_routes : 0.0,
            (unsigned long long)covered, (unsigned long long)total_routes);
        if (off == 0) { LOGW("hot arena: nothing locked, tier will not be usable"); }
        probe_head_reload(*this);
        return kept > 0;
    }

    const ModelSpec::HotEntry* ModelSpec::hot_find(uint32_t L, int32_t e) const {
        auto it = m_hot_index.find(((uint64_t)L << 32) | (uint32_t)e);
        return it == m_hot_index.end() ? nullptr : &it->second;
    }

    // ---------------- P7a: PLE direct-IO probe ----------------------------
    // FILE_FLAG_NO_BUFFERING requires offset and length to be integer
    // multiples of the volume sector size (MSDN "File Buffering"); buffer
    // addresses should be physical-sector aligned, which VirtualAlloc gives
    // (page-aligned, 4096). A 170-byte row is NOT sector aligned, so the unit
    // of transfer is a SECTOR, and a row may straddle two.
    static DWORD ple_sector(HANDLE h, const char* path) {
        STORAGE_PROPERTY_QUERY q{};
        q.PropertyId = StorageAccessAlignmentProperty;
        q.QueryType = PropertyStandardQuery;
        struct { STORAGE_DESCRIPTOR_HEADER hdr; STORAGE_ACCESS_ALIGNMENT_DESCRIPTOR d; } b{};
        DWORD got = 0;
        if (DeviceIoControl(h, IOCTL_STORAGE_QUERY_PROPERTY, &q, sizeof q,
            &b, sizeof b, &got, nullptr) && b.d.BytesPerPhysicalSector > 0)
            return b.d.BytesPerPhysicalSector;
        char root[MAX_PATH] = { 0 };
        if (path && path[0] && path[1] == ':') {
            root[0] = path[0]; root[1] = ':'; root[2] = '\\'; root[3] = 0;
            DWORD spc = 0, bps = 0, fc = 0, tc = 0;
            if (GetDiskFreeSpaceA(root, &spc, &bps, &fc, &tc) && bps > 0) return bps;
        }
        return 4096;
    }

    bool ple_io_probe(const ModelSpec& m, const std::vector<int32_t>& rows,
        int qd, std::string& err) {
        const ModelSpec::Tensor* pt = m.find("per_layer_token_embd.weight");
        if (!pt) { err = "ple probe: table missing"; return false; }
        if (pt->shard < 0 || (size_t)pt->shard >= m.shards.size()) {
            err = "ple probe: bad shard"; return false;
        }
        const ModelSpec::Shard& s = m.shards[(size_t)pt->shard];
        const uint64_t base = s.data_off + pt->offset;
        const uint64_t rb = pt->row_bytes;
        const uint64_t tbytes = pt->nbytes;
        if (rows.empty() || rb == 0) { err = "ple probe: empty trace"; return false; }
        if (qd < 1) qd = 1;
        if (qd > 64) qd = 64;

        HANDLE h = CreateFileA(s.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "ple probe: CreateFile NO_BUFFERING failed, err " +
                std::to_string((unsigned long)GetLastError());
            return false;
        }
        const DWORD sec = ple_sector(h, s.path.c_str());
        HANDLE iocp = CreateIoCompletionPort(h, nullptr, 0, 0);
        if (!iocp) {
            err = "ple probe: CreateIoCompletionPort failed"; CloseHandle(h); return false;
        }
        // One page-aligned allocation: qd slots of `sec` bytes each.
        const size_t slot = ((size_t)sec + 4095) & ~(size_t)4095;
        uint8_t* buf = (uint8_t*)VirtualAlloc(nullptr, slot * (size_t)qd,
            MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        std::vector<OVERLAPPED> ov((size_t)qd);
        if (!buf) {
            err = "ple probe: VirtualAlloc failed";
            CloseHandle(iocp); CloseHandle(h); return false;
        }
        LOGI("ple probe: sector=%lu B row=%llu B table=%.2f GiB rows=%llu qd=%d trace=%zu",
            (unsigned long)sec, (unsigned long long)rb,
            (double)tbytes / 1073741824.0,
            (unsigned long long)pt->ne[1], qd, rows.size());

        // Build the sector request list: one entry per DISTINCT sector touched,
        // in trace order. A row spanning two sectors contributes both.
        struct Req { uint64_t off; int slot; };
        std::vector<Req> reqs;
        reqs.reserve(rows.size() * 2);
        uint64_t last = UINT64_MAX;
        for (int32_t r : rows) {
            if (r < 0 || (uint64_t)r >= (uint64_t)pt->ne[1]) continue;
            const uint64_t a = base + (uint64_t)r * rb;
            const uint64_t s0 = (a / sec) * sec;
            const uint64_t s1 = ((a + rb - 1) / sec) * sec;
            if (s0 != last) { reqs.push_back(Req{ s0, 0 }); last = s0; }
            if (s1 != s0) { reqs.push_back(Req{ s1, 0 }); last = s1; }
        }
        if (reqs.empty()) {
            err = "ple probe: no valid rows";
            VirtualFree(buf, 0, MEM_RELEASE); CloseHandle(iocp); CloseHandle(h);
            return false;
        }
        const auto t0 = std::chrono::steady_clock::now();
        size_t issued = 0, done = 0;
        uint64_t bytes = 0;
        bool bad = false;
        // A slot (OVERLAPPED + buffer) may be reused ONLY after its own
        // completion is reaped. Recycling by issue index reused slots whose
        // IO was still pending, which is undefined and measured as fully
        // serial: QD1 and QD32 both 106 us/sector.
        std::vector<int> freeslot((size_t)qd);
        for (int i = 0; i < qd; ++i) freeslot[(size_t)i] = i;
        int nfree = qd;
        int max_inflight = 0;
        while (done < reqs.size() && !bad) {
            while (nfree > 0 && issued < reqs.size()) {
                const int k = freeslot[(size_t)--nfree];
                OVERLAPPED& o = ov[(size_t)k];
                memset(&o, 0, sizeof o);
                const uint64_t pos = reqs[issued].off;
                o.Offset = (DWORD)(pos & 0xFFFFFFFFULL);
                o.OffsetHigh = (DWORD)(pos >> 32);
                DWORD got = 0;
                const BOOL ok = ReadFile(h, buf + slot * (size_t)k, sec, &got, &o);
                const DWORD le = GetLastError();
                if (!ok && le != ERROR_IO_PENDING) {
                    err = "ple probe: ReadFile failed at off " + std::to_string(pos) +
                        " err " + std::to_string((unsigned long)le);
                    bad = true; break;
                }
                ++issued;
            }
            if (bad) break;
            const int inflight = qd - nfree;
            if (inflight > max_inflight) max_inflight = inflight;
            if (inflight == 0) break;
            DWORD got = 0; ULONG_PTR key = 0; LPOVERLAPPED po = nullptr;
            if (!GetQueuedCompletionStatus(iocp, &got, &key, &po, INFINITE)) {
                err = "ple probe: GQCS failed err " + std::to_string((unsigned long)GetLastError());
                bad = true; break;
            }
            const int k = (int)(po - &ov[0]);
            if (k < 0 || k >= qd) { err = "ple probe: bad completion slot"; bad = true; break; }
            freeslot[(size_t)nfree++] = k;
            bytes += got;
            ++done;
        }
        LOGI("ple probe: max in-flight %d of %d", max_inflight, qd);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        LOGI("ple probe: %zu sectors, %.2f MB, %.3f ms -> %.2f GB/s, %.1f us/sector",
            reqs.size(), (double)bytes / 1e6, ms,
            ms > 0 ? (double)bytes / (ms * 1e6) : 0.0,
            reqs.empty() ? 0.0 : ms * 1000.0 / (double)reqs.size());
        LOGI("ple probe: amplification %.1fx (%.2f MB read for %.2f MB of rows)",
            rows.empty() ? 0.0 : (double)bytes / ((double)rows.size() * (double)rb),
            (double)bytes / 1e6, (double)rows.size() * (double)rb / 1e6);
        VirtualFree(buf, 0, MEM_RELEASE);
        CloseHandle(iocp);
        CloseHandle(h);
        return !bad;
    }

    // ---------------- P7a: sector-LRU hit rate (no IO) ---------------------
    // Every row access queries the cache for each sector it touches. A row
    // spans 1-2 sectors (170 B row, 512 B sector). Capacity is counted in
    // SECTORS, which is what a real cache would hold.
    bool ple_lru_probe(const ModelSpec& m, const std::vector<int32_t>& rows,
        double cache_gib, std::string& err) {
        const ModelSpec::Tensor* pt = m.find("per_layer_token_embd.weight");
        if (!pt) { err = "ple lru: table missing"; return false; }
        if (pt->shard < 0 || (size_t)pt->shard >= m.shards.size()) {
            err = "ple lru: bad shard"; return false;
        }
        const ModelSpec::Shard& s = m.shards[(size_t)pt->shard];
        const uint64_t base = s.data_off + pt->offset;
        const uint64_t rb = pt->row_bytes;
        if (rows.empty() || rb == 0) { err = "ple lru: empty trace"; return false; }
        const uint64_t sec = 512;                 // measured volume sector
        const size_t cap = (size_t)(cache_gib * 1073741824.0 / (double)sec);
        if (cap < 16) { err = "ple lru: capacity too small"; return false; }

        // LRU: list front = most recent. map sector -> list iterator.
        std::list<uint64_t> lru;
        std::unordered_map<uint64_t, std::list<uint64_t>::iterator> map;
        map.reserve(cap * 2);
        uint64_t acc = 0, hit = 0, evict = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (int32_t r : rows) {
            if (r < 0 || (uint64_t)r >= (uint64_t)pt->ne[1]) continue;
            const uint64_t a = base + (uint64_t)r * rb;
            const uint64_t s0 = (a / sec) * sec;
            const uint64_t s1 = ((a + rb - 1) / sec) * sec;
            for (int j = 0; j < 2; ++j) {
                const uint64_t key = j ? s1 : s0;
                if (j && s1 == s0) break;
                ++acc;
                auto it = map.find(key);
                if (it != map.end()) {
                    ++hit;
                    lru.splice(lru.begin(), lru, it->second);
                    continue;
                }
                if (map.size() >= cap) {
                    const uint64_t old = lru.back();
                    lru.pop_back();
                    map.erase(old);
                    ++evict;
                }
                lru.push_front(key);
                map[key] = lru.begin();
            }
        }
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        const double hr = acc ? (double)hit / (double)acc : 0.0;
        LOGI("ple lru: cap %.2f GiB = %zu sectors | trace %zu rows, %llu sector refs",
            cache_gib, cap, rows.size(), (unsigned long long)acc);
        LOGI("ple lru: hits %llu (%.2f%%), misses %llu, evictions %llu, sim %.1f ms",
            (unsigned long long)hit, 100.0 * hr,
            (unsigned long long)(acc - hit), (unsigned long long)evict, ms);
        LOGI("ple lru: 262K DERIVED %.1f s of IO at 107 us/miss (4.36M refs x %.4f miss)",
            4.36e6 * (1.0 - hr) * 107e-6, 1.0 - hr);
        return true;
    }

    // ---------------- P7a: PLE sector store -------------------------------
    bool ModelSpec::ple_store_open(double gib) const {
        if (ple.ok) return true;
        const Tensor* pt = find("per_layer_token_embd.weight");
        if (!pt || pt->shard < 0 || (size_t)pt->shard >= shards.size()) return false;
        const Shard& s = shards[(size_t)pt->shard];
        ple.base = s.data_off + pt->offset;
        ple.rb = pt->row_bytes;
        ple.nrows = (uint64_t)pt->ne[1];
        if (ple.rb == 0 || ple.nrows == 0) return false;

        HANDLE h = CreateFileA(s.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
            OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            LOGW("ple store: CreateFile NO_BUFFERING failed err %lu",
                (unsigned long)GetLastError());
            return false;
        }
        ple.h = (void*)h;
        ple.sec = (uint32_t)ple_sector(h, s.path.c_str());
        if (ple.sec == 0) ple.sec = 512;
        ple.cap = (size_t)(gib * 1073741824.0 / (double)ple.sec);
        if (ple.cap < 1024) { CloseHandle(h); ple.h = nullptr; return false; }

        ple.pool = (uint8_t*)malloc(ple.cap * (size_t)ple.sec);
        ple.scratch = (uint8_t*)VirtualAlloc(nullptr, 4096,
            MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!ple.pool || !ple.scratch) {
            if (ple.pool) { free(ple.pool); ple.pool = nullptr; }
            if (ple.scratch) { VirtualFree(ple.scratch, 0, MEM_RELEASE); ple.scratch = nullptr; }
            CloseHandle(h); ple.h = nullptr;
            return false;
        }
        ple.free_slot.resize(ple.cap);
        for (size_t i = 0; i < ple.cap; ++i) ple.free_slot[i] = (uint32_t)(ple.cap - 1 - i);
        ple.map.reserve(ple.cap * 2);
        ple.ok = true;
        LOGI("ple store: OPEN %.2f GiB = %zu sectors of %u B, row %llu B, %.2f GiB table",
            gib, ple.cap, (unsigned)ple.sec,
            (unsigned long long)ple.rb, (double)pt->nbytes / 1073741824.0);
        // PARITY GATE: the store must return the SAME bytes as the mmap.
        // 997 rows spread across the whole table; each is a cold sector read.
        {
            std::vector<uint8_t> a((size_t)ple.rb);
            const uint64_t N = 997;
            int bad = 0, n = 0;
            for (uint64_t i = 0; i < N; ++i) {
                const int64_t r = (int64_t)((ple.nrows * i) / N);
                const uint8_t* src = row(*pt, r, 0);
                if (!src) { ++bad; ++n; continue; }
                if (!ple_row_copy(*pt, r, a.data())) { ++bad; ++n; continue; }
                if (memcmp(a.data(), src, (size_t)ple.rb) != 0) ++bad;
                ++n;
            }
            LOGI("ple store: parity %d mismatches over %d sampled rows", bad, n);
            if (bad) {
                LOGW("ple store: PARITY FAILED -> closing, staying on mmap");
                ple_store_close();
                return false;
            }
        }
        return true;
    }

    void ModelSpec::ple_store_close() const {
        if (!ple.ok) return;
        LOGI("ple store: hits %llu misses %llu (%.2f%% hit), evictions %llu",
            (unsigned long long)ple.hits, (unsigned long long)ple.misses,
            (ple.hits + ple.misses) ? 100.0 * (double)ple.hits / (double)(ple.hits + ple.misses) : 0.0,
            (unsigned long long)ple.evicts);
        if (ple.pool) free(ple.pool);
        if (ple.scratch) VirtualFree(ple.scratch, 0, MEM_RELEASE);
        if (ple.h) CloseHandle((HANDLE)ple.h);
        ple = PleStore();
    }

    bool ModelSpec::ple_row_copy(const Tensor& t, int64_t r, uint8_t* dst) const {
        if (!dst || r < 0) return false;
        if (!ple.ok) {
            const uint8_t* src = row(t, r, 0);
            if (!src) return false;
            memcpy(dst, src, (size_t)t.row_bytes);
            return true;
        }
        if ((uint64_t)r >= ple.nrows) return false;
        const uint64_t a = ple.base + (uint64_t)r * ple.rb;
        const uint64_t s0 = (a / ple.sec) * ple.sec;
        const uint64_t s1 = ((a + ple.rb - 1) / ple.sec) * ple.sec;
        uint8_t* got[2] = { nullptr, nullptr };
        const uint64_t keys[2] = { s0, s1 };
        const int n = (s1 == s0) ? 1 : 2;
        for (int j = 0; j < n; ++j) {
            const uint64_t key = keys[j];
            auto it = ple.map.find(key);
            if (it != ple.map.end()) {
                ++ple.hits;
                ple.lru.splice(ple.lru.begin(), ple.lru, it->second.it);
                got[j] = ple.pool + (size_t)it->second.slot * ple.sec;
                continue;
            }
            ++ple.misses;
            if (ple.free_slot.empty()) {
                const uint64_t old = ple.lru.back();
                ple.lru.pop_back();
                auto oi = ple.map.find(old);
                if (oi != ple.map.end()) {
                    ple.free_slot.push_back(oi->second.slot);
                    ple.map.erase(oi);
                }
                ++ple.evicts;
            }
            if (ple.free_slot.empty()) return false;
            const uint32_t slot = ple.free_slot.back();
            ple.free_slot.pop_back();
            LARGE_INTEGER li; li.QuadPart = (LONGLONG)key;
            OVERLAPPED ov{};
            ov.Offset = (DWORD)(li.QuadPart & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)((li.QuadPart >> 32) & 0xFFFFFFFFULL);
            DWORD rd = 0;
            if (!ReadFile((HANDLE)ple.h, ple.scratch, (DWORD)ple.sec, &rd, &ov) ||
                rd != (DWORD)ple.sec) {
                LOGW("ple store: ReadFile failed off %llu err %lu",
                    (unsigned long long)key, (unsigned long)GetLastError());
                ple.free_slot.push_back(slot);
                return false;
            }
            uint8_t* p = ple.pool + (size_t)slot * ple.sec;
            memcpy(p, ple.scratch, (size_t)ple.sec);
            ple.lru.push_front(key);
            ple.map[key] = PleStore::Ent{ ple.lru.begin(), slot };
            got[j] = p;
        }
        const size_t off0 = (size_t)(a - s0);
        const size_t first = (size_t)ple.sec - off0;
        if (n == 1 || first >= ple.rb) {
            memcpy(dst, got[0] + off0, (size_t)ple.rb);
        }
        else {
            memcpy(dst, got[0] + off0, first);
            memcpy(dst + first, got[1], (size_t)ple.rb - first);
        }
        return true;
    }

} // namespace fnx