#include "gguf.h"
#include "log.h"
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <sstream>
#include <algorithm>
#include <bcrypt.h>

#pragma comment(lib, "bcrypt.lib")

namespace fnx {

    // name, block size, bytes per block, bits per weight
    static const QuantTypeDesc kTypes[] = {
        { "F32",     1,   4,   32.0 },
        { "F16",     1,   2,   16.0 },
        { "Q4_0",    32,  18,  4.5 },
        { "Q4_1",    32,  20,  5.0 },
        { "Q5_0",    32,  22,  5.5 },
        { "Q5_1",    32,  24,  6.0 },
        { "Q8_0",    32,  34,  8.5 },
        { "Q8_1",    32,  36,  9.0 },
        { "Q2_K",    256, 84,  2.625 },
        { "Q3_K",    256, 110, 3.4375 },
        { "Q4_K",    256, 144, 4.5 },
        { "Q5_K",    256, 176, 5.5 },
        { "Q6_K",    256, 210, 6.5625 },
        { "Q8_K",    256, 292, 9.125 },
        { "IQ2_XXS", 256, 66,  2.0625 },
        { "IQ2_XS",  256, 74,  2.3125 },
        { "IQ3_XXS", 256, 98,  3.0625 },
        { "IQ1_S",   256, 50,  1.5625 },
        { "IQ4_NL",  32,  18,  4.5 },
        { "IQ3_S",   256, 110, 3.4375 },
        { "IQ2_S",   256, 82,  2.5625 },
        { "IQ4_XS",  256, 136, 4.25 },
        { "I8",      1,   1,   8.0 },
        { "I16",     1,   2,   16.0 },
        { "I32",     1,   4,   32.0 },
        { "I64",     1,   8,   64.0 },
        { "F64",     1,   8,   64.0 },
        { "IQ1_M",   256, 56,  1.75 },
        { "BF16",    1,   2,   16.0 },
        { "Q2_0",    64,  18,  2.25 },
        { "TQ1_0",   256, 54,  1.6875 },
        { "TQ2_0",   256, 66,  2.0625 },
        { "MXFP4",   32,  17,  4.25 },
        { "NVFP4",   64,  36,  4.5 },
    };

    // ggml type ids. Q2_0's id varies across ggml revisions; it is inferred by
    // matching tensor-name sets against the RCO allocation file (see fnx_pack).
    static const uint32_t kIdOf[] = {
        0, 1, 2, 3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        16, 17, 18, 19, 20, 21, 22, 23,
        24, 25, 26, 27, 28,
        29, 30,
        0xFFFFFFFFu,          // Q2_0 (unknown until inferred)
        34, 35, 36, 37
    };

    static constexpr size_t kTypeCount = sizeof(kTypes) / sizeof(kTypes[0]);
    static std::unordered_map<uint32_t, uint32_t> g_extra_ids;

    const QuantTypeDesc* quant_desc(uint32_t id) {
        for (size_t i = 0; i < kTypeCount; ++i) {
            if (kIdOf[i] == id) return &kTypes[i];
        }
        auto it = g_extra_ids.find(id);
        if (it != g_extra_ids.end()) return &kTypes[it->second];
        return nullptr;
    }

    const char* quant_name(uint32_t id) {
        static thread_local char buf[32];
        if (const QuantTypeDesc* d = quant_desc(id)) return d->name;
        snprintf(buf, sizeof(buf), "TYPE_%u", id);
        return buf;
    }

    void gguf_register_type(uint32_t id, const char* name) {
        for (size_t i = 0; i < kTypeCount; ++i) {
            if (strcmp(kTypes[i].name, name) == 0) {
                g_extra_ids[id] = static_cast<uint32_t>(i);
                LOGD("gguf: registered type id %u = %s", id, name);
                return;
            }
        }
        LOGW("gguf: cannot register unknown type name '%s'", name);
    }

    std::string GgufValue::to_string(size_t max_items) const {
        std::ostringstream o;
        switch (type) {
        case GgufValType::String:
            o << '"' << (s.size() > 96 ? s.substr(0, 96) + "..." : s) << '"';
            break;
        case GgufValType::F32:
        case GgufValType::F64:
            o << d;
            break;
        case GgufValType::Bool:
            o << (u ? "true" : "false");
            break;
        case GgufValType::I8:
        case GgufValType::I16:
        case GgufValType::I32:
        case GgufValType::I64:
            o << static_cast<int64_t>(u);
            break;
        case GgufValType::Array: {
            o << '[' << arr.size() << "] ";
            if (elem_type == GgufValType::String) { o << "(strings)"; break; }
            o << '{';
            for (size_t i = 0; i < arr.size() && i < max_items; ++i) {
                if (i) o << ',';
                o << arr[i].to_string();
            }
            if (arr.size() > max_items) o << ",...";
            o << '}';
            break;
        }
        default:
            o << u;
            break;
        }
        return o.str();
    }

    struct Reader {
        const uint8_t* p;
        const uint8_t* end;

        void need(uint64_t n) const {
            if (static_cast<uint64_t>(end - p) < n) throw std::runtime_error("gguf: truncated");
        }

        template<class T> T get() {
            need(sizeof(T));
            T v;
            memcpy(&v, p, sizeof(T));
            p += sizeof(T);
            return v;
        }

        std::string str() {
            uint64_t n = get<uint64_t>();
            need(n);
            std::string s(reinterpret_cast<const char*>(p), static_cast<size_t>(n));
            p += n;
            return s;
        }

        GgufValue val(GgufValType t) {
            GgufValue v;
            v.type = t;
            switch (t) {
            case GgufValType::U8:     v.u = get<uint8_t>(); break;
            case GgufValType::I8:     v.u = static_cast<uint64_t>(static_cast<int64_t>(get<int8_t>())); break;
            case GgufValType::U16:    v.u = get<uint16_t>(); break;
            case GgufValType::I16:    v.u = static_cast<uint64_t>(static_cast<int64_t>(get<int16_t>())); break;
            case GgufValType::U32:    v.u = get<uint32_t>(); break;
            case GgufValType::I32:    v.u = static_cast<uint64_t>(static_cast<int64_t>(get<int32_t>())); break;
            case GgufValType::F32:    v.d = get<float>(); break;
            case GgufValType::Bool:   v.u = get<uint8_t>(); break;
            case GgufValType::String: v.s = str(); break;
            case GgufValType::U64:    v.u = get<uint64_t>(); break;
            case GgufValType::I64:    v.u = static_cast<uint64_t>(get<int64_t>()); break;
            case GgufValType::F64:    v.d = get<double>(); break;
            case GgufValType::Array: {
                v.elem_type = static_cast<GgufValType>(get<uint32_t>());
                uint64_t n = get<uint64_t>();
                LOGD("gguf: array of %u x %llu", static_cast<unsigned>(v.elem_type), static_cast<unsigned long long>(n));
                if (n > 50000000ull) throw std::runtime_error("gguf: array too large");
                v.arr.reserve(static_cast<size_t>(n));
                for (uint64_t i = 0; i < n; ++i) v.arr.push_back(val(v.elem_type));
                break;
            }
            default:
                throw std::runtime_error("gguf: bad value type");
            }
            return v;
        }
    };

    bool GgufFile::open(const std::string& path, std::string& err) {
        close();
        path_ = path;

        hfile_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hfile_ == INVALID_HANDLE_VALUE) { err = "CreateFile failed"; return false; }

        LARGE_INTEGER sz;
        GetFileSizeEx(hfile_, &sz);
        size_ = static_cast<uint64_t>(sz.QuadPart);

        hmap_ = CreateFileMappingA(hfile_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!hmap_) { err = "CreateFileMapping failed"; close(); return false; }

        base_ = static_cast<const uint8_t*>(MapViewOfFile(hmap_, FILE_MAP_READ, 0, 0, 0));
        if (!base_) { err = "MapViewOfFile failed"; close(); return false; }

        LOGI("gguf: mapped %s (%.2f GiB)", path.c_str(), size_ / 1073741824.0);

        try {
            Reader r{ base_, base_ + size_ };

            if (r.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic");
            version_ = r.get<uint32_t>();
            if (version_ < 2 || version_ > 3) throw std::runtime_error("gguf: unsupported version");

            uint64_t n_tensors = r.get<uint64_t>();
            uint64_t n_kv = r.get<uint64_t>();
            LOGI("gguf: v%u tensors=%llu kv=%llu", version_,
                static_cast<unsigned long long>(n_tensors), static_cast<unsigned long long>(n_kv));

            Progress prog("gguf metadata", n_kv, 1, "kv");
            for (uint64_t i = 0; i < n_kv; ++i) {
                std::string key = r.str();
                GgufValType t = static_cast<GgufValType>(r.get<uint32_t>());
                GgufValue v = r.val(t);
                kv_idx_[key] = kv_.size();
                kv_.emplace_back(std::move(key), std::move(v));
                if ((i % 16) == 0) prog.update(i + 1);
            }
            prog.finish(n_kv);

            uint64_t align = get_u("general.alignment", 32);
            if (align == 0) align = 32;

            tensors_.resize(static_cast<size_t>(n_tensors));
            for (uint64_t i = 0; i < n_tensors; ++i) {
                TensorInfo& t = tensors_[static_cast<size_t>(i)];
                t.name = r.str();
                t.n_dims = r.get<uint32_t>();
                if (t.n_dims == 0 || t.n_dims > 4) throw std::runtime_error("gguf: bad n_dims for " + t.name);
                for (uint32_t d = 0; d < t.n_dims; ++d) t.ne[d] = r.get<uint64_t>();
                t.type = r.get<uint32_t>();
                t.offset = r.get<uint64_t>();

                const QuantTypeDesc* q = quant_desc(t.type);
                if (q) {
                    if (t.ne[0] % q->block) throw std::runtime_error("gguf: row not divisible by block: " + t.name);
                    t.nbytes = t.n_elem() / q->block * q->bytes;
                }
            }

            uint64_t pos = static_cast<uint64_t>(r.p - base_);
            data_off_ = (pos + align - 1) / align * align;
            if (data_off_ > size_) throw std::runtime_error("gguf: data section beyond EOF");
            data_ = base_ + data_off_;
            LOGI("gguf: data section at %llu (align %llu)",
                static_cast<unsigned long long>(data_off_), static_cast<unsigned long long>(align));

            uint64_t data_bytes = size_ - data_off_;
            for (const auto& t : tensors_) {
                if (t.nbytes && t.offset + t.nbytes > data_bytes)
                    throw std::runtime_error("gguf: tensor beyond EOF: " + t.name);
            }
        }
        catch (const std::exception& e) {
            err = e.what();
            close();
            return false;
        }
        return true;
    }

    void GgufFile::close() {
        if (base_) UnmapViewOfFile(base_);
        if (hmap_) CloseHandle(hmap_);
        if (hfile_ != INVALID_HANDLE_VALUE) CloseHandle(hfile_);
        base_ = nullptr;
        hmap_ = nullptr;
        hfile_ = INVALID_HANDLE_VALUE;
        data_ = nullptr;
        size_ = 0;
        data_off_ = 0;
        version_ = 0;
        kv_.clear();
        kv_idx_.clear();
        tensors_.clear();
    }

    void GgufFile::refresh_tensor_sizes() {
        for (auto& t : tensors_) {
            const QuantTypeDesc* q = quant_desc(t.type);
            if (q && t.ne[0] % q->block == 0)
                t.nbytes = t.n_elem() / q->block * q->bytes;
        }
    }

    const GgufValue* GgufFile::find(const std::string& k) const {
        auto it = kv_idx_.find(k);
        return it == kv_idx_.end() ? nullptr : &kv_[it->second].second;
    }
    uint64_t GgufFile::get_u(const std::string& k, uint64_t def) const {
        const GgufValue* v = find(k);
        return v ? v->u : def;
    }
    double GgufFile::get_f(const std::string& k, double def) const {
        const GgufValue* v = find(k);
        if (!v) return def;
        return (v->type == GgufValType::F32 || v->type == GgufValType::F64) ? v->d : static_cast<double>(v->u);
    }
    std::string GgufFile::get_s(const std::string& k, const std::string& def) const {
        const GgufValue* v = find(k);
        return v ? v->s : def;
    }

    bool Allocation::load(const std::string& path, std::string& err) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open allocation file"; return false; }
        char line[1024];
        while (fgets(line, sizeof(line), f)) {
            if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
            char* colon = strstr(line, ": ");
            if (!colon) continue;
            *colon = 0;
            std::string name = line;
            std::string type = colon + 2;
            while (!type.empty() && (type.back() == '\r' || type.back() == '\n' || type.back() == ' ' || type.back() == '\t'))
                type.pop_back();
            while (!name.empty() && (name.back() == ' ' || name.back() == '\t'))
                name.pop_back();
            if (name.empty() || type.empty()) continue;
            type_of[name] = type;
            histogram[type]++;
        }
        fclose(f);
        LOGI("alloc: %zu tensors, %zu types", type_of.size(), histogram.size());
        return true;
    }

    std::string sha256_file(const std::string& path, uint64_t limit, std::string& err) {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) { err = "open failed"; return ""; }

        LARGE_INTEGER sz;
        GetFileSizeEx(h, &sz);
        uint64_t total = static_cast<uint64_t>(sz.QuadPart);
        if (limit && limit < total) total = limit;

        BCRYPT_ALG_HANDLE alg = nullptr;
        BCRYPT_HASH_HANDLE hash = nullptr;
        UCHAR obj[512];
        UCHAR digest[32];
        DWORD objlen = 0;
        std::string result;
        bool ok = false;

        if (BCryptOpenAlgorithmProvider(&alg, BCRYPT_SHA256_ALGORITHM, nullptr, 0) != 0) {
            err = "BCryptOpenAlgorithmProvider failed"; CloseHandle(h); return "";
        }
        if (BCryptGetProperty(alg, BCRYPT_OBJECT_LENGTH, obj, sizeof(obj), &objlen, 0) != 0 || objlen > sizeof(obj)) {
            err = "BCryptGetProperty failed"; BCryptCloseAlgorithmProvider(alg, 0); CloseHandle(h); return "";
        }
        if (BCryptCreateHash(alg, &hash, obj, objlen, nullptr, 0, 0) != 0) {
            err = "BCryptCreateHash failed"; BCryptCloseAlgorithmProvider(alg, 0); CloseHandle(h); return "";
        }

        {
            const DWORD CH = 8u << 20;
            std::vector<uint8_t> buf(CH);
            Progress prog("sha256", total);
            uint64_t read = 0;
            ok = true;
            while (read < total) {
                DWORD want = static_cast<DWORD>(std::min<uint64_t>(CH, total - read));
                DWORD got = 0;
                if (!ReadFile(h, buf.data(), want, &got, nullptr) || !got) { err = "ReadFile failed"; ok = false; break; }
                if (BCryptHashData(hash, buf.data(), got, 0) != 0) { err = "BCryptHashData failed"; ok = false; break; }
                read += got;
                prog.update(read);
            }
            prog.finish(read);
        }

        if (ok) {
            if (BCryptFinishHash(hash, digest, 32, 0) != 0) {
                err = "BCryptFinishHash failed";
            }
            else {
                char out[65];
                for (int i = 0; i < 32; ++i) snprintf(out + i * 2, 3, "%02x", digest[i]);
                result.assign(out, 64);
            }
        }

        BCryptDestroyHash(hash);
        BCryptCloseAlgorithmProvider(alg, 0);
        CloseHandle(h);
        return result;
    }

} // namespace fnx