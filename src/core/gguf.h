#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <cstdint>
#include <windows.h>

namespace fnx {

    enum class GgufValType : uint32_t {
        U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6,
        Bool = 7, String = 8, Array = 9, U64 = 10, I64 = 11, F64 = 12
    };

    struct GgufValue {
        GgufValType type{};
        uint64_t u = 0;
        double d = 0;
        std::string s;
        GgufValType elem_type{};
        std::vector<GgufValue> arr;
        std::string to_string(size_t max_items = 8) const;
    };

    struct TensorInfo {
        std::string name;
        uint32_t n_dims = 0;
        uint64_t ne[4] = { 1, 1, 1, 1 };
        uint32_t type = 0;
        uint64_t offset = 0;   // relative to data section
        uint64_t nbytes = 0;
        uint64_t n_elem() const { return ne[0] * ne[1] * ne[2] * ne[3]; }
    };

    struct QuantTypeDesc {
        const char* name;
        uint32_t block;
        uint32_t bytes;
        double bpw;
    };

    const QuantTypeDesc* quant_desc(uint32_t id);
    const char* quant_name(uint32_t id);
    void gguf_register_type(uint32_t id, const char* name);

    class GgufFile {
    public:
        bool open(const std::string& path, std::string& err);
        void close();
        ~GgufFile() { close(); }

        void refresh_tensor_sizes();

        uint32_t version() const { return version_; }
        uint64_t file_size() const { return size_; }
        uint64_t data_offset() const { return data_off_; }
        const std::string& path() const { return path_; }

        const std::vector<std::pair<std::string, GgufValue>>& kv() const { return kv_; }
        const GgufValue* find(const std::string& key) const;
        uint64_t get_u(const std::string& key, uint64_t def = 0) const;
        double   get_f(const std::string& key, double def = 0) const;
        std::string get_s(const std::string& key, const std::string& def = "") const;

        const std::vector<TensorInfo>& tensors() const { return tensors_; }
        const uint8_t* tensor_data(const TensorInfo& t) const { return data_ + t.offset; }
        const uint8_t* data() const { return data_; }

    private:
        std::string path_;
        HANDLE hfile_ = INVALID_HANDLE_VALUE;
        HANDLE hmap_ = nullptr;
        const uint8_t* base_ = nullptr;
        uint64_t size_ = 0;
        uint64_t data_off_ = 0;
        uint32_t version_ = 0;
        std::vector<std::pair<std::string, GgufValue>> kv_;
        std::unordered_map<std::string, size_t> kv_idx_;
        std::vector<TensorInfo> tensors_;
        const uint8_t* data_ = nullptr;
    };

    struct Allocation {
        std::unordered_map<std::string, std::string> type_of;
        std::unordered_map<std::string, uint64_t> histogram;
        bool load(const std::string& path, std::string& err);
    };

    std::string sha256_file(const std::string& path, uint64_t limit_bytes, std::string& err);

} // namespace fnx