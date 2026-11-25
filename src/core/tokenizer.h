#pragma once
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace fnx {

    struct Tokenizer {
        std::vector<std::string> id_to_token;
        std::vector<int>         id_to_type;
        std::unordered_map<std::string, int> token_to_id;
        std::unordered_map<std::string, int> merge_rank;

        int  bos_id = -1, eos_id = -1, pad_id = -1;
        bool add_bos = false;
        std::string model_type;
        std::string pre;

        std::vector<int> special_ids;

        bool load_gguf_tokenizer(const std::string& gguf_path, std::string& err);

        std::vector<int> encode(const std::string& text) const;
        std::string      decode(const std::vector<int>& ids) const;

        std::vector<int> bpe_word(const std::string& word) const;
        std::string      byte_encode(const std::string& text) const;

        void vocab_debug() const;
    };

} // namespace fnx