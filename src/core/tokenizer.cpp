#include "tokenizer.h"
#include "log.h"
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <unordered_map>
#include <vector>

namespace fnx {

    // ---------- minimal GGUF KV reader (tokenizer section only) ----------
    static uint32_t rd_u32(FILE* f) { uint32_t v = 0; fread(&v, 4, 1, f); return v; }
    static uint64_t rd_u64(FILE* f) { uint64_t v = 0; fread(&v, 8, 1, f); return v; }
    static std::string rd_str(FILE* f) {
        uint64_t len = rd_u64(f);
        std::string s(len, '\0');
        if (len) fread(&s[0], 1, len, f);
        return s;
    }

    static void skip_val(FILE* f, uint32_t t) {
        switch (t) {
        case 0: case 1: case 7: { uint8_t  b; fread(&b, 1, 1, f); break; }
        case 2: case 3: { uint16_t b; fread(&b, 2, 1, f); break; }
        case 4: case 5: case 6: { uint32_t b; fread(&b, 4, 1, f); break; }
        case 8: rd_str(f); break;
        case 9: {
            uint32_t et = rd_u32(f);
            uint64_t c = rd_u64(f);
            for (uint64_t i = 0; i < c; i++) skip_val(f, et);
            break;
        }
        case 10: case 11: case 12: { uint64_t b; fread(&b, 8, 1, f); break; }
        default: break;
        }
    }

    static uint64_t rd_uint_by_type(FILE* f, uint32_t t) {
        switch (t) {
        case 0: { uint8_t  v; fread(&v, 1, 1, f); return v; }
        case 2: { uint16_t v; fread(&v, 2, 1, f); return v; }
        case 4: { uint32_t v; fread(&v, 4, 1, f); return v; }
        case 10: { uint64_t v; fread(&v, 8, 1, f); return v; }
        default: skip_val(f, t); return 0;
        }
    }

    static std::vector<std::string> rd_arr_str(FILE* f) {
        rd_u32(f);
        uint64_t c = rd_u64(f);
        std::vector<std::string> v;
        v.reserve((size_t)c);
        for (uint64_t i = 0; i < c; i++) v.push_back(rd_str(f));
        return v;
    }

    static std::vector<int> rd_arr_i32(FILE* f) {
        rd_u32(f);
        uint64_t c = rd_u64(f);
        std::vector<int> v((size_t)c);
        if (c) fread(v.data(), 4, (size_t)c, f);
        return v;
    }

    bool Tokenizer::load_gguf_tokenizer(const std::string& path, std::string& err) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) { err = "cannot open " + path; return false; }

        char magic[4];
        if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "GGUF", 4) != 0) {
            err = "bad GGUF magic"; fclose(f); return false;
        }
        rd_u32(f);              // version
        rd_u64(f);              // tensor_count
        uint64_t kv_count = rd_u64(f);

        std::vector<std::string> tokens, merges;
        for (uint64_t k = 0; k < kv_count; k++) {
            std::string key = rd_str(f);
            uint32_t vt = rd_u32(f);
            if (key == "tokenizer.ggml.model")            model_type = rd_str(f);
            else if (key == "tokenizer.ggml.pre")              pre = rd_str(f);
            else if (key == "tokenizer.ggml.tokens")           tokens = rd_arr_str(f);
            else if (key == "tokenizer.ggml.token_type")       id_to_type = rd_arr_i32(f);
            else if (key == "tokenizer.ggml.merges")           merges = rd_arr_str(f);
            else if (key == "tokenizer.ggml.bos_token_id")     bos_id = (int)rd_uint_by_type(f, vt);
            else if (key == "tokenizer.ggml.eos_token_id")     eos_id = (int)rd_uint_by_type(f, vt);
            else if (key == "tokenizer.ggml.padding_token_id") pad_id = (int)rd_uint_by_type(f, vt);
            else if (key == "tokenizer.ggml.add_bos_token") { uint8_t b; fread(&b, 1, 1, f); add_bos = (b != 0); }
            else skip_val(f, vt);
        }
        fclose(f);

        id_to_token = std::move(tokens);
        token_to_id.clear();
        token_to_id.reserve(id_to_token.size() * 2);
        for (size_t i = 0; i < id_to_token.size(); i++) token_to_id[id_to_token[i]] = (int)i;

        merge_rank.clear();
        merge_rank.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); i++) merge_rank[merges[i]] = (int)i;

        // Special tokens: type 3 (CONTROL) + type 4 (USER_DEFINED), longest first.
        // type 5 is UNUSED ([PAD...] placeholders) - do NOT collect those.
        special_ids.clear();
        for (size_t i = 0; i < id_to_type.size() && i < id_to_token.size(); i++)
            if (id_to_type[i] == 3 || id_to_type[i] == 4) special_ids.push_back((int)i);
        std::sort(special_ids.begin(), special_ids.end(), [&](int a, int b) {
            return id_to_token[a].size() > id_to_token[b].size();
            });

        LOGI("tokenizer: %zu tokens, %zu merges, model=%s pre=%s, %zu special",
            id_to_token.size(), merge_rank.size(), model_type.c_str(), pre.c_str(), special_ids.size());
        return true;
    }

    // ---------- UTF-8 helpers ----------
    static uint32_t utf8_next(const std::string& s, size_t& i) {
        unsigned char c = (unsigned char)s[i];
        uint32_t cp; int extra;
        if (c < 0x80) { cp = c;        extra = 0; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
        else { cp = c & 0x07; extra = 3; }
        i++;
        while (extra-- > 0 && i < s.size()) cp = (cp << 6) | ((unsigned char)s[i++] & 0x3F);
        return cp;
    }

    static void utf8_push(std::string& out, uint32_t cp) {
        if (cp < 0x80) out += (char)cp;
        else if (cp < 0x800) {
            out += (char)(0xC0 | (cp >> 6));
            out += (char)(0x80 | (cp & 0x3F));
        }
        else if (cp < 0x10000) {
            out += (char)(0xE0 | (cp >> 12));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        }
        else {
            out += (char)(0xF0 | (cp >> 18));
            out += (char)(0x80 | ((cp >> 12) & 0x3F));
            out += (char)(0x80 | ((cp >> 6) & 0x3F));
            out += (char)(0x80 | (cp & 0x3F));
        }
    }

    // ---------- GPT-2 byte-to-unicode mapping (verified against vocab histogram) ----------
    // Printable ranges map to themselves; the other 68 bytes map to U+0100..U+0143.
    // Confirmed from vocab: space(0x20)->U+0120, tab(0x09)->U+0109, newline(0x0A)->U+010A
    static uint32_t byte_to_cp(uint8_t b) {
        if ((b >= 0x21 && b <= 0x7E) ||
            (b >= 0xA1 && b <= 0xAC) ||
            (b >= 0xAE && b <= 0xFF)) {
            return b;
        }
        if (b <= 0x20) return 256u + b;
        if (b >= 0x7F && b <= 0xA0) return 256u + 33u + (b - 0x7Fu);
        return 256u + 67u; // byte 0xAD
    }

    static bool cp_to_byte(uint32_t cp, uint8_t& b) {
        if ((cp >= 0x21 && cp <= 0x7E) ||
            (cp >= 0xA1 && cp <= 0xAC) ||
            (cp >= 0xAE && cp <= 0xFF)) {
            b = (uint8_t)cp; return true;
        }
        if (cp >= 256 && cp <= 323) {
            uint32_t rank = cp - 256;
            if (rank <= 32) { b = (uint8_t)rank; return true; }
            if (rank <= 66) { b = (uint8_t)(0x7F + (rank - 33)); return true; }
            if (rank == 67) { b = 0xAD; return true; }
        }
        return false;
    }

    // Convert raw text bytes into the vocab's byte-encoded representation.
    // FIXED: was calling the non-existent byte_to_unicode(); the helper is byte_to_cp().
    std::string Tokenizer::byte_encode(const std::string& text) const {
        std::string out;
        out.reserve(text.size() * 2);
        for (size_t i = 0; i < text.size(); ++i)
            utf8_push(out, byte_to_cp((uint8_t)text[i]));
        return out;
    }

    // Convert vocab-space string back to raw bytes
    static std::string byte_decode(const std::string& encoded) {
        std::string out;
        size_t i = 0;
        while (i < encoded.size()) {
            uint32_t cp = utf8_next(encoded, i);
            uint8_t b;
            if (cp_to_byte(cp, b)) out += (char)b;
            else utf8_push(out, cp);
        }
        return out;
    }

    // ---------- BPE ----------
    std::vector<int> Tokenizer::bpe_word(const std::string& word) const {
        // Split into individual UTF-8 characters of the byte-encoded word
        std::vector<std::string> syms;
        size_t i = 0;
        while (i < word.size()) {
            size_t start = i;
            utf8_next(word, i);
            syms.push_back(word.substr(start, i - start));
        }
        if (syms.empty()) return {};

        // Shortcut: whole piece already in vocab
        auto it0 = token_to_id.find(word);
        if (it0 != token_to_id.end()) return { it0->second };

        // Repeatedly merge the lowest-rank adjacent pair (leftmost on ties)
        while (syms.size() >= 2) {
            int    best = INT32_MAX;
            size_t best_k = 0;
            bool   found = false;
            for (size_t k = 0; k + 1 < syms.size(); ++k) {
                std::string key = syms[k] + " " + syms[k + 1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best) {
                    best = it->second; best_k = k; found = true;
                }
            }
            if (!found) break;

            std::string merged = syms[best_k] + syms[best_k + 1];
            std::vector<std::string> ns;
            ns.reserve(syms.size() - 1);
            for (size_t k = 0; k < syms.size(); ++k) {
                if (k == best_k) { ns.push_back(merged); ++k; }
                else ns.push_back(syms[k]);
            }
            syms.swap(ns);
        }

        std::vector<int> ids;
        for (const auto& s : syms) {
            auto it = token_to_id.find(s);
            if (it != token_to_id.end()) ids.push_back(it->second);
            else LOGW("tokenizer: piece not in vocab (len %zu)", s.size());
        }
        return ids;
    }

    // ---------- encode ----------
    std::vector<int> Tokenizer::encode(const std::string& text) const {
        std::vector<int> out;
        size_t i = 0;
        std::string cur;

        auto flush = [&]() {
            if (cur.empty()) return;
            std::string encoded = byte_encode(cur);
            auto ids = bpe_word(encoded);
            out.insert(out.end(), ids.begin(), ids.end());
            cur.clear();
            };

        while (i < text.size()) {
            int    match = -1;
            size_t mlen = 0;
            for (int sid : special_ids) {
                const std::string& s = id_to_token[sid];
                if (s.size() <= text.size() - i && text.compare(i, s.size(), s) == 0) {
                    match = sid; mlen = s.size(); break;   // longest-first
                }
            }
            if (match >= 0) {
                flush();
                out.push_back(match);
                i += mlen;
            }
            else {
                cur.push_back(text[i]);
                i++;
            }
        }
        flush();
        if (add_bos) out.insert(out.begin(), bos_id);
        return out;
    }

    // ---------- decode ----------
    std::string Tokenizer::decode(const std::vector<int>& ids) const {
        std::string encoded;
        for (int id : ids)
            if (id >= 0 && id < (int)id_to_token.size()) encoded += id_to_token[id];
        return byte_decode(encoded);
    }

    // ---------- debug ----------
    void Tokenizer::vocab_debug() const {
        int type_counts[8] = { 0 };
        for (size_t i = 0; i < id_to_type.size(); ++i) {
            int t = id_to_type[i];
            if (t >= 0 && t < 8) type_counts[t]++;
        }
        LOGI("[vocab] type distribution:");
        for (int t = 0; t < 8; ++t)
            if (type_counts[t]) LOGI("  type %d: %d tokens", t, type_counts[t]);

        LOGI("[vocab] first 30 special tokens:");
        int shown = 0;
        for (int id : special_ids) {
            if (shown >= 30) break;
            if (id < 0 || id >= (int)id_to_token.size()) continue;
            const std::string& s = id_to_token[id];
            int t = (id < (int)id_to_type.size()) ? id_to_type[id] : -1;
            std::string hex; char buf[8];
            for (size_t k = 0; k < s.size() && k < 24; ++k) {
                snprintf(buf, 8, "%02x ", (unsigned char)s[k]); hex += buf;
            }
            LOGI("  id=%d type=%d len=%zu [%s] hex=[%s]", id, t, s.size(), s.c_str(), hex.c_str());
            shown++;
        }

        LOGI("[vocab] byte encoding check:");
        LOGI("  space(0x20)   -> U+%04X", byte_to_cp(0x20));
        LOGI("  newline(0x0A) -> U+%04X", byte_to_cp(0x0A));
        LOGI("  tab(0x09)     -> U+%04X", byte_to_cp(0x09));
        LOGI("  'a'(0x61)     -> U+%04X", byte_to_cp(0x61));

        std::string nl_enc; utf8_push(nl_enc, byte_to_cp(0x0A));
        LOGI("  newline token: %s", token_to_id.find(nl_enc) != token_to_id.end() ? "FOUND" : "NOT FOUND");

        std::string sp_enc; utf8_push(sp_enc, byte_to_cp(0x20));
        LOGI("  space token:   %s", token_to_id.find(sp_enc) != token_to_id.end() ? "FOUND" : "NOT FOUND");
    }

} // namespace fnx