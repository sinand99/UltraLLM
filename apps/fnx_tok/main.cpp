#include "tokenizer.h"
#include "log.h"
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <iterator>

using namespace fnx;

// Exact render of Strata's chat_template for:
//   messages = [{ role: "user", content: "hi" }]
//   enable_thinking undefined (=> true), reasoning_effort default (=> xhigh)
//   add_generation_prompt = true, no tools, no system message
// NOTE: the generation prompt is "<think>\n" -- NOT "<|think>\n".
static const char* PROMPT =
"<|im_start|>system\n"
"Reasoning effort is set to xhigh. Please think carefully through the task, "
"validate key assumptions, consider plausible alternatives, and prioritize "
"correctness, consistency, and clarity in the final answer."
"<|im_end|>\n"
"<|im_start|>user\n"
"hi"
"<|im_end|>\n"
"<|im_start|>assistant\n"
"<think>\n";

static std::string hexdump(const std::string& s, size_t lim = 24) {
    std::string out; char buf[8];
    size_t n = s.size() < lim ? s.size() : lim;
    for (size_t i = 0; i < n; ++i) {
        snprintf(buf, sizeof(buf), "%02x ", (unsigned char)s[i]);
        out += buf;
    }
    if (s.size() > lim) out += "...";
    return out;
}

int main(int argc, char** argv) {
    Log::inst().open("tok");
    if (argc < 2) {
        printf("usage: fnx_tok <shard1.gguf>\n"
            "       fnx_tok <shard1.gguf> --encode <text-file> <out-ids>\n");
        return 1;
    }

    Tokenizer tok;
    std::string err;
    if (!tok.load_gguf_tokenizer(argv[1], err)) {
        LOGE("load failed: %s", err.c_str());
        return 2;
    }
    // ---- P10b.2 corpus builder -------------------------------------------
    // fnx_tok <shard1.gguf> --encode <text-file> <out-ids>
    // Produces a REAL token stream for the n-gram acceptance probe. The
    // synthetic section-repeating probe files give E[L]=40 with 48% of
    // positions accepting 32+ tokens; that describes the FILE, not the
    // workload, and is not a valid P10c gate.
    //
    // BINARY read is required: text-mode CRLF->LF translation would encode
    // different bytes than the file holds, and the round-trip would compare
    // against the translated text and pass silently.
    //
    // FAIL-CLOSED on round-trip: ids that do not decode back to the exact
    // input are not a faithful sample, so they are not written at all.
    for (int i = 2; i + 2 < argc; ++i) {
        if (strcmp(argv[i], "--encode") != 0) continue;
        const char* src = argv[i + 1];
        const char* dst = argv[i + 2];
        std::ifstream in(src, std::ios::binary);
        if (!in) { LOGE("encode: cannot open %s", src); Log::inst().close(); return 2; }
        std::string text((std::istreambuf_iterator<char>(in)),
            std::istreambuf_iterator<char>());
        in.close();
        if (text.empty()) {
            LOGE("encode: %s is empty", src); Log::inst().close(); return 2;
        }
        const std::vector<int> ids = tok.encode(text);
        if (ids.empty()) {
            LOGE("encode: produced 0 tokens"); Log::inst().close(); return 2;
        }
        const std::string back = tok.decode(ids);
        const bool rt = (back == text);
        LOGI("encode: %s  %zu bytes -> %zu tokens (%.2f bytes/token)  round-trip %s",
            src, text.size(), ids.size(),
            (double)text.size() / (double)ids.size(), rt ? "OK" : "MISMATCH");
        if (!rt) {
            LOGE("encode: ROUND-TRIP MISMATCH -- %zu bytes in, %zu out. "
                "Refusing to write unfaithful ids.", text.size(), back.size());
            Log::inst().close(); return 3;
        }
        std::ofstream out(dst, std::ios::binary | std::ios::trunc);
        if (!out) { LOGE("encode: cannot write %s", dst); Log::inst().close(); return 2; }
        for (size_t k = 0; k < ids.size(); ++k) { if (k) out << ' '; out << ids[k]; }
        out << '\n';
        out.close();
        LOGI("encode: wrote %s", dst);
        Log::inst().close();
        return 0;
    }

    LOGI("bos=%d eos=%d pad=%d add_bos=%d model=%s pre=%s",
        tok.bos_id, tok.eos_id, tok.pad_id, (int)tok.add_bos,
        tok.model_type.c_str(), tok.pre.c_str());

    tok.vocab_debug();

    // Dump ALL special tokens (the shortest ones were cut off by the 30-limit).
    LOGI("[vocab] all %zu special tokens:", tok.special_ids.size());
    for (size_t k = 0; k < tok.special_ids.size(); ++k) {
        int id = tok.special_ids[k];
        if (id < 0 || id >= (int)tok.id_to_token.size()) continue;
        const std::string& s = tok.id_to_token[id];
        int t = (id < (int)tok.id_to_type.size()) ? tok.id_to_type[id] : -1;
        LOGI("  [%2zu] id=%d type=%d len=%zu [%s]", k, id, t, s.size(), s.c_str());
    }

    // Explicit lookups for the tokens the template needs.
    const char* probes[6] = { "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                              "<|endoftext|>", "<|im_end|>" };
    LOGI("[vocab] template token lookups:");
    for (int i = 0; i < 5; ++i) {
        auto it = tok.token_to_id.find(std::string(probes[i]));
        if (it != tok.token_to_id.end()) {
            int id = it->second;
            int t = (id < (int)tok.id_to_type.size()) ? tok.id_to_type[id] : -1;
            bool is_special = false;
            for (int sid : tok.special_ids) if (sid == id) { is_special = true; break; }
            LOGI("  '%s' -> id=%d type=%d special=%s",
                probes[i], id, t, is_special ? "YES" : "NO");
        }
        else {
            LOGI("  '%s' -> NOT IN VOCAB", probes[i]);
        }
    }

    auto ids = tok.encode(PROMPT);
    LOGI("prompt: %zu chars -> %zu tokens (Strata reports 53)", strlen(PROMPT), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        int id = ids[i];
        const std::string& s = (id >= 0 && id < (int)tok.id_to_token.size())
            ? tok.id_to_token[id] : std::string("?");
        LOGI("  [%3zu] id=%6d  '%s'", i, id, s.c_str());
    }

    std::string back = tok.decode(ids);
    bool rt = (back == PROMPT);
    LOGI("round-trip decode: %s", rt ? "OK" : "MISMATCH");
    if (!rt) {
        LOGI("  expected %zu chars, got %zu", strlen(PROMPT), back.size());
        LOGI("  got hex tail: %s", hexdump(back.substr(back.size() > 40 ? back.size() - 40 : 0)).c_str());
    }

    bool ok = (ids.size() == 53) && rt;
    LOGI("RESULT: %s", ok ? "MATCH (53 tokens, round-trip OK)" : "MISMATCH");
    Log::inst().close();
    return ok ? 0 : 3;
}