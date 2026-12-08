#include "chat_template.h"
#include <vector>
#include <cstdio>

namespace ultra {
    // Insertion-ordered. See the header: default json sorts keys.
    using json = nlohmann::ordered_json;

    // Split literals: a whole think tag in the source was stripped in transit
    // and every golden case failed at the generation prompt.
    static const char* TK_OPEN = "<" "think>";
    static const char* TK_CLOSE = "</" "think>";

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
    }
    // Jinja |trim == Python str.strip(): both ends, interior untouched.
    static std::string trim(const std::string& s) {
        size_t a = 0, b = s.size();
        while (a < b && is_ws(s[a])) ++a;
        while (b > a && is_ws(s[b - 1])) --b;
        return s.substr(a, b - a);
    }
    static bool starts_with(const std::string& s, const char* p) {
        const size_t n = strlen(p);
        return s.size() >= n && memcmp(s.data(), p, n) == 0;
    }
    static bool ends_with(const std::string& s, const char* p) {
        const size_t n = strlen(p);
        return s.size() >= n && memcmp(s.data() + s.size() - n, p, n) == 0;
    }

    // ---- Python-compatible JSON ------------------------------------------
    static void utf8_cp(const std::string& s, size_t& i, uint32_t& cp) {
        const unsigned char c = (unsigned char)s[i];
        if (c < 0x80) { cp = c; i += 1; }
        else if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | ((unsigned char)s[i + 1] & 0x3Fu); i += 2;
        }
        else if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | (((unsigned char)s[i + 1] & 0x3Fu) << 6)
                | ((unsigned char)s[i + 2] & 0x3Fu); i += 3;
        }
        else if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | (((unsigned char)s[i + 1] & 0x3Fu) << 12)
                | (((unsigned char)s[i + 2] & 0x3Fu) << 6)
                | ((unsigned char)s[i + 3] & 0x3Fu); i += 4;
        }
        else { cp = c; i += 1; }
    }
    static void esc_u(std::string& o, uint32_t v) {
        char b[8]; snprintf(b, sizeof b, "\\u%04x", v); o += b;
    }
    // ensure_ascii=True: every non-ASCII codepoint becomes \uXXXX, surrogate
    // pair above U+FFFF. Python's json.dumps default.
    static std::string py_string(const std::string& s) {
        std::string q = json(s).dump();      // handles ", \\, control chars
        std::string o; o.reserve(q.size() + 8);
        for (size_t i = 0; i < q.size(); ) {
            const unsigned char c = (unsigned char)q[i];
            if (c < 0x80) { o += (char)c; ++i; continue; }
            uint32_t cp = 0; utf8_cp(q, i, cp);
            if (cp <= 0xFFFF) esc_u(o, cp);
            else {
                const uint32_t v = cp - 0x10000;
                esc_u(o, 0xD800 + (v >> 10));
                esc_u(o, 0xDC00 + (v & 0x3FF));
            }
        }
        return o;
    }
    std::string py_dumps(const json& j) {
        if (j.is_object()) {
            std::string o = "{";
            bool first = true;
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!first) o += ", ";
                first = false;
                o += py_string(it.key()) + ": " + py_dumps(it.value());
            }
            return o + "}";
        }
        if (j.is_array()) {
            std::string o = "[";
            for (size_t i = 0; i < j.size(); ++i) {
                if (i) o += ", ";
                o += py_dumps(j[i]);
            }
            return o + "]";
        }
        if (j.is_string()) return py_string(j.get<std::string>());
        return j.dump();   // numbers, true/false/null: same as Python
    }

    // ---- render_content ---------------------------------------------------
    static bool render_content(const json& content, bool do_vision, bool is_system,
        bool add_vision_id, int& nimg, int& nvid,
        std::string& out, std::string& err) {
        if (content.is_string()) { out += content.get<std::string>(); return true; }
        if (content.is_null() || content.is_discarded()) return true;
        if (content.is_array()) {
            for (const auto& it : content) {
                const bool img = it.contains("image") || it.contains("image_url")
                    || (it.contains("type") && it["type"] == "image");
                const bool vid = it.contains("video")
                    || (it.contains("type") && it["type"] == "video");
                if (img) {
                    if (is_system) { err = "System message cannot contain images."; return false; }
                    if (do_vision) ++nimg;
                    if (add_vision_id) out += "Picture " + std::to_string(nimg) + ": ";
                    out += "<|vision_start|><|image_pad|><|vision_end|>";
                }
                else if (vid) {
                    if (is_system) { err = "System message cannot contain videos."; return false; }
                    if (do_vision) ++nvid;
                    if (add_vision_id) out += "Video " + std::to_string(nvid) + ": ";
                    out += "<|vision_start|><|video_pad|><|vision_end|>";
                }
                else if (it.contains("text")) out += it["text"].get<std::string>();
                else { err = "Unexpected item type in content."; return false; }
            }
            return true;
        }
        err = "Unexpected content type.";
        return false;
    }

    static const char* XHIGH =
        "Reasoning effort is set to xhigh. Please think carefully through the task, "
        "validate key assumptions, consider plausible alternatives, and prioritize "
        "correctness, consistency, and clarity in the final answer.";
    static const char* LOW =
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving "
        "directly to the conclusion without unnecessary elaboration.";
    static const char* IMPORTANT =
        "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
        "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
        "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n"
        "<IMPORTANT>\nReminder:\n"
        "- Function calls MUST follow the specified format: an inner <function=...></function> "
        "block must be nested within <tool_call></tool_call> XML tags\n"
        "- Required parameters MUST be specified\n"
        "- You may provide optional reasoning for your function call in natural language BEFORE "
        "the function call, but NOT after\n"
        "- If there is no function call available, answer the question like normal with your "
        "current knowledge and do not tell the user about function calls\n</IMPORTANT>";

    bool apply_chat_template(const json& messages, const json& tools,
        const ChatOptions& opt, std::string& out, std::string& err) {
        out.clear(); err.clear();
        if (!messages.is_array() || messages.empty()) { err = "No messages provided."; return false; }
        const size_t n = messages.size();
        int nimg = 0, nvid = 0;
        auto content_of = [&](const json& m, bool vision, bool sys, std::string& s) -> bool {
            s.clear();
            if (!m.contains("content")) return true;
            return render_content(m["content"], vision, sys, opt.add_vision_id,
                nimg, nvid, s, err);
        };
        auto role_of = [&](const json& m) -> std::string {
            return m.contains("role") && m["role"].is_string() ? m["role"].get<std::string>() : "";
        };

        // ---- leading system/developer merge ----
        size_t num_sys = 0; std::string merged;
        for (size_t i = 0; i < n; ++i) {
            const std::string r = role_of(messages[i]);
            if (num_sys == i && (r == "system" || r == "developer")) {
                std::string sc;
                if (!content_of(messages[i], false, true, sc)) return false;
                sc = trim(sc);
                if (!sc.empty()) { if (!merged.empty()) merged += "\n"; merged += sc; }
                ++num_sys;
            }
        }

        // ---- reasoning instructions ----
        std::string ri;
        if (opt.enable_thinking != 0) {
            std::string re = opt.has_reasoning_effort ? opt.reasoning_effort : "xhigh";
            if (re == "high") re = "xhigh";
            if (re != "xhigh" && re != "medium" && re != "low") {
                err = "Unexpected reasoning effort " + opt.reasoning_effort
                    + ". Supported types are xhigh (default), medium, and low.";
                return false;
            }
            if (re == "xhigh") ri = XHIGH;
            else if (re == "low") ri = LOW;
        }

        const bool have_tools = tools.is_array() && !tools.empty();
        if (have_tools) {
            out += "<|im_start|>system\n";
            if (!ri.empty()) out += ri + "\n\n";
            out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
            for (const auto& t : tools) { out += "\n"; out += py_dumps(t); }
            out += "\n</tools>";
            out += IMPORTANT;
            if (!merged.empty()) out += "\n\n" + merged;
            out += "<|im_end|>\n";
        }
        else if (!merged.empty()) {
            out += "<|im_start|>system\n";
            if (!ri.empty()) out += ri + "\n\n";
            out += merged + "<|im_end|>\n";
        }
        else if (!ri.empty()) {
            out += "<|im_start|>system\n" + ri + "<|im_end|>\n";
        }

        // ---- last_query_index (backward scan) ----
        size_t last_q = n - 1; bool multi = true;
        for (size_t k = n; k-- > 0; ) {
            if (multi && role_of(messages[k]) == "user") {
                std::string c;
                if (!content_of(messages[k], false, false, c)) return false;
                c = trim(c);
                if (!(starts_with(c, "<tool_response>") && ends_with(c, "</tool_response>"))) {
                    multi = false; last_q = k;
                }
            }
        }

        // ---- messages ----
        for (size_t i = 0; i < n; ++i) {
            if (i < num_sys) continue;
            const json& m = messages[i];
            const std::string r = role_of(m);
            std::string content;
            if (!content_of(m, true, false, content)) return false;
            content = trim(content);

            if (r == "system" || r == "developer") {
                err = "System message must be at the beginning."; return false;
            }
            if (r == "user") {
                out += "<|im_start|>user\n" + content + "<|im_end|>\n";
            }
            else if (r == "assistant") {
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string())
                    rc = m["reasoning_content"].get<std::string>();
                rc = trim(rc);
                if (opt.preserve_thinking != 0 || i > last_q)
                    out += std::string("<|im_start|>assistant\n") + TK_OPEN + "\n"
                    + rc + "\n" + TK_CLOSE + "\n\n" + content;
                else
                    out += "<|im_start|>assistant\n" + content;

                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    const auto& tcs = m["tool_calls"];
                    for (size_t j = 0; j < tcs.size(); ++j) {
                        const json* tc = &tcs[j];
                        if (tc->contains("function")) tc = &(*tc)["function"];
                        if (!tc->contains("name") || (*tc)["name"].is_null()) {
                            err = "Tool call is missing a function name."; return false;
                        }
                        const std::string nm = (*tc)["name"].get<std::string>();
                        if (j == 0) out += (trim(content).empty() ? "" : "\n\n");
                        else        out += "\n";
                        out += "<tool_call>\n<function=" + nm + ">\n";
                        if (tc->contains("arguments")) {
                            const auto& a = (*tc)["arguments"];
                            // OpenAI mandates `arguments` as a JSON STRING and
                            // that is what we emit, so a tool turn we generated
                            // ourselves came back as a 400. Parse at the API
                            // boundary, as llama.cpp's server does. ordered_json
                            // keeps the client's key order, which is part of the
                            // prompt bytes. The raise survives for content that
                            // is genuinely not a JSON object.
                            json ao = json::object();
                            bool have = false;
                            if (a.is_object()) { ao = a; have = true; }
                            else if (a.is_string()) {
                                const std::string as = a.get<std::string>();
                                if (!trim(as).empty()) {
                                    json p;
                                    try { p = json::parse(as); }
                                    catch (...) {
                                        err = "Tool call arguments for function \"" + nm
                                            + "\" were passed as a JSON string that is not "
                                            "parseable JSON.";
                                        return false;
                                    }
                                    if (!p.is_object()) {
                                        err = "Tool call arguments for function \"" + nm
                                            + "\" must decode to a JSON object.";
                                        return false;
                                    }
                                    ao = std::move(p); have = true;
                                }
                            }
                            else if (!a.is_null()) {
                                err = "Tool call arguments for function \"" + nm
                                    + "\" must be an object/mapping or a JSON string.";
                                return false;
                            }
                            if (have) {
                                for (auto it = ao.begin(); it != ao.end(); ++it) {
                                    out += "<parameter=" + it.key() + ">\n";
                                    out += it.value().is_string()
                                        ? it.value().get<std::string>() : py_dumps(it.value());
                                    out += "\n</parameter>\n";
                                }
                            }
                        }
                        out += "</function>\n</tool_call>";
                    }
                }
                out += "<|im_end|>\n";
            }
            else if (r == "tool") {
                if (i > 0 && role_of(messages[i - 1]) != "tool") out += "<|im_start|>user";
                out += "\n<tool_response>\n" + content + "\n</tool_response>";
                if (i == n - 1 || role_of(messages[i + 1]) != "tool") out += "<|im_end|>\n";
            }
            else { err = "Unexpected message role."; return false; }
        }

        if (opt.add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            out += (opt.enable_thinking == 0)
                ? std::string(TK_OPEN) + "\n\n" + TK_CLOSE + "\n\n"
                : std::string(TK_OPEN) + "\n";
        }
        return true;
    }

} // namespace ultra