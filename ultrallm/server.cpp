#include "chat_template.h"
#include "engine.h"
#include "tool_parse.h"
#include <yhirose/httplib.h>
#include <fstream>
#include <sstream>
#include <mutex>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdarg>
#include <filesystem>
#include <algorithm>

namespace ultra {

    // ---------------- settings ----------------
    struct Settings {
        std::string host = "127.0.0.1";
        int port = 8080;                 // omp probes llama.cpp here first
        std::string model_id = "ultrallm-qwen3.8-flash-next";
        int context_window = 4096;
        int max_tokens_default = 2048;
        std::string log_path = "logs/ultrallm_api.log";
        std::string dump_dir = "logs/ultrallm_dump";
        bool log_bodies = true;
        bool enable_thinking_default = true;
    };

    static Settings load_settings(const char* path) {
        Settings s;
        std::ifstream f(path, std::ios::binary);
        if (!f) return s;
        std::stringstream ss; ss << f.rdbuf();
        try {
            const json j = json::parse(ss.str());
            if (j.contains("host")) s.host = j["host"].get<std::string>();
            if (j.contains("port")) s.port = j["port"].get<int>();
            if (j.contains("model_id")) s.model_id = j["model_id"].get<std::string>();
            if (j.contains("context_window")) s.context_window = j["context_window"].get<int>();
            if (j.contains("max_tokens")) s.max_tokens_default = j["max_tokens"].get<int>();
            if (j.contains("log_path")) s.log_path = j["log_path"].get<std::string>();
            if (j.contains("dump_dir")) s.dump_dir = j["dump_dir"].get<std::string>();
            if (j.contains("log_bodies")) s.log_bodies = j["log_bodies"].get<bool>();
            if (j.contains("enable_thinking")) s.enable_thinking_default = j["enable_thinking"].get<bool>();
        }
        catch (...) { /* defaults on any parse error, logged by caller */ }
        return s;
    }

    // ---------------- API log ----------------
    static std::mutex g_logmu;
    static FILE* g_log = nullptr;
    static std::atomic<uint64_t> g_reqno{ 0 };

    // ---- conversation records: full history for correctness checks ----
    static std::mutex g_recmu;
    static std::vector<json> g_recs;
    static std::string g_dumpdir;

    static void rec_push(const json& r) {
        {
            std::lock_guard<std::mutex> g(g_recmu);
            g_recs.push_back(r);
            if (g_recs.size() > 512) g_recs.erase(g_recs.begin());
        }
        if (g_dumpdir.empty()) return;
        const std::string p = g_dumpdir + "/req_" + r.value("id", std::string("x")) + ".json";
        FILE* f = nullptr;
        fopen_s(&f, p.c_str(), "wb");
        if (f) { const std::string s = r.dump(2); fwrite(s.data(), 1, s.size(), f); fclose(f); }
    }

    static uint64_t now_ms() {
        return (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
    }
    static void alog(uint64_t req, const char* dir, const char* fmt, ...) {
        std::lock_guard<std::mutex> g(g_logmu);
        if (!g_log) return;
        fprintf(g_log, "[%llu][req %llu]%s ", (unsigned long long)now_ms(),
            (unsigned long long)req, dir);
        va_list ap; va_start(ap, fmt); vfprintf(g_log, fmt, ap); va_end(ap);
        fputc('\n', g_log); fflush(g_log);
    }

    // ---------------- think / content splitter ----------------
    // The prompt ends inside the think block when thinking is on, so output
    // starts as reasoning. Markers may straddle pieces, so hold back the tail.
    struct Splitter {
        static const char* close_tag() { static const std::string s = std::string("</") + "think>"; return s.c_str(); }
        static const char* tool_tag() { return "<tool_call>"; }
        std::string buf;
        bool in_think;
        bool in_tool = false;
        bool stopped = false;
        std::vector<std::string> stops;
        size_t stop_keep() const {
            size_t k = 0;
            for (const auto& s : stops) if (s.size() > k) k = s.size();
            return k ? k - 1 : 0;
        }
        std::string reason, content, toolxml;
        explicit Splitter(bool thinking_on) : in_think(thinking_on) {}

        // Emits via cb(field, text). field is "reasoning_content", "content",
        // or "tool" (tool text is accumulated, not streamed, until P8b).
        bool feed(const std::string& piece,
            const std::function<bool(const char*, const std::string&)>& cb) {
            // Once inside a tool block everything is tool XML. Without this the
            // next piece fell through to the content path and leaked raw XML
            // into the assistant's message.
            if (in_tool) { toolxml += piece; return true; }
            if (stopped) return false;   // a stop already fired; emit nothing more
            buf += piece;
            for (;;) {
                if (in_think) {
                    const std::string ct = close_tag();
                    const size_t p = buf.find(ct);
                    if (p == std::string::npos) {
                        const size_t keep = ct.size() - 1;
                        if (buf.size() > keep) {
                            const std::string out = buf.substr(0, buf.size() - keep);
                            buf.erase(0, buf.size() - keep);
                            reason += out;
                            if (!cb("reasoning_content", out)) return false;
                        }
                        return true;
                    }
                    const std::string out = buf.substr(0, p);
                    if (!out.empty()) { reason += out; if (!cb("reasoning_content", out)) return false; }
                    buf.erase(0, p + ct.size());
                    in_think = false;
                    // template emits "\n\n" after the close tag
                    if (buf.rfind("\n\n", 0) == 0) buf.erase(0, 2);
                    continue;
                }
                // A stop string ends generation at its first occurrence; the
                // marker itself is never emitted.
                size_t hit = std::string::npos;
                for (const auto& s : stops) {
                    if (s.empty()) continue;
                    const size_t q = buf.find(s);
                    if (q != std::string::npos && q < hit) hit = q;
                }
                if (hit != std::string::npos) {
                    const std::string out = buf.substr(0, hit);
                    buf.clear(); stopped = true;
                    if (!out.empty()) { content += out; if (!cb("content", out)) return false; }
                    return false;
                }
                const std::string tt = tool_tag();
                const size_t p = buf.find(tt);
                if (p == std::string::npos) {
                    const size_t keep = std::max(tt.size() - 1, stop_keep());
                    if (buf.size() > keep) {
                        const std::string out = buf.substr(0, buf.size() - keep);
                        buf.erase(0, buf.size() - keep);
                        content += out;
                        if (!cb("content", out)) return false;
                    }
                    return true;
                }
                const std::string out = buf.substr(0, p);
                if (!out.empty()) { content += out; if (!cb("content", out)) return false; }
                buf.erase(0, p);
                in_tool = true;
                toolxml += buf; buf.clear();
                return true;
            }
        }
        bool flush(const std::function<bool(const char*, const std::string&)>& cb) {
            if (buf.empty()) return true;
            const char* f = in_think ? "reasoning_content" : (in_tool ? "tool" : "content");
            if (in_tool) toolxml += buf; else if (in_think) reason += buf; else content += buf;
            const std::string out = buf; buf.clear();
            return cb(f, out);
        }
    };

    // ---------------- request parsing ----------------
    struct Parsed {
        json messages = json::array();
        json tools = json::array();
        ChatOptions opt;
        int max_tokens = 0;
        bool stream = false;
        bool include_usage = false;
        std::string model;
        std::vector<std::string> stop;
    };

    static bool parse_request(const json& b, const Settings& s, Parsed& p, std::string& err) {
        if (!b.contains("messages") || !b["messages"].is_array()) {
            err = "messages is required and must be an array"; return false;
        }
        p.messages = b["messages"];
        if (b.contains("tools") && b["tools"].is_array()) p.tools = b["tools"];
        p.model = b.value("model", s.model_id);
        p.max_tokens = s.max_tokens_default;
        // omp compat: accept BOTH names.
        if (b.contains("max_completion_tokens") && b["max_completion_tokens"].is_number())
            p.max_tokens = b["max_completion_tokens"].get<int>();
        else if (b.contains("max_tokens") && b["max_tokens"].is_number())
            p.max_tokens = b["max_tokens"].get<int>();
        p.stream = b.value("stream", false);
        if (b.contains("stream_options") && b["stream_options"].is_object())
            p.include_usage = b["stream_options"].value("include_usage", false);
        p.opt.add_generation_prompt = true;
        p.opt.enable_thinking = s.enable_thinking_default ? 1 : 0;
        if (b.contains("enable_thinking"))
            p.opt.enable_thinking = b["enable_thinking"].get<bool>() ? 1 : 0;
        if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].is_object()) {
            const auto& k = b["chat_template_kwargs"];
            if (k.contains("enable_thinking"))
                p.opt.enable_thinking = k["enable_thinking"].get<bool>() ? 1 : 0;
            if (k.contains("preserve_thinking"))
                p.opt.preserve_thinking = k["preserve_thinking"].get<bool>() ? 1 : 0;
        }
        if (b.contains("reasoning_effort") && b["reasoning_effort"].is_string()) {
            std::string re = b["reasoning_effort"].get<std::string>();
            // OpenAI's enum is minimal|low|medium|high. The model's template
            // accepts xhigh|medium|low and maps high->xhigh itself, but RAISES
            // on anything else. Map minimal->low here rather than 400.
            if (re == "minimal") re = "low";
            p.opt.has_reasoning_effort = true;
            p.opt.reasoning_effort = re;
        }
        if (b.contains("stop")) {
            if (b["stop"].is_string()) p.stop.push_back(b["stop"].get<std::string>());
            else if (b["stop"].is_array())
                for (const auto& v : b["stop"]) if (v.is_string()) p.stop.push_back(v.get<std::string>());
        }
        // Accepted and ignored: store, tool_choice, temperature, top_p, n, seed,
        // penalties, logprobs, response_format. Rejecting any of them breaks omp.
        return true;
    }

    // ---------------- server ----------------
    int serve(const char* settings_path, Engine& eng) {
        const Settings s = load_settings(settings_path);
        // Logs live under logs\ like every other engine log. Paths are relative
        // to the working directory, so run from the repo root.
        {
            std::error_code ec;
            const std::filesystem::path lp(s.log_path);
            if (lp.has_parent_path()) std::filesystem::create_directories(lp.parent_path(), ec);
        }
        
        {
            std::error_code ec;
            std::filesystem::create_directories(s.dump_dir, ec);
            g_dumpdir = s.dump_dir;
        }
        // Truncate per run: an appending API log mixes runs and is unreadable.
        fopen_s(&g_log, s.log_path.c_str(), "wb");
        if (!g_log) {
            printf("cannot open log %s (cwd-relative)\n", s.log_path.c_str());
            return 2;
        }
        alog(0, " ", "=== ultrallm start  model=%s ctx=%d port=%d ===",
            s.model_id.c_str(), s.context_window, s.port);

        httplib::Server svr;
        svr.set_payload_max_length(64ull * 1024 * 1024);
        std::mutex engine_mu;                    // single-slot engine

        svr.set_logger([s](const httplib::Request& r, const httplib::Response& res) {
            alog(0, " ", "%s %s -> %d", r.method.c_str(), r.path.c_str(), res.status);
        });

        svr.Get("/health", [](const httplib::Request&, httplib::Response& res) {
            res.set_content("ok", "text/plain");
        });

        // omp discovery: openai-models-list
        svr.Get("/v1/models", [&s, &eng](const httplib::Request&, httplib::Response& res) {
            json m = json::object();
            m["id"] = s.model_id;
            m["object"] = "model";
            m["created"] = (int64_t)(now_ms() / 1000);
            m["owned_by"] = "ultrallm";
            m["context_window"] = s.context_window;      // omp reads this
            m["max_context_window"] = s.context_window;
            json root = json::object();
            root["object"] = "list";
            root["data"] = json::array({ m });
            const std::string body = root.dump();
            alog(0, "<-", "models: %s", body.c_str());
            res.set_content(body, "application/json");
        });

        // Replay exact token ids over HTTP: bypasses the template so a
        // fwd-vs-server comparison is on identical input.
        svr.Post("/v1/debug/generate",
            [&eng, &engine_mu](const httplib::Request& req, httplib::Response& res) {
                const uint64_t rq = ++g_reqno;
                json b;
                try { b = json::parse(req.body); }
                catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(std::string("{\"error\":\"") + e.what() + "\"}", "application/json");
                    return;
                }
                std::vector<int32_t> ids;
                if (b.contains("prompt_ids") && b["prompt_ids"].is_array())
                    for (const auto& v : b["prompt_ids"]) ids.push_back(v.get<int32_t>());
                const int mt = b.value("max_tokens", 4);
                std::string out, err;
                bool ok;
                {
                    std::lock_guard<std::mutex> g(engine_mu);
                    eng.set_stop_strings({});
                    eng.set_thinking(true, 0);
                    ok = eng.generate(ids, mt, [&](const std::string& t) { out += t; return true; }, err);
                }
                json r = json::object();
                r["ok"] = ok;
                r["text"] = out;
                r["gen_ids"] = eng.last_gen_ids();
                r["prompt_tokens"] = eng.last_prompt_tokens();
                r["cached_tokens"] = eng.last_cached_tokens();
                if (!ok) r["error"] = err;
                alog(rq, "<-", "debug/generate T=%zu ok=%d %s", ids.size(), (int)ok,
                    ok ? "" : err.c_str());
                res.set_content(r.dump(), "application/json");
            });

        svr.Get("/v1/debug/export", [](const httplib::Request&, httplib::Response& res) {
            std::lock_guard<std::mutex> g(g_recmu);
            json a = json::array();
            for (const auto& r : g_recs) a.push_back(r);
            res.set_content(a.dump(2), "application/json");
            });

        svr.Get(R"(/v1/debug/request/(\d+))", [](const httplib::Request& req, httplib::Response& res) {
            const std::string want = req.matches[1];
            std::lock_guard<std::mutex> g(g_recmu);
            for (const auto& r : g_recs)
                if (r.value("id", std::string()) == want) {
                    res.set_content(r.dump(2), "application/json"); return;
                }
            res.status = 404; res.set_content("{\"error\":\"no such request\"}", "application/json");
            });

        svr.Post("/v1/chat/completions",
            [&s, &eng, &engine_mu](const httplib::Request& req, httplib::Response& res) {
            const uint64_t rq = ++g_reqno;
            alog(rq, "->", "POST /v1/chat/completions  %zu bytes", req.body.size());
            if (s.log_bodies) alog(rq, "->", "body: %s", req.body.c_str());

            json b;
            try { b = json::parse(req.body); }
            catch (const std::exception& e) {
                alog(rq, "!!", "json parse: %s", e.what());
                json er = json::object();
                er["error"] = { {"message", std::string("invalid JSON: ") + e.what()},
                                {"type", "invalid_request_error"}, {"code", 400} };
                res.status = 400; res.set_content(er.dump(), "application/json");
                return;
            }
            Parsed p; std::string err;
            if (!parse_request(b, s, p, err)) {
                alog(rq, "!!", "parse: %s", err.c_str());
                json er = json::object();
                er["error"] = { {"message", err}, {"type", "invalid_request_error"}, {"code", 400} };
                res.status = 400; res.set_content(er.dump(), "application/json");
                return;
            }
            std::string prompt;
            if (!apply_chat_template(p.messages, p.tools, p.opt, prompt, err)) {
                alog(rq, "!!", "template: %s", err.c_str());
                json er = json::object();
                er["error"] = { {"message", err}, {"type", "invalid_request_error"}, {"code", 400} };
                res.status = 400; res.set_content(er.dump(), "application/json");
                return;
            }
            alog(rq, "  ", "prompt %zu bytes", prompt.size());
            if (s.log_bodies) alog(rq, "  ", "prompt: %s", prompt.c_str());

            const std::string id = "chatcmpl-" + std::to_string(rq) + "-" + std::to_string(now_ms());
            const int64_t created = (int64_t)(now_ms() / 1000);
            const bool thinking_on = p.opt.enable_thinking != 0;
            eng.set_stop_strings(p.stop);
            eng.set_diag([rq](const std::string& s) { alog(rq, "  ", "%s", s.c_str()); });
            {
                int tb = 0;
                if (b.contains("thinking_token_budget") && b["thinking_token_budget"].is_number())
                    tb = b["thinking_token_budget"].get<int>();
                if (b.contains("chat_template_kwargs") && b["chat_template_kwargs"].is_object()) {
                    const auto& k = b["chat_template_kwargs"];
                    if (k.contains("thinking_token_budget") && k["thinking_token_budget"].is_number())
                        tb = k["thinking_token_budget"].get<int>();
                }
                eng.set_thinking(p.opt.enable_thinking != 0, tb);
                if (tb > 0) alog(rq, "  ", "thinking_token_budget=%d", tb);
            }
            const std::vector<int32_t> ids = eng.encode(prompt);
            {
                const int room = eng.context_window() - (int)ids.size();
                if (room > 0 && p.max_tokens > room) {
                    alog(rq, "  ", "max_tokens clamped %d -> %d (prompt %zu, ctx %d)",
                        p.max_tokens, room, ids.size(), eng.context_window());
                    p.max_tokens = room;
                }
            }
            alog(rq, "  ", "prompt tokens: %zu", ids.size());
            if (ids.empty()) {
                alog(rq, "!!", "encode produced 0 tokens");
                res.status = 400;
                res.set_content("{\"error\":{\"message\":\"encode produced 0 tokens\"}}",
                    "application/json");
                return;
            }

            // BY VALUE: httplib runs the content provider AFTER this handler
            // returns, so every captured local must be owned by the lambda.
            auto mkchunk = [id, created, model = p.model](const json& delta, const char* finish) {
                json ch = json::object();
                ch["index"] = 0;
                ch["delta"] = delta;
                ch["finish_reason"] = finish ? json(finish) : json(nullptr);
                json c = json::object();
                c["id"] = id; c["object"] = "chat.completion.chunk";
                c["created"] = created; c["model"] = model;
                c["choices"] = json::array({ ch });
                return c;
            };

            if (!p.stream) {
                Splitter sp(thinking_on);
                sp.stops = p.stop;
                uint64_t pt = 0, ct = 0;
                std::lock_guard<std::mutex> g(engine_mu);
                auto sink = [&](const std::string& t) {
                    // Must propagate: a stop string returns false here, and
                    // swallowing it ran generation to the cap while only the
                    // text was cut.
                    return sp.feed(t, [](const char*, const std::string&) { return true; });
                    };
                const bool gok = eng.generate(ids, p.max_tokens, sink, err);
                pt = eng.last_prompt_tokens(); ct = eng.last_completion_tokens();
                const uint64_t cached = eng.last_cached_tokens();
                alog(rq, "  ", "prefix reuse=%llu fresh=%llu gen=%llu",
                    (unsigned long long)cached,
                    (unsigned long long)(pt > cached ? pt - cached : 0),
                    (unsigned long long)ct);
                if (!gok) {
                    alog(rq, "!!", "generate: %s", err.c_str());
                    json er = json::object();
                    er["error"] = { { "message", std::string("generate: ") + err },
                                    { "type", "server_error" },{ "code", 500 } };
                    // Record failures too: an empty export on the run that
                    // matters most is useless for diagnosis.
                    json rec = json::object();
                    rec["id"] = std::to_string(rq);
                    rec["request"] = b;
                    rec["prompt_text"] = prompt;
                    rec["prompt_ids"] = ids;
                    rec["error"] = err;
                    rec["cached_tokens"] = cached;
                    rec_push(rec);
                    res.status = 500;
                    res.set_content(er.dump(), "application/json");
                    return;
                }
                sp.flush([](const char*, const std::string&) { return true; });
                ToolParse tp;
                parse_tool_calls(sp.toolxml, p.tools, tp);
                for (const auto& rj : tp.rejected)
                    alog(rq, "!!", "tool REJECTED (not declared): %s", rj.c_str());
                if (tp.repaired) alog(rq, "  ", "tool xml repaired");
                std::string content = sp.content;
                if (!tp.content.empty()) {
                    if (!content.empty()) content += "\n\n";
                    content += tp.content;
                }
                // Trim the template's "\n\n" separator; a tool-only turn has no
                // content, and OpenAI's schema allows null.
                // Trim ONLY the template's "\n\n" separator on a tool turn.
                // Trimming unconditionally stripped the trailing space a stop
                // string legitimately leaves, and would eat leading newlines
                // from code blocks.
                if (!tp.calls.empty()) {
                    size_t a = 0, b = content.size();
                    auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; };
                    while (a < b && ws(content[a])) ++a;
                    while (b > a && ws(content[b - 1])) --b;
                    content = content.substr(a, b - a);
                }
                json msg = json::object();
                msg["role"] = "assistant";
                if (content.empty() && !tp.calls.empty()) msg["content"] = nullptr;
                else msg["content"] = content;
                if (!sp.reason.empty()) msg["reasoning_content"] = sp.reason;
                if (!tp.calls.empty()) {
                    json tcs = json::array();
                    for (const auto& c : tp.calls)
                        tcs.push_back({ { "id", c.id },{ "type", "function" },
                            { "function",{ { "name", c.name },{ "arguments", c.args.dump() } } } });
                    msg["tool_calls"] = tcs;
                }
                json ch = json::object();
                ch["index"] = 0; ch["message"] = msg;
                ch["finish_reason"] = !tp.calls.empty() ? "tool_calls"
                    : (eng.last_hit_length() ? "length" : "stop");
                json root = json::object();
                root["id"] = id; root["object"] = "chat.completion";
                root["created"] = created; root["model"] = p.model;
                root["choices"] = json::array({ ch });
                root["usage"] = { { "prompt_tokens", pt },{ "completion_tokens", ct },
                                  { "total_tokens", pt + ct },
                                  { "prompt_tokens_details",{ { "cached_tokens", cached } } } };
                const std::string body = root.dump();
                alog(rq, "<-", "200 %s", body.c_str());
                json rec = json::object();
                rec["id"] = std::to_string(rq);
                rec["created"] = created;
                rec["request"] = b;
                rec["prompt_text"] = prompt;
                rec["prompt_ids"] = ids;
                rec["reasoning_content"] = sp.reason;
                rec["content"] = sp.content;
                rec["tool_xml"] = sp.toolxml;
                rec["tool_calls"] = msg.contains("tool_calls") ? msg["tool_calls"] : json::array();
                rec["tool_rejected"] = tp.rejected;
                rec["finish_reason"] = ch["finish_reason"];
                rec["usage"] = root["usage"];
                rec["cached_tokens"] = cached;
                rec["gen_ids"] = eng.last_gen_ids();
                {
                    std::string s;
                    for (int32_t t : eng.last_gen_ids()) {
                        if (!s.empty()) s += ",";
                        s += std::to_string(t);
                    }
                    alog(rq, "  ", "gen ids: %s", s.c_str());
                }
                rec_push(rec);
                res.set_content(body, "application/json");
                return;
            }

            // ---- SSE ----
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_chunked_content_provider("text/event-stream",
                [rq, id, created, p, thinking_on, mkchunk, ids, prompt, &s, &eng, &engine_mu]
                (size_t, httplib::DataSink& ds) {
                    alog(rq, "  ", "sse provider: enter");
                    Splitter sp(thinking_on);
                    sp.stops = p.stop;
                    bool first = true;
                    auto send = [&](const json& c) {
                        const std::string line = "data: " + c.dump() + "\n\n";
                        alog(rq, "<-", "sse: %s", c.dump().c_str());
                        if (!ds.write(line.data(), line.size())) {
                            eng.mark_client_gone();
                            return false;
                        }
                        return true;
                        };
                auto cb = [&](const char* field, const std::string& text) -> bool {
                    if (text.empty()) return true;
                    json d = json::object();
                    if (first) { d["role"] = "assistant"; first = false; }
                    if (strcmp(field, "tool") == 0) return true;   // P8b
                    d[field] = text;
                    return send(mkchunk(d, nullptr));
                };
                uint64_t pt = 0, ct = 0, cached = 0;
                {
                    std::lock_guard<std::mutex> g(engine_mu);
                    auto sink = [&](const std::string& t) { return sp.feed(t, cb); };
                    std::string gerr;
                    eng.generate(ids, p.max_tokens, sink, gerr);
                    pt = eng.last_prompt_tokens(); ct = eng.last_completion_tokens();
                    cached = eng.last_cached_tokens();
                    alog(rq, "  ", "prefix reuse=%llu fresh=%llu gen=%llu",
                        (unsigned long long)cached,
                        (unsigned long long)(pt > cached ? pt - cached : 0),
                        (unsigned long long)ct);
                    if (!gerr.empty()) {
                        alog(rq, "!!", "generate: %s", gerr.c_str());
                        // An empty 200 with finish_reason "stop" is indistinguishable
                        // from a model that said nothing, so the client retries
                        // forever. Send a real error and stop.
                        json ej = json::object();
                        ej["error"] = { { "message", gerr },
                                        { "type", "invalid_request_error" },
                                        { "code", "context_length_exceeded" } };
                        const std::string line = "data: " + ej.dump() + "\n\n";
                        alog(rq, "<-", "sse error: %s", ej.dump().c_str());
                        ds.write(line.data(), line.size());
                        ds.write("data: [DONE]\n\n", 14);
                        return false;
                    }
                }
                sp.flush(cb);
                ToolParse tp;
                parse_tool_calls(sp.toolxml, p.tools, tp);
                for (const auto& rj : tp.rejected)
                    alog(rq, "!!", "tool REJECTED (not declared): %s", rj.c_str());
                if (!tp.content.empty()) {
                    json d = json::object();
                    if (first) { d["role"] = "assistant"; first = false; }
                    d["content"] = tp.content;
                    send(mkchunk(d, nullptr));
                }
                // One name delta then one arguments delta per call: the shape
                // OpenAI clients assemble, without fragmenting mid-JSON.
                for (size_t i = 0; i < tp.calls.size(); ++i) {
                    const auto& c = tp.calls[i];
                    json d1 = json::object();
                    if (first) { d1["role"] = "assistant"; first = false; }
                    d1["tool_calls"] = json::array({ {
                        { "index", (int)i },{ "id", c.id },{ "type", "function" },
                        { "function",{ { "name", c.name },{ "arguments", "" } } } } });
                    send(mkchunk(d1, nullptr));
                    json d2 = json::object();
                    d2["tool_calls"] = json::array({ {
                        { "index", (int)i },
                        { "function",{ { "arguments", c.args.dump() } } } } });
                    send(mkchunk(d2, nullptr));
                }
                send(mkchunk(json::object(), !tp.calls.empty() ? "tool_calls"
                    : (eng.last_hit_length() ? "length" : "stop")));
                if (p.include_usage) {
                    json c = json::object();
                    c["id"] = id; c["object"] = "chat.completion.chunk";
                    c["created"] = created; c["model"] = p.model;
                    c["choices"] = json::array();
                    c["usage"] = { { "prompt_tokens", pt },{ "completion_tokens", ct },
                                   { "total_tokens", pt + ct },
                                   { "prompt_tokens_details",{ { "cached_tokens", cached } } } };
                    send(c);
                }
                const std::string done = "data: [DONE]\n\n";
                alog(rq, "<-", "sse: [DONE]");
                ds.write(done.data(), done.size());
                ds.done();
                alog(rq, "  ", "sse provider: done  reason=%zu content=%zu tool=%d",
                    sp.reason.size(), sp.content.size(), (int)sp.in_tool);
                json rec = json::object();
                rec["id"] = std::to_string(rq);
                rec["created"] = created;
                rec["prompt_text"] = prompt;
                rec["prompt_ids"] = ids;
                rec["reasoning_content"] = sp.reason;
                rec["content"] = sp.content;
                rec["tool_xml"] = sp.toolxml;
                rec["tool_rejected"] = tp.rejected;
                rec["finish_reason"] = !tp.calls.empty() ? "tool_calls"
                    : (eng.last_hit_length() ? "length" : "stop");
                rec["usage"] = { { "prompt_tokens", pt },{ "completion_tokens", ct },
                                 { "total_tokens", pt + ct } };
                rec_push(rec);
                return true;
                });
        });

        printf("ultrallm listening on http://%s:%d  (log: %s)\n",
            s.host.c_str(), s.port, s.log_path.c_str());
        if (!svr.listen(s.host, s.port)) {
            alog(0, "!!", "listen failed on %s:%d", s.host.c_str(), s.port);
            printf("listen failed\n"); return 3;
        }
        return 0;
    }

} // namespace ultra