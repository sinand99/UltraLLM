#include "chat_template.h"
#include "engine.h"
#include "core/forward.h"
#include "fnx_engine.h"
#include "tool_parse.h"
#include "core/log.h"
#include "core/sysinfo.h"
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <algorithm>

using json = ultra::json;

namespace ultra { int serve(const char* settings_path, Engine& eng); }

static int selftest(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("cannot open %s\n", path); return 2; }
    std::stringstream ss; ss << f.rdbuf();
    json cases;
    try { cases = json::parse(ss.str()); }
    catch (const std::exception& e) { printf("parse: %s\n", e.what()); return 2; }
    int pass = 0, fail = 0;
    for (const auto& c : cases) {
        ultra::ChatOptions o;
        if (c.contains("enable_thinking")) o.enable_thinking = c["enable_thinking"].get<bool>() ? 1 : 0;
        if (c.contains("preserve_thinking")) o.preserve_thinking = c["preserve_thinking"].get<bool>() ? 1 : 0;
        if (c.contains("reasoning_effort")) { o.has_reasoning_effort = true; o.reasoning_effort = c["reasoning_effort"].get<std::string>(); }
        if (c.contains("add_generation_prompt")) o.add_generation_prompt = c["add_generation_prompt"].get<bool>();
        if (c.contains("add_vision_id")) o.add_vision_id = c["add_vision_id"].get<bool>();
        const json tools = c.contains("tools") ? c["tools"] : json::array();
        std::string got, err;
        const bool ok = ultra::apply_chat_template(c["messages"], tools, o, got, err);
        const std::string want = c.value("rendered", std::string());
        if (c.contains("error") && !c["error"].is_null()) {
            if (!ok) { ++pass; printf("PASS %-28s (raised)\n", c.value("name", "?").c_str()); }
            else { ++fail; printf("FAIL %-28s expected error\n", c.value("name", "?").c_str()); }
            continue;
        }
        if (!ok) { ++fail; printf("FAIL %-28s error: %s\n", c.value("name", "?").c_str(), err.c_str()); continue; }
        if (got == want) { ++pass; printf("PASS %-28s (%zu bytes)\n", c.value("name", "?").c_str(), got.size()); continue; }
        ++fail;
        size_t i = 0; while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
        printf("FAIL %-28s first diff at byte %zu\n", c.value("name", "?").c_str(), i);
        const size_t a = i > 40 ? i - 40 : 0;
        printf("  want: ...%s...\n  got : ...%s...\n",
            want.substr(a, 120).c_str(), got.substr(a, 120).c_str());
    }
    printf("\nchat template: %d/%d pass\n", pass, pass + fail);
    return fail ? 1 : 0;
}

// Replay the exact id sequences the fwd sweep saved, through the server's own
// engine path. Same input, same detector, so a difference is the server's.
static int replay_sweep(ultra::FnxEngine& eng) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    std::error_code ec;
    for (const auto& e : fs::directory_iterator("logs", ec))
        if (e.is_regular_file() && e.path().extension() == ".ids")
            files.push_back(e.path());
    if (files.empty()) { printf("replay: no logs\\*.ids found -- run fwd --nan-sweep first\n"); return 2; }
    std::sort(files.begin(), files.end());
    int bad = 0;
    printf("\n=== ultrallm replay (%zu files) ===\n", files.size());
    printf("%-30s %5s %8s  %s\n", "file", "T", "gen", "first ids / error");
    for (const auto& p : files) {
        std::ifstream f(p, std::ios::binary);
        std::stringstream ss; ss << f.rdbuf();
        std::vector<int32_t> ids;
        {
            std::string s = ss.str();
            size_t i = 0;
            while (i < s.size()) {
                while (i < s.size() && (s[i] == ',' || s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
                if (i >= s.size()) break;
                size_t j = i;
                while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
                if (j == i) break;
                ids.push_back((int32_t)std::stol(s.substr(i, j - i)));
                i = j;
            }
        }
        if (ids.empty()) { printf("%-30s EMPTY\n", p.filename().string().c_str()); ++bad; continue; }
        std::string out, err;
        eng.set_stop_strings({});
        const bool ok = eng.generate(ids, 4, [&](const std::string& t) { out += t; return true; }, err);
        const auto g = eng.last_gen_ids();
        std::string gs;
        for (size_t k = 0; k < g.size() && k < 4; ++k) { gs += std::to_string(g[k]); gs += " "; }
        printf("%-30s %5zu %8zu  %s%s\n", p.filename().string().c_str(), ids.size(), g.size(),
            ok ? gs.c_str() : err.c_str(), ok ? "" : "  <== FAIL");
        if (!ok) ++bad;
    }
    printf("\nreplay: %zu/%zu clean\n", files.size() - bad, files.size());
    return bad ? 1 : 0;
}

static int selftest_tools(const char* path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("cannot open %s\n", path); return 2; }
    std::stringstream ss; ss << f.rdbuf();
    json cases;
    try { cases = json::parse(ss.str()); }
    catch (const std::exception& e) { printf("parse: %s\n", e.what()); return 2; }
    int pass = 0, fail = 0;
    for (const auto& c : cases) {
        ultra::ToolParse r;
        ultra::parse_tool_calls(c["text"].get<std::string>(),
            c.contains("tools") ? c["tools"] : json::array(), r);
        json got = json::array();
        for (const auto& tc : r.calls) got.push_back({ { "name", tc.name },{ "args", tc.args } });
        const json want = c["calls"];
        const std::string wc = c.value("content", std::string());
        const json wr = c.contains("rejected") ? c["rejected"] : json::array();
        json gr = json::array();
        for (const auto& s : r.rejected) gr.push_back(s);
        const bool ok = (got == want) && (r.content == wc) && (gr == wr);
        if (ok) { ++pass; printf("PASS %-26s%s\n", c.value("name", "?").c_str(), r.repaired ? " (repaired)" : ""); }
        else {
            ++fail;
            printf("FAIL %-26s\n  want calls %s\n  got  calls %s\n",
                c.value("name", "?").c_str(), want.dump().c_str(), got.dump().c_str());
            if (r.content != wc) printf("  want content %s\n  got  content %s\n", wc.c_str(), r.content.c_str());
            if (gr != wr) printf("  want rejected %s\n  got  rejected %s\n", wr.dump().c_str(), gr.dump().c_str());
        }
    }
    printf("\ntool parse: %d/%d pass\n", pass, pass + fail);
    return fail ? 1 : 0;
}

int main(int argc, char** argv) {
    fnx::Log::inst().open("ultrallm");
    const char* settings = "ultrallm.json";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--selftest") && i + 1 < argc) return selftest(argv[++i]);
        else if (!strcmp(argv[i], "--selftest-tools") && i + 1 < argc) return selftest_tools(argv[++i]);
        else if (!strcmp(argv[i], "--config") && i + 1 < argc) settings = argv[++i];
    }
    // Engine selection: shard1 in the config -> real engine, else stub.
    {
        std::ifstream cf(settings, std::ios::binary);
        std::stringstream cs; cs << cf.rdbuf();
        std::string s1, s2; int mc = 4096, th = 11;
        try {
            const json j = json::parse(cs.str());
            s1 = j.value("shard1", std::string());
            s2 = j.value("shard2", std::string());
            mc = j.value("context_window", 4096);
            th = j.value("threads", fnx::default_cpu_threads());
        }
        catch (...) {}
        if (!s1.empty() && !s2.empty()) {
            // ONE ENGINE PER BOX (AGENTS.md): every engine run takes the full
            // RAM+VRAM; two at once has crashed the machine. Refuse to start.
            {
                const char* other = fnx::running_engine();
                char* ov = nullptr; size_t ovn = 0;
                _dupenv_s(&ov, &ovn, "FNX_ALLOW_ENGINE");
                const bool allow = ov && *ov;
                free(ov);
                if (other && !allow) {
                    fprintf(stderr, "FATAL: %s is already running. Only one engine may run on "
                        "this machine at a time (each run uses all RAM+VRAM). Stop the other "
                        "engine first, or set FNX_ALLOW_ENGINE=1 to override.\n", other);
                    return 1;
                }
            }
            static ultra::FnxEngine real;
            std::string err;
            if (!real.load(s1, s2, mc, th, err)) {
                printf("engine load failed: %s\n", err.c_str());
                fflush(stdout);
                fnx::Log::inst().close();
                return 4;
            }
            for (int i = 1; i < argc; ++i)
                if (!strcmp(argv[i], "--replay-sweep")) return replay_sweep(real);
            return ultra::serve(settings, real);
        }
    }
    ultra::StubEngine eng;
    return ultra::serve(settings, eng);
}