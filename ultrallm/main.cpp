#include "chat_template.h"
#include "engine.h"
#include "fnx_engine.h"
#include "core/log.h"
#include <fstream>
#include <sstream>
#include <cstdio>
#include <cstring>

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

int main(int argc, char** argv) {
    fnx::Log::inst().open("ultrallm");
    const char* settings = "ultrallm.json";
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--selftest") && i + 1 < argc) return selftest(argv[++i]);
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
            th = j.value("threads", 11);
        }
        catch (...) {}
        if (!s1.empty() && !s2.empty()) {
            static ultra::FnxEngine real;
            std::string err;
            if (!real.load(s1, s2, mc, th, err)) {
                printf("engine load failed: %s\n", err.c_str());
                fflush(stdout);
                fnx::Log::inst().close();
                return 4;
            }
            return ultra::serve(settings, real);
        }
    }
    ultra::StubEngine eng;
    return ultra::serve(settings, eng);
}