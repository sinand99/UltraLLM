#include "chat_template.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>
#include <cstdio>

using json = ultra::json;   // ordered_json — parse must preserve key order too

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1]
        : "third-party/Strata/serve/chat_golden.json";
    std::ifstream f(path, std::ios::binary);
    if (!f) { printf("cannot open %s\n", path); return 2; }
    std::stringstream ss; ss << f.rdbuf();
    json cases;
    try { cases = json::parse(ss.str()); }
    catch (const std::exception& e) { printf("parse: %s\n", e.what()); return 2; }

    int pass = 0, fail = 0;
    for (const auto& c : cases) {
        ultra::ChatOptions o;
        if (c.contains("enable_thinking"))
            o.enable_thinking = c["enable_thinking"].get<bool>() ? 1 : 0;
        if (c.contains("preserve_thinking"))
            o.preserve_thinking = c["preserve_thinking"].get<bool>() ? 1 : 0;
        if (c.contains("reasoning_effort")) {
            o.has_reasoning_effort = true;
            o.reasoning_effort = c["reasoning_effort"].get<std::string>();
        }
        if (c.contains("add_generation_prompt"))
            o.add_generation_prompt = c["add_generation_prompt"].get<bool>();
        if (c.contains("add_vision_id"))
            o.add_vision_id = c["add_vision_id"].get<bool>();

        const json tools = c.contains("tools") ? c["tools"] : json::array();
        std::string got, err;
        const bool ok = ultra::apply_chat_template(c["messages"], tools, o, got, err);
        const std::string want = c.value("rendered", std::string());
        const bool want_err = c.contains("error") && !c["error"].is_null();

        if (want_err) {
            if (!ok) { ++pass; printf("PASS %-28s (raised as expected)\n", c.value("name", "?").c_str()); }
            else { ++fail; printf("FAIL %-28s expected error, got output\n", c.value("name", "?").c_str()); }
            continue;
        }
        if (!ok) { ++fail; printf("FAIL %-28s unexpected error: %s\n", c.value("name", "?").c_str(), err.c_str()); continue; }
        if (got == want) { ++pass; printf("PASS %-28s (%zu bytes)\n", c.value("name", "?").c_str(), got.size()); continue; }
        ++fail;
        size_t i = 0; while (i < got.size() && i < want.size() && got[i] == want[i]) ++i;
        printf("FAIL %-28s first diff at byte %zu\n", c.value("name", "?").c_str(), i);
        const size_t a = i > 40 ? i - 40 : 0;
        printf("  want: ...%s...\n", want.substr(a, 120).c_str());
        printf("  got : ...%s...\n", got.substr(a, 120).c_str());
    }
    printf("\nchat template: %d/%d pass\n", pass, pass + fail);
    return fail ? 1 : 0;
}