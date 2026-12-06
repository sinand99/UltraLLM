#pragma once
#include <nlohmann/json.hpp>
#include <string>

namespace ultra {

    // ordered_json, NOT json: the default nlohmann::json is std::map-backed and
    // SORTS keys. The template does `tool | tojson`, which must preserve the
    // client's insertion order byte-for-byte.
    using json = nlohmann::ordered_json;

    struct ChatOptions {
        // Tri-state: -1 = absent (Jinja "undefined"), 0 = false, 1 = true.
        int  enable_thinking = -1;
        int  preserve_thinking = -1;
        bool has_reasoning_effort = false;
        std::string reasoning_effort;      // only used when has_reasoning_effort
        bool add_generation_prompt = true;
        bool add_vision_id = false;
    };

    // Python json.dumps-compatible: separators ", " and ": ", insertion order,
    // ensure_ascii=True. nlohmann's dump() is compact and would change every
    // prompt byte, so tools/args go through this instead.
    std::string py_dumps(const json& j);

    // Reproduces third-party/Strata/serve/chat_template.jinja exactly.
    // Returns false and sets err on any raise_exception path.
    bool apply_chat_template(const json& messages,
        const json& tools,
        const ChatOptions& opt,
        std::string& out, std::string& err);

} // namespace ultra