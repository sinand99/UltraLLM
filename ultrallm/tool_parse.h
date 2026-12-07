#pragma once
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace ultra {
    using json = nlohmann::ordered_json;

    struct ToolCall { std::string id, name; json args = json::object(); };

    struct ToolParse {
        std::vector<ToolCall> calls;
        std::string content;                 // text outside tool blocks
        std::vector<std::string> rejected;   // names not in the declared set
        bool repaired = false;               // a closing tag was missing
    };

    // The model emits XML-ish blocks, NOT well-formed XML: <function=NAME> has
    // an '=' inside the tag, so pugixml cannot parse it. Hand-written scanner.
    //   <tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>
    // Values are coerced using the declared JSON-schema type, so "3" becomes 3
    // when the tool says integer. Undeclared names are never emitted.
    void parse_tool_calls(const std::string& text, const json& tools, ToolParse& out);

} // namespace ultra