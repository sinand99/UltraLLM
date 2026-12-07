#include "tool_parse.h"
#include <algorithm>
#include <cstdlib>

namespace ultra {

    static std::string trim(const std::string& s) {
        size_t a = 0, b = s.size();
        auto ws = [](char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v'; };
        while (a < b && ws(s[a])) ++a;
        while (b > a && ws(s[b - 1])) --b;
        return s.substr(a, b - a);
    }

    // Declared parameter type, or "" when unknown.
    static std::string param_type(const json& tools, const std::string& fn, const std::string& key) {
        if (!tools.is_array()) return "";
        for (const auto& t : tools) {
            if (!t.contains("function")) continue;
            const auto& f = t["function"];
            if (!f.contains("name") || f["name"].get<std::string>() != fn) continue;
            if (!f.contains("parameters")) return "";
            const auto& p = f["parameters"];
            if (!p.contains("properties")) return "";
            const auto& pr = p["properties"];
            if (!pr.contains(key)) return "";
            const auto& q = pr[key];
            if (q.contains("type") && q["type"].is_string()) return q["type"].get<std::string>();
            return "";
        }
        return "";
    }

    static bool declared(const json& tools, const std::string& fn) {
        if (!tools.is_array()) return false;
        for (const auto& t : tools)
            if (t.contains("function") && t["function"].contains("name") &&
                t["function"]["name"].get<std::string>() == fn) return true;
        return false;
    }

    // Coerce by declared type. Without a schema we keep the string, except for
    // values that are already valid JSON literals of the right shape.
    static json coerce(const std::string& v, const std::string& ty) {
        if (ty == "integer" || ty == "number") {
            char* end = nullptr;
            const double d = std::strtod(v.c_str(), &end);
            if (end && *end == '\0' && !v.empty()) {
                if (ty == "integer") return json((int64_t)d);
                return json(d);
            }
            return json(v);
        }
        if (ty == "boolean") {
            if (v == "true" || v == "True" || v == "1") return json(true);
            if (v == "false" || v == "False" || v == "0") return json(false);
            return json(v);
        }
        if (ty == "object" || ty == "array" || ty.empty()) {
            try {
                const json j = json::parse(v);
                if (ty.empty()) {
                    // Only accept a container without a schema; a bare "3"
                    // should stay a string unless the tool asked for a number.
                    if (j.is_object() || j.is_array()) return j;
                    return json(v);
                }
                if (ty == "object" && j.is_object()) return j;
                if (ty == "array" && j.is_array()) return j;
            }
            catch (...) {}
            return json(v);
        }
        return json(v);
    }

    void parse_tool_calls(const std::string& text, const json& tools, ToolParse& out) {
        out = ToolParse{};
        const std::string OPEN = "<tool_call>", FCN = "<function=", PAR = "<parameter=";
        const std::string PCLOSE = "</parameter>", FCLOSE = "</function>", TCLOSE = "</tool_call>";
        size_t pos = 0;
        int idx = 0;
        while (pos < text.size()) {
            const size_t tc = text.find(OPEN, pos);
            if (tc == std::string::npos) { out.content += text.substr(pos); break; }
            out.content += text.substr(pos, tc - pos);
            size_t p = tc + OPEN.size();

            const size_t fs = text.find(FCN, p);
            if (fs == std::string::npos) { out.repaired = true; pos = p; continue; }
            const size_t gt = text.find('>', fs + FCN.size());
            if (gt == std::string::npos) { out.repaired = true; pos = fs + FCN.size(); continue; }
            const std::string name = trim(text.substr(fs + FCN.size(), gt - fs - FCN.size()));
            p = gt + 1;

            // Body ends at </function>, or </tool_call>, or the next <tool_call>.
            size_t body_end = text.find(FCLOSE, p);
            const size_t next_tc = text.find(OPEN, p);
            if (body_end == std::string::npos) {
                out.repaired = true;
                body_end = (next_tc == std::string::npos) ? text.size() : next_tc;
            }
            else if (next_tc != std::string::npos && next_tc < body_end) {
                out.repaired = true;
                body_end = next_tc;
            }

            ToolCall call;
            call.name = name;
            call.id = "call_" + std::to_string(idx);
            size_t q = p;
            while (q < body_end) {
                const size_t ps = text.find(PAR, q);
                if (ps == std::string::npos || ps >= body_end) break;
                const size_t pg = text.find('>', ps + PAR.size());
                if (pg == std::string::npos || pg >= body_end) { out.repaired = true; break; }
                const std::string key = trim(text.substr(ps + PAR.size(), pg - ps - PAR.size()));
                size_t vs = pg + 1;
                if (vs < body_end && text[vs] == '\n') ++vs;
                size_t ve = text.find(PCLOSE, vs);
                const size_t next_par = text.find(PAR, vs);
                if (ve == std::string::npos || ve > body_end ||
                    (next_par != std::string::npos && next_par < ve)) {
                    out.repaired = true;
                    ve = (next_par != std::string::npos && next_par < body_end) ? next_par : body_end;
                }
                std::string val = text.substr(vs, ve - vs);
                // The template writes '\n' before </parameter>; strip exactly one.
                if (!val.empty() && val.back() == '\n') val.pop_back();
                if (!key.empty() && !call.args.contains(key))
                    call.args[key] = coerce(val, param_type(tools, name, key));
                q = (ve < body_end && text.compare(ve, PCLOSE.size(), PCLOSE) == 0)
                    ? ve + PCLOSE.size() : ve;
            }

            if (declared(tools, name)) { out.calls.push_back(call); ++idx; }
            else out.rejected.push_back(name);

            pos = body_end;
            if (pos < text.size() && text.compare(pos, FCLOSE.size(), FCLOSE) == 0) pos += FCLOSE.size();
            const size_t te = text.find(TCLOSE, pos);
            if (te != std::string::npos && te <= pos + 2) pos = te + TCLOSE.size();
            else if (te == std::string::npos) { /* repaired above */ }
        }
        out.content = trim(out.content);
    }

} // namespace ultra