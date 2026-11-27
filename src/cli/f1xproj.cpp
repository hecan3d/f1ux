#include "cli/f1xproj.hpp"

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>

namespace f1ux {

namespace {

std::string trim(const std::string& s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) {
        ++b;
    }
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) {
        --e;
    }
    return s.substr(b, e - b);
}

std::string strip_comment(const std::string& line) {
    bool in_double = false;
    bool in_single = false;
    for (size_t i = 0; i < line.size(); ++i) {
        const char c = line[i];
        if (c == '\\' && (in_double || in_single) && i + 1 < line.size()) {
            ++i;
            continue;
        }
        if (c == '"' && !in_single) {
            in_double = !in_double;
        } else if (c == '\'' && !in_double) {
            in_single = !in_single;
        } else if (c == '#' && !in_double && !in_single) {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(const std::string& val) {
    const std::string t = trim(val);
    if (t.size() >= 2 &&
        ((t.front() == '"' && t.back() == '"') || (t.front() == '\'' && t.back() == '\''))) {
        std::string res;
        res.reserve(t.size() - 2);
        for (size_t i = 1; i + 1 < t.size(); ++i) {
            if (t[i] == '\\' && i + 2 < t.size()) {
                const char next = t[i + 1];
                if (next == 'n')  { res.push_back('\n'); ++i; continue; }
                if (next == 't')  { res.push_back('\t'); ++i; continue; }
                if (next == '\\') { res.push_back('\\'); ++i; continue; }
                if (next == '"')  { res.push_back('"');  ++i; continue; }
                if (next == '\'') { res.push_back('\''); ++i; continue; }
            }
            res.push_back(t[i]);
        }
        return res;
    }
    return t;
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

bool parse_string_array(const std::string& raw, std::vector<std::string>& out, std::string& err) {
    const std::string t = trim(raw);
    if (t.empty() || t.front() != '[' || t.back() != ']') {
        err = "Expected array value [...]";
        return false;
    }
    out.clear();

    const std::string inner = t.substr(1, t.size() - 2);
    size_t i = 0;
    while (i < inner.size()) {
        while (i < inner.size() && (std::isspace(static_cast<unsigned char>(inner[i])) || inner[i] == ',')) {
            ++i;
        }
        if (i >= inner.size()) {
            break;
        }
        if (inner[i] == '"' || inner[i] == '\'') {
            const char q = inner[i++];
            std::string item;
            while (i < inner.size() && inner[i] != q) {
                if (inner[i] == '\\' && i + 1 < inner.size()) {
                    item.push_back(inner[i + 1]);
                    i += 2;
                    continue;
                }
                item.push_back(inner[i++]);
            }
            if (i >= inner.size() || inner[i] != q) {
                err = "Unterminated string inside array";
                return false;
            }
            ++i;
            out.push_back(item);
        } else {
            const size_t start = i;
            while (i < inner.size() && inner[i] != ',') {
                ++i;
            }
            const std::string item = trim(inner.substr(start, i - start));
            if (!item.empty()) {
                out.push_back(item);
            }
        }
    }
    return true;
}

void append_unique(std::vector<std::string>& dst, const std::vector<std::string>& src) {
    for (const auto& s : src) {
        if (!s.empty() && std::find(dst.begin(), dst.end(), s) == dst.end()) {
            dst.push_back(s);
        }
    }
}

} // namespace

std::optional<TargetPlatform> parse_target_platform(const std::string& text) {
    const std::string low = to_lower(trim(text));
    if (low == "linux-x64" || low == "linux" || low == "x86_64-linux-gnu") {
        return TargetPlatform::LinuxX64;
    }
    if (low == "windows-x64" || low == "windows" || low == "win64" || low == "x86_64-windows-gnu") {
        return TargetPlatform::WindowsX64;
    }
    if (low == "macos-x64" || low == "macos" || low == "darwin-x64" || low == "x86_64-macos") {
        return TargetPlatform::MacosX64;
    }
    return std::nullopt;
}

std::string target_platform_name(TargetPlatform target) {
    switch (target) {
        case TargetPlatform::LinuxX64:   return "linux-x64";
        case TargetPlatform::WindowsX64: return "windows-x64";
        case TargetPlatform::MacosX64:   return "macos-x64";
    }
    return "linux-x64";
}

TargetPlatform host_default_target() {
#if defined(_WIN32)
    return TargetPlatform::WindowsX64;
#elif defined(__APPLE__)
    return TargetPlatform::MacosX64;
#else
    return TargetPlatform::LinuxX64;
#endif
}

bool parse_f1xproj_string(const std::string& content,
                          F1uxProjectConfig& out_config,
                          std::string& out_error) {
    out_config.target = host_default_target();

    std::istringstream iss(content);
    std::string raw_line;
    std::string section;
    int line_no = 0;

    auto read_logical_value = [&](std::string first_val) -> std::string {
        std::string accum = trim(first_val);
        if (!accum.empty() && accum.front() == '[') {
            while (accum.find(']') == std::string::npos && std::getline(iss, raw_line)) {
                ++line_no;
                accum += " " + trim(strip_comment(raw_line));
            }
        }
        return accum;
    };

    while (std::getline(iss, raw_line)) {
        ++line_no;
        const std::string line = trim(strip_comment(raw_line));
        if (line.empty()) {
            continue;
        }

        if (line.front() == '[' && line.back() == ']') {
            section = to_lower(trim(line.substr(1, line.size() - 2)));
            continue;
        }

        const size_t eq = line.find('=');
        if (eq == std::string::npos) {
            out_error = "Syntax error in .f1xproj at line " + std::to_string(line_no) + ": missing '='";
            return false;
        }

        const std::string key = to_lower(trim(line.substr(0, eq)));
        const std::string val = read_logical_value(line.substr(eq + 1));

        if (section.empty() || section == "project" || section == "build") {
            if (key == "name") {
                out_config.name = unquote(val);
            } else if (key == "entry") {
                out_config.entry = unquote(val);
            } else if (key == "target") {
                const auto parsed = parse_target_platform(unquote(val));
                if (!parsed) {
                    out_error = "Unsupported target in .f1xproj at line " + std::to_string(line_no) + ": " + val;
                    return false;
                }
                out_config.target = *parsed;
            } else if (key == "opt_level") {
                try {
                    out_config.opt_level = std::clamp(std::stoi(unquote(val)), 0, 3);
                } catch (...) {
                    out_error = "Invalid opt_level at line " + std::to_string(line_no);
                    return false;
                }
            } else if (key == "simd") {
                const std::string simd_str = to_lower(unquote(val));
                if (simd_str == "auto" || simd_str == "runtime" || simd_str == "true") {
                    out_config.simd = SimdMode::Auto;
                } else if (simd_str == "sse2" || simd_str == "none" || simd_str == "false") {
                    out_config.simd = SimdMode::Sse2;
                } else if (simd_str == "avx2") {
                    out_config.simd = SimdMode::Avx2;
                } else {
                    out_error = "Unknown simd mode at line " + std::to_string(line_no) + ": " + simd_str;
                    return false;
                }
            } else if (key == "freestanding") {
                const std::string b = to_lower(unquote(val));
                out_config.freestanding = (b == "true" || b == "1" || b == "yes");
            } else if (key == "kernel_mode") {
                const std::string b = to_lower(unquote(val));
                out_config.kernel_mode = (b == "true" || b == "1" || b == "yes");
                if (out_config.kernel_mode) {
                    out_config.freestanding = true;
                }
            } else if (key == "libs") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.libs, items);
            } else if (key == "lib_paths") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.lib_paths, items);
            } else if (key == "includes") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.includes, items);
            }
        } else if (section == "dependencies" || section == "deps") {
            if (key == "libs") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.libs, items);
            } else if (key == "lib_paths") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.lib_paths, items);
            } else if (key == "includes") {
                std::vector<std::string> items;
                if (!parse_string_array(val, items, out_error)) {
                    out_error += " (line " + std::to_string(line_no) + ")";
                    return false;
                }
                append_unique(out_config.includes, items);
            } else {
                const std::string dep = unquote(val);
                if (!dep.empty()) {
                    out_config.libs.push_back(dep);
                }
            }
        }
    }

    if (out_config.name.empty()) {
        out_error = "Missing project.name in .f1xproj";
        return false;
    }
    if (out_config.entry.empty()) {
        out_error = "Missing project.entry in .f1xproj";
        return false;
    }
    return true;
}

bool load_f1xproj(const std::string& path,
                  F1uxProjectConfig& out_config,
                  std::string& out_error) {
    std::ifstream file(path);
    if (!file.is_open()) {
        out_error = "Cannot open project file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << file.rdbuf();
    out_config.root_dir = std::filesystem::path(path).parent_path().string();
    if (out_config.root_dir.empty()) {
        out_config.root_dir = ".";
    }
    return parse_f1xproj_string(ss.str(), out_config, out_error);
}

} // namespace f1ux
