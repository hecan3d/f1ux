#include "f1ux_runtime.h"

#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" {

bool f1ux_str_contains(F1uxStr s, F1uxStr sub) {
    if (sub.len == 0) return true;
    if (!s.data || !sub.data || sub.len > s.len) return false;
    std::string a(s.data, static_cast<size_t>(s.len));
    std::string b(sub.data, static_cast<size_t>(sub.len));
    return a.find(b) != std::string::npos;
}

bool f1ux_str_starts_with(F1uxStr s, F1uxStr prefix) {
    if (prefix.len == 0) return true;
    if (!s.data || !prefix.data || prefix.len > s.len) return false;
    return std::memcmp(s.data, prefix.data, static_cast<size_t>(prefix.len)) == 0;
}

F1uxStr f1ux_str_trim(F1uxStr s) {
    if (!s.data || s.len <= 0) return {s.data, 0};
    int64_t b = 0;
    int64_t e = s.len;
    while (b < e && std::isspace(static_cast<unsigned char>(s.data[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(s.data[e - 1]))) --e;
    return {s.data + b, e - b};
}

F1uxSlice f1ux_str_split(F1uxStr s, F1uxStr delim, F1uxArena* arena) {
    if (!s.data || !arena) return {nullptr, 0};
    std::string src(s.data, static_cast<size_t>(s.len));
    std::string d(delim.data ? delim.data : "", static_cast<size_t>(delim.len));
    std::vector<F1uxStr> parts;
    if (d.empty()) {
        parts.push_back(s);
    } else {
        size_t pos = 0;
        while (true) {
            size_t found = src.find(d, pos);
            if (found == std::string::npos) {
                parts.push_back({s.data + pos, static_cast<int64_t>(src.size() - pos)});
                break;
            }
            parts.push_back({s.data + pos, static_cast<int64_t>(found - pos)});
            pos = found + d.size();
        }
    }
    F1uxStr* arr = static_cast<F1uxStr*>(
        f1ux_arena_alloc_aligned(arena, parts.size() * sizeof(F1uxStr), 8));
    if (!arr) return {nullptr, 0};
    std::memcpy(arr, parts.data(), parts.size() * sizeof(F1uxStr));
    return {arr, static_cast<int64_t>(parts.size())};
}

int64_t f1ux_str_parse_i64(F1uxStr s) {
    if (!s.data || s.len <= 0) return 0;
    std::string tmp(s.data, static_cast<size_t>(s.len));
    return std::strtoll(tmp.c_str(), nullptr, 10);
}

float f1ux_str_parse_f32(F1uxStr s) {
    if (!s.data || s.len <= 0) return 0.0f;
    std::string tmp(s.data, static_cast<size_t>(s.len));
    return std::strtof(tmp.c_str(), nullptr);
}

static F1uxStr alloc_arena_str(const char* src, int64_t len, F1uxArena* arena) {
    if (!arena || len < 0) return {nullptr, 0};
    char* buf = static_cast<char*>(f1ux_arena_alloc_aligned(arena, static_cast<size_t>(len) + 1, 1));
    if (!buf) return {nullptr, 0};
    if (len > 0 && src) std::memcpy(buf, src, static_cast<size_t>(len));
    buf[len] = '\0';
    return {buf, len};
}

F1uxStr f1ux_str_from_i64(int64_t val, F1uxArena* arena) {
    char tmp[64];
    int n = std::snprintf(tmp, sizeof(tmp), "%lld", static_cast<long long>(val));
    if (n < 0) n = 0;
    return alloc_arena_str(tmp, static_cast<int64_t>(n), arena);
}

F1uxStr f1ux_str_from_f32(float val, int32_t precision, F1uxArena* arena) {
    if (precision < 0) precision = 0;
    if (precision > 16) precision = 16;
    char fmt[16];
    std::snprintf(fmt, sizeof(fmt), "%%.%df", precision);
    char tmp[128];
    int n = std::snprintf(tmp, sizeof(tmp), fmt, static_cast<double>(val));
    if (n < 0) n = 0;
    return alloc_arena_str(tmp, static_cast<int64_t>(n), arena);
}

F1uxStr f1ux_strings_concat(F1uxStr a, F1uxStr b, F1uxArena* arena) {
    if (!arena) return {nullptr, 0};
    const int64_t la = (a.data && a.len > 0) ? a.len : 0;
    const int64_t lb = (b.data && b.len > 0) ? b.len : 0;
    const int64_t total = la + lb;
    char* buf = static_cast<char*>(f1ux_arena_alloc_aligned(arena, static_cast<size_t>(total) + 1, 1));
    if (!buf) return {nullptr, 0};
    if (la > 0) std::memcpy(buf, a.data, static_cast<size_t>(la));
    if (lb > 0) std::memcpy(buf + la, b.data, static_cast<size_t>(lb));
    buf[total] = '\0';
    return {buf, total};
}

} // extern "C"
