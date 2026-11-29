#include "f1ux_runtime.h"

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

enum class JsonKind : int32_t {
    Null = 0,
    Bool = 1,
    Int  = 2,
    Float = 3,
    Str  = 4,
    Array = 5,
    Object = 6
};

struct JsonKV {
    const char*  key;
    int64_t      key_len;
    F1uxJsonVal* val;
};

struct F1uxJsonVal {
    JsonKind      kind;
    bool          bval;
    int64_t       ival;
    double        fval;
    F1uxStr       sval;
    F1uxJsonVal** elems;
    JsonKV*       pairs;
    int64_t       len;
};

namespace {

static char* arena_strdup(F1uxArena* arena, const char* s, size_t len) {
    char* dst = static_cast<char*>(f1ux_arena_alloc_aligned(arena, len + 1, 1));
    if (!dst) return nullptr;
    if (len > 0) std::memcpy(dst, s, len);
    dst[len] = '\0';
    return dst;
}

static F1uxJsonVal* alloc_val(F1uxArena* arena, JsonKind kind) {
    auto* v = static_cast<F1uxJsonVal*>(f1ux_arena_alloc_aligned(arena, sizeof(F1uxJsonVal), alignof(F1uxJsonVal)));
    if (!v) return nullptr;
    std::memset(v, 0, sizeof(F1uxJsonVal));
    v->kind = kind;
    return v;
}

class JsonParser {
public:
    JsonParser(const char* p, size_t n, F1uxArena* arena)
        : cur_(p), end_(p + n), arena_(arena) {}

    F1uxJsonVal* parse() {
        skip_ws();
        F1uxJsonVal* v = parse_value(0);
        if (!v) return nullptr;
        skip_ws();
        if (cur_ != end_) {
            f1ux_set_last_error("json.parse: trailing characters after root value");
            return nullptr;
        }
        return v;
    }

private:
    const char* cur_;
    const char* end_;
    F1uxArena*  arena_;

    void skip_ws() {
        while (cur_ < end_) {
            const char c = *cur_;
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                ++cur_;
            } else {
                break;
            }
        }
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp <= 0x7F) {
            out.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FF) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp <= 0xFFFF) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (end_ - cur_ < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = cur_[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        cur_ += 4;
        out = v;
        return true;
    }

    bool parse_string(F1uxStr& out) {
        if (cur_ >= end_ || *cur_ != '"') {
            f1ux_set_last_error("json.parse: expected '\"'");
            return false;
        }
        ++cur_;
        std::string buf;
        while (cur_ < end_) {
            const char c = *cur_++;
            if (c == '"') {
                char* s = arena_strdup(arena_, buf.data(), buf.size());
                if (!s) {
                    f1ux_set_last_error("json.parse: out of arena memory");
                    return false;
                }
                out.data = s;
                out.len  = static_cast<int64_t>(buf.size());
                return true;
            }
            if (c == '\\') {
                if (cur_ >= end_) {
                    f1ux_set_last_error("json.parse: unterminated escape");
                    return false;
                }
                const char esc = *cur_++;
                switch (esc) {
                    case '"':  buf.push_back('"'); break;
                    case '\\': buf.push_back('\\'); break;
                    case '/':  buf.push_back('/'); break;
                    case 'b':  buf.push_back('\b'); break;
                    case 'f':  buf.push_back('\f'); break;
                    case 'n':  buf.push_back('\n'); break;
                    case 'r':  buf.push_back('\r'); break;
                    case 't':  buf.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) {
                            f1ux_set_last_error("json.parse: invalid \\uXXXX escape");
                            return false;
                        }
                        if (cp >= 0xD800 && cp <= 0xDBFF && (end_ - cur_ >= 2) && cur_[0] == '\\' && cur_[1] == 'u') {
                            cur_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo) || lo < 0xDC00 || lo > 0xDFFF) {
                                f1ux_set_last_error("json.parse: invalid surrogate pair");
                                return false;
                            }
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                        append_utf8(buf, cp);
                        break;
                    }
                    default:
                        f1ux_set_last_error("json.parse: unknown escape sequence");
                        return false;
                }
            } else {
                buf.push_back(c);
            }
        }
        f1ux_set_last_error("json.parse: unterminated string");
        return false;
    }

    F1uxJsonVal* parse_number() {
        const char* start = cur_;
        bool is_float = false;
        if (*cur_ == '-') ++cur_;
        if (cur_ >= end_ || (!std::isdigit(static_cast<unsigned char>(*cur_)))) {
            f1ux_set_last_error("json.parse: invalid number");
            return nullptr;
        }
        while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        if (cur_ < end_ && *cur_ == '.') {
            is_float = true;
            ++cur_;
            if (cur_ >= end_ || !std::isdigit(static_cast<unsigned char>(*cur_))) {
                f1ux_set_last_error("json.parse: invalid fraction in number");
                return nullptr;
            }
            while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        }
        if (cur_ < end_ && (*cur_ == 'e' || *cur_ == 'E')) {
            is_float = true;
            ++cur_;
            if (cur_ < end_ && (*cur_ == '+' || *cur_ == '-')) ++cur_;
            if (cur_ >= end_ || !std::isdigit(static_cast<unsigned char>(*cur_))) {
                f1ux_set_last_error("json.parse: invalid exponent in number");
                return nullptr;
            }
            while (cur_ < end_ && std::isdigit(static_cast<unsigned char>(*cur_))) ++cur_;
        }
        std::string tmp(start, static_cast<size_t>(cur_ - start));
        if (is_float) {
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Float);
            if (!v) return nullptr;
            v->fval = std::strtod(tmp.c_str(), nullptr);
            v->ival = static_cast<int64_t>(v->fval);
            return v;
        } else {
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Int);
            if (!v) return nullptr;
            v->ival = std::strtoll(tmp.c_str(), nullptr, 10);
            v->fval = static_cast<double>(v->ival);
            return v;
        }
    }

    F1uxJsonVal* parse_value(int depth) {
        if (depth > 128) {
            f1ux_set_last_error("json.parse: max nesting depth (128) exceeded");
            return nullptr;
        }
        skip_ws();
        if (cur_ >= end_) {
            f1ux_set_last_error("json.parse: unexpected end of input");
            return nullptr;
        }
        const char c = *cur_;
        if (c == '"') {
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Str);
            if (!v || !parse_string(v->sval)) return nullptr;
            return v;
        }
        if (c == '{') {
            ++cur_;
            skip_ws();
            std::vector<JsonKV> kvs;
            if (cur_ < end_ && *cur_ == '}') {
                ++cur_;
            } else {
                while (true) {
                    skip_ws();
                    F1uxStr key{};
                    if (!parse_string(key)) return nullptr;
                    skip_ws();
                    if (cur_ >= end_ || *cur_ != ':') {
                        f1ux_set_last_error("json.parse: expected ':' after object key");
                        return nullptr;
                    }
                    ++cur_;
                    F1uxJsonVal* val = parse_value(depth + 1);
                    if (!val) return nullptr;
                    kvs.push_back({key.data, key.len, val});
                    skip_ws();
                    if (cur_ < end_ && *cur_ == ',') {
                        ++cur_;
                        continue;
                    }
                    if (cur_ < end_ && *cur_ == '}') {
                        ++cur_;
                        break;
                    }
                    f1ux_set_last_error("json.parse: expected ',' or '}' in object");
                    return nullptr;
                }
            }
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Object);
            if (!v) return nullptr;
            v->len = static_cast<int64_t>(kvs.size());
            if (!kvs.empty()) {
                v->pairs = static_cast<JsonKV*>(
                    f1ux_arena_alloc_aligned(arena_, kvs.size() * sizeof(JsonKV), alignof(JsonKV)));
                if (!v->pairs) return nullptr;
                std::memcpy(v->pairs, kvs.data(), kvs.size() * sizeof(JsonKV));
            }
            return v;
        }
        if (c == '[') {
            ++cur_;
            skip_ws();
            std::vector<F1uxJsonVal*> elems;
            if (cur_ < end_ && *cur_ == ']') {
                ++cur_;
            } else {
                while (true) {
                    F1uxJsonVal* elem = parse_value(depth + 1);
                    if (!elem) return nullptr;
                    elems.push_back(elem);
                    skip_ws();
                    if (cur_ < end_ && *cur_ == ',') {
                        ++cur_;
                        continue;
                    }
                    if (cur_ < end_ && *cur_ == ']') {
                        ++cur_;
                        break;
                    }
                    f1ux_set_last_error("json.parse: expected ',' or ']' in array");
                    return nullptr;
                }
            }
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Array);
            if (!v) return nullptr;
            v->len = static_cast<int64_t>(elems.size());
            if (!elems.empty()) {
                v->elems = static_cast<F1uxJsonVal**>(
                    f1ux_arena_alloc_aligned(arena_, elems.size() * sizeof(F1uxJsonVal*), alignof(F1uxJsonVal*)));
                if (!v->elems) return nullptr;
                std::memcpy(v->elems, elems.data(), elems.size() * sizeof(F1uxJsonVal*));
            }
            return v;
        }
        if (c == 't' && (end_ - cur_ >= 4) && std::memcmp(cur_, "true", 4) == 0) {
            cur_ += 4;
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Bool);
            if (v) v->bval = true;
            return v;
        }
        if (c == 'f' && (end_ - cur_ >= 5) && std::memcmp(cur_, "false", 5) == 0) {
            cur_ += 5;
            F1uxJsonVal* v = alloc_val(arena_, JsonKind::Bool);
            if (v) v->bval = false;
            return v;
        }
        if (c == 'n' && (end_ - cur_ >= 4) && std::memcmp(cur_, "null", 4) == 0) {
            cur_ += 4;
            return alloc_val(arena_, JsonKind::Null);
        }
        if (c == '-' || std::isdigit(static_cast<unsigned char>(c))) {
            return parse_number();
        }
        f1ux_set_last_error("json.parse: unexpected token");
        return nullptr;
    }
};

} // namespace

extern "C" {

F1uxJsonVal* f1ux_json_parse(F1uxStr text, F1uxArena* arena) {
    if (!arena || !text.data || text.len <= 0) {
        f1ux_set_last_error("json.parse: empty input or null arena");
        return nullptr;
    }
    JsonParser p(text.data, static_cast<size_t>(text.len), arena);
    return p.parse();
}

bool f1ux_json_is_valid(const F1uxJsonVal* val) {
    return val != nullptr;
}

F1uxJsonVal* f1ux_json_get(const F1uxJsonVal* obj, const char* key) {
    if (!obj || obj->kind != JsonKind::Object || !key) return nullptr;
    const size_t klen = std::strlen(key);
    for (int64_t i = 0; i < obj->len; ++i) {
        if (static_cast<size_t>(obj->pairs[i].key_len) == klen &&
            std::memcmp(obj->pairs[i].key, key, klen) == 0) {
            return obj->pairs[i].val;
        }
    }
    return nullptr;
}

bool f1ux_json_has(const F1uxJsonVal* obj, const char* key) {
    return f1ux_json_get(obj, key) != nullptr;
}

F1uxStr f1ux_json_as_str(const F1uxJsonVal* val) {
    if (!val || val->kind != JsonKind::Str) return F1uxStr{"", 0};
    return val->sval;
}

int64_t f1ux_json_as_i64(const F1uxJsonVal* val) {
    if (!val) return 0;
    if (val->kind == JsonKind::Int || val->kind == JsonKind::Float) return val->ival;
    if (val->kind == JsonKind::Bool) return val->bval ? 1 : 0;
    return 0;
}

double f1ux_json_as_f64(const F1uxJsonVal* val) {
    if (!val) return 0.0;
    if (val->kind == JsonKind::Float || val->kind == JsonKind::Int) return val->fval;
    return 0.0;
}

bool f1ux_json_as_bool(const F1uxJsonVal* val) {
    if (!val) return false;
    if (val->kind == JsonKind::Bool) return val->bval;
    if (val->kind == JsonKind::Int) return val->ival != 0;
    return false;
}

F1uxStr f1ux_json_get_str(const F1uxJsonVal* obj, const char* key) {
    return f1ux_json_as_str(f1ux_json_get(obj, key));
}

int64_t f1ux_json_get_i64(const F1uxJsonVal* obj, const char* key) {
    return f1ux_json_as_i64(f1ux_json_get(obj, key));
}

double f1ux_json_get_f64(const F1uxJsonVal* obj, const char* key) {
    return f1ux_json_as_f64(f1ux_json_get(obj, key));
}

bool f1ux_json_get_bool(const F1uxJsonVal* obj, const char* key) {
    return f1ux_json_as_bool(f1ux_json_get(obj, key));
}

int64_t f1ux_json_len(const F1uxJsonVal* val) {
    if (!val) return 0;
    if (val->kind == JsonKind::Array || val->kind == JsonKind::Object) return val->len;
    return 0;
}

F1uxJsonVal* f1ux_json_elem(const F1uxJsonVal* arr, int64_t idx) {
    if (!arr || arr->kind != JsonKind::Array || idx < 0 || idx >= arr->len) return nullptr;
    return arr->elems[idx];
}

} // extern "C"
