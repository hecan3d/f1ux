#include "backend/codegen.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <sstream>
#include <unordered_set>

namespace fs = std::filesystem;

namespace f1ux {

F1uxType F1uxType::make(TypeKind k) {
    F1uxType t;
    t.kind = k;
    return t;
}

F1uxType F1uxType::make_ptr(const F1uxType& inner) {
    F1uxType t;
    t.kind    = TypeKind::Ptr;
    t.pointee = std::make_shared<F1uxType>(inner);
    return t;
}

F1uxType F1uxType::make_tensor(std::vector<int64_t> dims) {
    F1uxType t;
    t.kind        = TypeKind::Tensor;
    t.tensor_dims = std::move(dims);
    return t;
}

F1uxType F1uxType::make_array(const F1uxType& elem, int64_t len) {
    F1uxType t;
    t.kind      = TypeKind::Array;
    t.elem_type = std::make_shared<F1uxType>(elem);
    t.array_len = len;
    return t;
}

F1uxType F1uxType::make_slice(const F1uxType& elem) {
    F1uxType t;
    t.kind      = TypeKind::Slice;
    t.elem_type = std::make_shared<F1uxType>(elem);
    return t;
}

F1uxType F1uxType::make_list(const F1uxType& elem) {
    F1uxType t;
    t.kind      = TypeKind::List;
    t.elem_type = std::make_shared<F1uxType>(elem);
    return t;
}

F1uxType F1uxType::make_fn(std::vector<F1uxType> params, const F1uxType& ret) {
    F1uxType t;
    t.kind      = TypeKind::FnPtr;
    t.fn_params = std::move(params);
    t.fn_ret    = std::make_shared<F1uxType>(ret);
    return t;
}

bool F1uxType::is_float() const {
    return kind == TypeKind::F32 || kind == TypeKind::F64;
}

bool F1uxType::is_integer() const {
    return is_signed_int() || is_unsigned_int() || kind == TypeKind::Bool;
}

bool F1uxType::is_signed_int() const {
    return kind == TypeKind::I8 || kind == TypeKind::I16 ||
           kind == TypeKind::I32 || kind == TypeKind::I64;
}

bool F1uxType::is_unsigned_int() const {
    return kind == TypeKind::U8 || kind == TypeKind::U16 ||
           kind == TypeKind::U32 || kind == TypeKind::U64;
}

bool F1uxType::is_aggregate() const {
    return kind == TypeKind::Str || kind == TypeKind::Vec2 ||
           kind == TypeKind::Vec3 || kind == TypeKind::Vec4 ||
           kind == TypeKind::Mat4 || kind == TypeKind::Struct ||
           kind == TypeKind::Array || kind == TypeKind::Slice ||
           kind == TypeKind::Enum;
}

int64_t F1uxType::size_bytes() const {
    switch (kind) {
        case TypeKind::Void:   return 0;
        case TypeKind::Bool:
        case TypeKind::I8:
        case TypeKind::U8:     return 1;
        case TypeKind::I16:
        case TypeKind::U16:    return 2;
        case TypeKind::I32:
        case TypeKind::U32:
        case TypeKind::F32:    return 4;
        case TypeKind::I64:
        case TypeKind::U64:
        case TypeKind::F64:
        case TypeKind::Ptr:
        case TypeKind::FnPtr:
        case TypeKind::List:
        case TypeKind::Tensor: return 8;
        case TypeKind::Vec2:   return 8;
        case TypeKind::Vec3:   return 12;
        case TypeKind::Str:
        case TypeKind::Slice:
        case TypeKind::Vec4:   return 16;
        case TypeKind::Mat4:   return 64;
        case TypeKind::Struct:
        case TypeKind::Enum:   return (struct_size > 0) ? struct_size : 8;
        case TypeKind::Array:  return elem_type ? (elem_type->size_bytes() * array_len) : 0;
    }
    return 8;
}

int64_t F1uxType::align_bytes() const {
    switch (kind) {
        case TypeKind::Void:
        case TypeKind::Bool:
        case TypeKind::I8:
        case TypeKind::U8:     return 1;
        case TypeKind::I16:
        case TypeKind::U16:    return 2;
        case TypeKind::I32:
        case TypeKind::U32:
        case TypeKind::F32:
        case TypeKind::Vec2:
        case TypeKind::Vec3:
        case TypeKind::Vec4:
        case TypeKind::Mat4:   return 4;
        case TypeKind::I64:
        case TypeKind::U64:
        case TypeKind::F64:
        case TypeKind::Ptr:
        case TypeKind::FnPtr:
        case TypeKind::List:
        case TypeKind::Str:
        case TypeKind::Slice:
        case TypeKind::Tensor: return 8;
        case TypeKind::Struct:
        case TypeKind::Enum:   return (struct_align > 0) ? struct_align : 8;
        case TypeKind::Array:  return elem_type ? elem_type->align_bytes() : 8;
    }
    return 8;
}

std::string F1uxType::to_string() const {
    switch (kind) {
        case TypeKind::Void:   return "void";
        case TypeKind::I8:     return "i8";
        case TypeKind::I16:    return "i16";
        case TypeKind::I32:    return "i32";
        case TypeKind::I64:    return "i64";
        case TypeKind::U8:     return "u8";
        case TypeKind::U16:    return "u16";
        case TypeKind::U32:    return "u32";
        case TypeKind::U64:    return "u64";
        case TypeKind::F32:    return "f32";
        case TypeKind::F64:    return "f64";
        case TypeKind::Bool:   return "bool";
        case TypeKind::Str:    return "str";
        case TypeKind::Vec2:   return "vec2";
        case TypeKind::Vec3:   return "vec3";
        case TypeKind::Vec4:   return "vec4";
        case TypeKind::Mat4:   return "mat4";
        case TypeKind::Ptr:    return "ptr[" + (pointee ? pointee->to_string() : "void") + "]";
        case TypeKind::Tensor: {
            std::string s = "tensor[f32";
            for (int64_t d : tensor_dims) {
                s += ", " + std::to_string(d);
            }
            return s + "]";
        }
        case TypeKind::Struct: return struct_name.empty() ? "struct" : struct_name;
        case TypeKind::Enum:   return struct_name.empty() ? "enum" : struct_name;
        case TypeKind::Array:
            return "arr[" + (elem_type ? elem_type->to_string() : "i64") + ", " +
                   std::to_string(array_len) + "]";
        case TypeKind::Slice:
            return "slice[" + (elem_type ? elem_type->to_string() : "i64") + "]";
        case TypeKind::List:
            return "list[" + (elem_type ? elem_type->to_string() : "i64") + "]";
        case TypeKind::FnPtr: {
            std::string s = "fn(";
            for (size_t i = 0; i < fn_params.size(); ++i) {
                if (i > 0) s += ", ";
                s += fn_params[i].to_string();
            }
            s += ")";
            if (fn_ret && fn_ret->kind != TypeKind::Void) {
                s += " -> " + fn_ret->to_string();
            }
            return s;
        }
    }
    return "unknown";
}

namespace {

enum class TokKind {
    Eof,
    Newline,
    Indent,
    Dedent,
    Ident,
    IntLit,
    FloatLit,
    StrLit,
    LParen, RParen,
    LBracket, RBracket,
    LBrace, RBrace,
    Comma, Colon, Dot, DotDot, DotDotEq, Arrow, Ellipsis,
    Assign, PlusEq, MinusEq, StarEq, SlashEq, PercentEq,
    Plus, Minus, Star, StarStar, Slash, Percent, At,
    Eq, Neq, Lt, Le, Gt, Ge, Shl, Shr,
    Amp, Pipe, Caret, Tilde, Bang,
    KwFn, KwDef, KwUi, KwInline, KwStruct, KwEnum, KwMatch, KwDefer, KwAsm, KwExtern, KwImport, KwLet, KwConst,
    KwIf, KwElif, KwElse, KwWhile, KwFor, KwIn, KwRange, KwStep,
    KwBreak, KwContinue, KwPass, KwReturn,
    KwAnd, KwOr, KwNot, KwTrue, KwFalse, KwAs
};

struct Token {
    TokKind     kind = TokKind::Eof;
    std::string text;
    int64_t     int_val    = 0;
    double      float_val  = 0.0;
    bool        has_suffix = false;
    F1uxType    suffix_type;
    int         line       = 1;
    int         col        = 1;
};

TokKind lookup_keyword(const std::string& id) {
    if (id == "fn")       return TokKind::KwFn;
    if (id == "def")      return TokKind::KwDef;
    if (id == "ui")       return TokKind::KwUi;
    if (id == "inline")   return TokKind::KwInline;
    if (id == "struct")   return TokKind::KwStruct;
    if (id == "enum")     return TokKind::KwEnum;
    if (id == "match")    return TokKind::KwMatch;
    if (id == "defer")    return TokKind::KwDefer;
    if (id == "asm")      return TokKind::KwAsm;
    if (id == "extern")   return TokKind::KwExtern;
    if (id == "import")   return TokKind::KwImport;
    if (id == "let")      return TokKind::KwLet;
    if (id == "const")    return TokKind::KwConst;
    if (id == "if")       return TokKind::KwIf;
    if (id == "elif")     return TokKind::KwElif;
    if (id == "else")     return TokKind::KwElse;
    if (id == "while")    return TokKind::KwWhile;
    if (id == "for")      return TokKind::KwFor;
    if (id == "in")       return TokKind::KwIn;
    if (id == "range")    return TokKind::KwRange;
    if (id == "step")     return TokKind::KwStep;
    if (id == "break")    return TokKind::KwBreak;
    if (id == "continue") return TokKind::KwContinue;
    if (id == "pass")     return TokKind::KwPass;
    if (id == "return")   return TokKind::KwReturn;
    if (id == "and")      return TokKind::KwAnd;
    if (id == "or")       return TokKind::KwOr;
    if (id == "not")      return TokKind::KwNot;
    if (id == "true" || id == "True")   return TokKind::KwTrue;
    if (id == "false" || id == "False") return TokKind::KwFalse;
    if (id == "as")       return TokKind::KwAs;
    return TokKind::Ident;
}

bool parse_numeric_suffix(const std::string& sfx, F1uxType& out) {
    if (sfx == "u8")  { out = F1uxType::make(TypeKind::U8);  return true; }
    if (sfx == "u16") { out = F1uxType::make(TypeKind::U16); return true; }
    if (sfx == "u32") { out = F1uxType::make(TypeKind::U32); return true; }
    if (sfx == "u64") { out = F1uxType::make(TypeKind::U64); return true; }
    if (sfx == "i8")  { out = F1uxType::make(TypeKind::I8);  return true; }
    if (sfx == "i16") { out = F1uxType::make(TypeKind::I16); return true; }
    if (sfx == "i32") { out = F1uxType::make(TypeKind::I32); return true; }
    if (sfx == "i64") { out = F1uxType::make(TypeKind::I64); return true; }
    if (sfx == "f32") { out = F1uxType::make(TypeKind::F32); return true; }
    if (sfx == "f64") { out = F1uxType::make(TypeKind::F64); return true; }
    return false;
}

bool lex_source(const std::string& src,
                std::vector<Token>& out_tokens_vec,
                std::string& out_error,
                const std::string& filename = "<input>",
                const DiagnosticEngine* diag = nullptr) {
    out_tokens_vec.clear();
    struct TokSink {
        std::vector<Token>& vec;
        int cur_col = 1;
        void push_back(Token t) {
            if (t.col == 1 && cur_col > 1) t.col = cur_col;
            vec.push_back(std::move(t));
        }
        bool empty() const { return vec.empty(); }
        const Token& back() const { return vec.back(); }
    } out_tokens{out_tokens_vec, 1};

    std::vector<int> indent_stack = {0};
    int paren_depth = 0;

    size_t i          = 0;
    size_t line_start = 0;
    int    ln         = 1;
    bool   at_line_start = true;

    auto fmt_lex_err = [&](int line, int col, const std::string& msg) {
        if (diag) return diag->format("E001", filename, line, col, 1, msg);
        return filename + ":" + std::to_string(line) + ":" + std::to_string(col) + ": " + msg;
    };

    while (i < src.size()) {
        out_tokens.cur_col = static_cast<int>(i - line_start) + 1;
        if (at_line_start && paren_depth == 0) {
            int spaces = 0;
            size_t j = i;
            while (j < src.size() && (src[j] == ' ' || src[j] == '\t')) {
                spaces += (src[j] == '\t') ? 4 : 1;
                ++j;
            }
            if (j < src.size() && (src[j] == '\r' || src[j] == '\n')) {
                if (src[j] == '\r') ++j;
                if (j < src.size() && src[j] == '\n') ++j;
                i = j;
                line_start = i;
                ++ln;
                continue;
            }
            if (j < src.size() && (src[j] == '#' || (src[j] == '/' && j + 1 < src.size() && src[j + 1] == '/'))) {
                while (j < src.size() && src[j] != '\n') ++j;
                if (j < src.size() && src[j] == '\n') ++j;
                i = j;
                line_start = i;
                ++ln;
                continue;
            }
            if (j >= src.size()) {
                i = j;
                break;
            }

            i = j;
            out_tokens.cur_col = static_cast<int>(i - line_start) + 1;
            at_line_start = false;

            const int cur_indent = indent_stack.back();
            if (spaces > cur_indent) {
                indent_stack.push_back(spaces);
                out_tokens.push_back({TokKind::Indent, "", 0, 0.0, false, {}, ln});
            } else if (spaces < cur_indent) {
                while (!indent_stack.empty() && indent_stack.back() > spaces) {
                    indent_stack.pop_back();
                    out_tokens.push_back({TokKind::Dedent, "", 0, 0.0, false, {}, ln});
                }
                if (indent_stack.empty() || indent_stack.back() != spaces) {
                    out_error = fmt_lex_err(ln, out_tokens.cur_col, "Indentation error");
                    return false;
                }
            }
        }

        const char c = src[i];
        if (c == ' ' || c == '\t' || c == '\r') {
            ++i;
            continue;
        }
        if (c == '\n') {
            ++i;
            line_start = i;
            if (paren_depth == 0) {
                if (out_tokens.empty() || out_tokens.back().kind != TokKind::Newline) {
                    out_tokens.push_back({TokKind::Newline, "\n", 0, 0.0, false, {}, ln});
                }
                at_line_start = true;
            }
            ++ln;
            continue;
        }
        if (c == '#' || (c == '/' && i + 1 < src.size() && src[i + 1] == '/')) {
            while (i < src.size() && src[i] != '\n') ++i;
            continue;
        }

        if (c == '"') {
            ++i;
            std::string val;
            while (i < src.size() && src[i] != '"') {
                if (src[i] == '\\' && i + 1 < src.size()) {
                    const char esc = src[i + 1];
                    if (esc == 'n')  { val.push_back('\n'); i += 2; continue; }
                    if (esc == 'r')  { val.push_back('\r'); i += 2; continue; }
                    if (esc == 't')  { val.push_back('\t'); i += 2; continue; }
                    if (esc == '0')  { val.push_back('\0'); i += 2; continue; }
                    if (esc == '\\') { val.push_back('\\'); i += 2; continue; }
                    if (esc == '"')  { val.push_back('"');  i += 2; continue; }
                }
                if (src[i] == '\n') ++ln;
                val.push_back(src[i++]);
            }
            if (i >= src.size() || src[i] != '"') {
                out_error = fmt_lex_err(ln, out_tokens.cur_col, "Unterminated string literal");
                return false;
            }
            ++i;
            out_tokens.push_back({TokKind::StrLit, val, 0, 0.0, false, {}, ln});
            continue;
        }

        if (std::isdigit(static_cast<unsigned char>(c))) {
            std::string clean_num;
            bool is_float = false;
            if (c == '0' && i + 1 < src.size() && (src[i + 1] == 'x' || src[i + 1] == 'X')) {
                clean_num += "0x";
                i += 2;
                while (i < src.size() && (std::isxdigit(static_cast<unsigned char>(src[i])) ||
                       (src[i] == '_' && i + 1 < src.size() && std::isxdigit(static_cast<unsigned char>(src[i + 1]))))) {
                    if (src[i] != '_') clean_num.push_back(src[i]);
                    ++i;
                }
            } else {
                while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) ||
                       (src[i] == '_' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1]))))) {
                    if (src[i] != '_') clean_num.push_back(src[i]);
                    ++i;
                }
                if (i < src.size() && src[i] == '.' && i + 1 < src.size() &&
                    std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                    is_float = true;
                    clean_num.push_back('.');
                    ++i;
                    while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) ||
                           (src[i] == '_' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1]))))) {
                        if (src[i] != '_') clean_num.push_back(src[i]);
                        ++i;
                    }
                }
                if (i < src.size() && (src[i] == 'e' || src[i] == 'E')) {
                    is_float = true;
                    clean_num.push_back(src[i++]);
                    if (i < src.size() && (src[i] == '+' || src[i] == '-')) clean_num.push_back(src[i++]);
                    while (i < src.size() && (std::isdigit(static_cast<unsigned char>(src[i])) ||
                           (src[i] == '_' && i + 1 < src.size() && std::isdigit(static_cast<unsigned char>(src[i + 1]))))) {
                        if (src[i] != '_') clean_num.push_back(src[i]);
                        ++i;
                    }
                }
            }

            bool has_sfx = false;
            F1uxType sfx_type;
            if (i + 1 < src.size() && src[i] == '_' && std::isalpha(static_cast<unsigned char>(src[i + 1]))) {
                const size_t sfx_start = i + 1;
                size_t j = sfx_start;
                while (j < src.size() && std::isalnum(static_cast<unsigned char>(src[j]))) ++j;
                const std::string sfx = src.substr(sfx_start, j - sfx_start);
                if (parse_numeric_suffix(sfx, sfx_type)) {
                    has_sfx = true;
                    i = j;
                    if (sfx_type.is_float()) is_float = true;
                }
            }

            if (is_float) {
                Token tok{TokKind::FloatLit, clean_num, 0, std::stod(clean_num), has_sfx, sfx_type, ln};
                out_tokens.push_back(std::move(tok));
            } else {
                const uint64_t uval = std::stoull(clean_num, nullptr, 0);
                Token tok{TokKind::IntLit, clean_num, static_cast<int64_t>(uval), 0.0, has_sfx, sfx_type, ln};
                out_tokens.push_back(std::move(tok));
            }
            continue;
        }

        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            const size_t start = i;
            while (i < src.size() && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) {
                ++i;
            }
            const std::string id = src.substr(start, i - start);
            out_tokens.push_back({lookup_keyword(id), id, 0, 0.0, false, {}, ln});
            continue;
        }

        const char n  = (i + 1 < src.size()) ? src[i + 1] : '\0';
        const char n2 = (i + 2 < src.size()) ? src[i + 2] : '\0';
        if (c == '.' && n == '.' && n2 == '.') {
            out_tokens.push_back({TokKind::Ellipsis, "...", 0, 0.0, false, {}, ln}); i += 3; continue;
        }
        if (c == '.' && n == '.' && n2 == '=') {
            out_tokens.push_back({TokKind::DotDotEq, "..=", 0, 0.0, false, {}, ln}); i += 3; continue;
        }
        if (c == '.' && n == '.') {
            out_tokens.push_back({TokKind::DotDot, "..", 0, 0.0, false, {}, ln}); i += 2; continue;
        }
        if (c == '*' && n == '*') { out_tokens.push_back({TokKind::StarStar, "**", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '<' && n == '<') { out_tokens.push_back({TokKind::Shl,      "<<", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '>' && n == '>') { out_tokens.push_back({TokKind::Shr,      ">>", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '+' && n == '=') { out_tokens.push_back({TokKind::PlusEq,   "+=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '-' && n == '=') { out_tokens.push_back({TokKind::MinusEq,  "-=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '*' && n == '=') { out_tokens.push_back({TokKind::StarEq,   "*=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '/' && n == '=') { out_tokens.push_back({TokKind::SlashEq,  "/=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '%' && n == '=') { out_tokens.push_back({TokKind::PercentEq,"%=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '-' && n == '>') { out_tokens.push_back({TokKind::Arrow,    "->", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '=' && n == '=') { out_tokens.push_back({TokKind::Eq,       "==", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '!' && n == '=') { out_tokens.push_back({TokKind::Neq,      "!=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '<' && n == '=') { out_tokens.push_back({TokKind::Le,       "<=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '>' && n == '=') { out_tokens.push_back({TokKind::Ge,       ">=", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '&' && n == '&') { out_tokens.push_back({TokKind::KwAnd,    "&&", 0, 0.0, false, {}, ln}); i += 2; continue; }
        if (c == '|' && n == '|') { out_tokens.push_back({TokKind::KwOr,     "||", 0, 0.0, false, {}, ln}); i += 2; continue; }

        switch (c) {
            case '(': ++paren_depth; out_tokens.push_back({TokKind::LParen, "(", 0, 0.0, false, {}, ln}); break;
            case ')': paren_depth = std::max(0, paren_depth - 1); out_tokens.push_back({TokKind::RParen, ")", 0, 0.0, false, {}, ln}); break;
            case '[': ++paren_depth; out_tokens.push_back({TokKind::LBracket, "[", 0, 0.0, false, {}, ln}); break;
            case ']': paren_depth = std::max(0, paren_depth - 1); out_tokens.push_back({TokKind::RBracket, "]", 0, 0.0, false, {}, ln}); break;
            case '{': ++paren_depth; out_tokens.push_back({TokKind::LBrace, "{", 0, 0.0, false, {}, ln}); break;
            case '}': paren_depth = std::max(0, paren_depth - 1); out_tokens.push_back({TokKind::RBrace, "}", 0, 0.0, false, {}, ln}); break;
            case ',': out_tokens.push_back({TokKind::Comma,   ",", 0, 0.0, false, {}, ln}); break;
            case ':': out_tokens.push_back({TokKind::Colon,   ":", 0, 0.0, false, {}, ln}); break;
            case '.': out_tokens.push_back({TokKind::Dot,     ".", 0, 0.0, false, {}, ln}); break;
            case '=': out_tokens.push_back({TokKind::Assign,  "=", 0, 0.0, false, {}, ln}); break;
            case '+': out_tokens.push_back({TokKind::Plus,    "+", 0, 0.0, false, {}, ln}); break;
            case '-': out_tokens.push_back({TokKind::Minus,   "-", 0, 0.0, false, {}, ln}); break;
            case '*': out_tokens.push_back({TokKind::Star,    "*", 0, 0.0, false, {}, ln}); break;
            case '/': out_tokens.push_back({TokKind::Slash,   "/", 0, 0.0, false, {}, ln}); break;
            case '%': out_tokens.push_back({TokKind::Percent, "%", 0, 0.0, false, {}, ln}); break;
            case '@': out_tokens.push_back({TokKind::At,      "@", 0, 0.0, false, {}, ln}); break;
            case '<': out_tokens.push_back({TokKind::Lt,      "<", 0, 0.0, false, {}, ln}); break;
            case '>': out_tokens.push_back({TokKind::Gt,      ">", 0, 0.0, false, {}, ln}); break;
            case '&': out_tokens.push_back({TokKind::Amp,     "&", 0, 0.0, false, {}, ln}); break;
            case '|': out_tokens.push_back({TokKind::Pipe,    "|", 0, 0.0, false, {}, ln}); break;
            case '^': out_tokens.push_back({TokKind::Caret,   "^", 0, 0.0, false, {}, ln}); break;
            case '~': out_tokens.push_back({TokKind::Tilde,   "~", 0, 0.0, false, {}, ln}); break;
            case '!': out_tokens.push_back({TokKind::Bang,    "!", 0, 0.0, false, {}, ln}); break;
            default: {
                std::string msg = "Unexpected character '" + std::string(1, c) + "'";
                if (c == '{' || c == '}') {
                    msg += "\nHint: F1ux uses Python-style indentation with ':' instead of '{ }', and TypeName(...) for struct literals.";
                } else if (c == ';') {
                    msg += "\nHint: F1ux does not use semicolons; statements end with a newline.";
                }
                out_error = fmt_lex_err(ln, out_tokens.cur_col, msg);
                return false;
            }
        }
        ++i;
    }

    if (!out_tokens.empty() && out_tokens.back().kind != TokKind::Newline &&
        out_tokens.back().kind != TokKind::Dedent) {
        out_tokens.push_back({TokKind::Newline, "\n", 0, 0.0, false, {}, ln});
    }
    while (indent_stack.size() > 1) {
        indent_stack.pop_back();
        out_tokens.push_back({TokKind::Dedent, "", 0, 0.0, false, {}, ln});
    }
    out_tokens.push_back({TokKind::Eof, "", 0, 0.0, false, {}, ln});
    return true;
}

class Parser {
public:
    Parser(std::vector<Token> tokens,
           std::string filename,
           std::vector<std::string> include_dirs,
           std::unordered_set<std::string>& visited_files)
        : tokens_(std::move(tokens))
        , filename_(std::move(filename))
        , include_dirs_(std::move(include_dirs))
        , visited_files_(visited_files) {}

    void register_gfx3d_structs(ModuleAST& mod) {
        auto has_struct = [&](const std::string& nm) {
            for (const auto& s : mod.structs) if (s.name == nm) return true;
            return false;
        };
        auto mk_f32 = [](double v) -> std::unique_ptr<Expr> {
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::FloatLit;
            e->float_val = v;
            e->inferred_type = F1uxType::make(TypeKind::F32);
            return e;
        };
        auto mk_vec3 = [&](double x, double y, double z) -> std::unique_ptr<Expr> {
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::VecCtor;
            e->str_val = "vec3";
            e->inferred_type = F1uxType::make(TypeKind::Vec3);
            e->args.push_back(mk_f32(x));
            e->args.push_back(mk_f32(y));
            e->args.push_back(mk_f32(z));
            return e;
        };
        auto add_f = [](StructDecl& sd, const std::string& nm, const F1uxType& ty, std::unique_ptr<Expr> def, int64_t off) {
            StructField f;
            f.name = nm;
            f.type = ty;
            f.default_val = std::move(def);
            f.offset = off;
            sd.fields.push_back(std::move(f));
        };
        if (!has_struct("Camera")) {
            StructDecl cam;
            cam.name = "Camera";
            cam.align_bytes = 8;
            cam.size_bytes = 48;
            add_f(cam, "pos",    F1uxType::make(TypeKind::Vec3), nullptr, 0);
            add_f(cam, "target", F1uxType::make(TypeKind::Vec3), nullptr, 12);
            add_f(cam, "up",     F1uxType::make(TypeKind::Vec3), mk_vec3(0.0, 1.0, 0.0), 24);
            add_f(cam, "fov",    F1uxType::make(TypeKind::F32),  mk_f32(60.0), 36);
            add_f(cam, "near",   F1uxType::make(TypeKind::F32),  mk_f32(0.1), 40);
            add_f(cam, "far",    F1uxType::make(TypeKind::F32),  mk_f32(1000.0), 44);
            mod.structs.push_back(std::move(cam));
        }
        if (!has_struct("Mesh")) {
            StructDecl m;
            m.name = "Mesh";
            m.align_bytes = 8;
            m.size_bytes = 16;
            add_f(m, "vao",         F1uxType::make(TypeKind::U32), nullptr, 0);
            add_f(m, "vbo",         F1uxType::make(TypeKind::U32), nullptr, 4);
            add_f(m, "ebo",         F1uxType::make(TypeKind::U32), nullptr, 8);
            add_f(m, "index_count", F1uxType::make(TypeKind::I32), nullptr, 12);
            mod.structs.push_back(std::move(m));
        }
        if (!has_struct("Texture")) {
            StructDecl t;
            t.name = "Texture";
            t.align_bytes = 8;
            t.size_bytes = 12;
            add_f(t, "id",     F1uxType::make(TypeKind::U32), nullptr, 0);
            add_f(t, "width",  F1uxType::make(TypeKind::I32), nullptr, 4);
            add_f(t, "height", F1uxType::make(TypeKind::I32), nullptr, 8);
            mod.structs.push_back(std::move(t));
        }
        if (!has_struct("Shader")) {
            StructDecl s;
            s.name = "Shader";
            s.align_bytes = 8;
            s.size_bytes = 8;
            add_f(s, "program_id", F1uxType::make(TypeKind::U32), nullptr, 0);
            mod.structs.push_back(std::move(s));
        }
        if (!has_struct("SkinnedMesh")) {
            StructDecl sm;
            sm.name = "SkinnedMesh";
            sm.align_bytes = 8;
            sm.size_bytes = 24;
            add_f(sm, "handle",      F1uxType::make_ptr(F1uxType::make(TypeKind::Void)), nullptr, 0);
            add_f(sm, "vbo",         F1uxType::make(TypeKind::U32), nullptr, 8);
            add_f(sm, "ebo",         F1uxType::make(TypeKind::U32), nullptr, 12);
            add_f(sm, "index_count", F1uxType::make(TypeKind::I32), nullptr, 16);
            mod.structs.push_back(std::move(sm));
        }
    }

    void register_audio_structs(ModuleAST& mod) {
        auto has_struct = [&](const std::string& nm) {
            for (const auto& s : mod.structs) if (s.name == nm) return true;
            return false;
        };
        auto add_f = [&](StructDecl& sd, const std::string& fn, F1uxType ft, int64_t off) {
            StructField f;
            f.name = fn; f.type = std::move(ft); f.offset = off;
            sd.fields.push_back(std::move(f));
        };
        const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
        if (!has_struct("Sound")) {
            StructDecl s;
            s.name = "Sound"; s.align_bytes = 8; s.size_bytes = 8;
            add_f(s, "handle", ptr_t, 0);
            mod.structs.push_back(std::move(s));
        }
        if (!has_struct("Music")) {
            StructDecl m;
            m.name = "Music"; m.align_bytes = 8; m.size_bytes = 8;
            add_f(m, "handle", ptr_t, 0);
            mod.structs.push_back(std::move(m));
        }
    }

    void register_gfx_structs(ModuleAST& mod) {
        auto has_struct = [&](const std::string& nm) {
            for (const auto& s : mod.structs) if (s.name == nm) return true;
            return false;
        };
        auto mk_f32 = [](double v) -> std::unique_ptr<Expr> {
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::FloatLit; e->float_val = v;
            e->inferred_type = F1uxType::make(TypeKind::F32);
            return e;
        };
        auto add_f = [&](StructDecl& sd, const std::string& fn, F1uxType ft, std::unique_ptr<Expr> def, int64_t off) {
            StructField f;
            f.name = fn; f.type = std::move(ft); f.default_val = std::move(def); f.offset = off;
            sd.fields.push_back(std::move(f));
        };
        if (!has_struct("Texture2D")) {
            StructDecl t;
            t.name = "Texture2D"; t.align_bytes = 8; t.size_bytes = 16;
            add_f(t, "id",      F1uxType::make(TypeKind::U32), nullptr, 0);
            add_f(t, "view_id", F1uxType::make(TypeKind::U32), nullptr, 4);
            add_f(t, "width",   F1uxType::make(TypeKind::I32), nullptr, 8);
            add_f(t, "height",  F1uxType::make(TypeKind::I32), nullptr, 12);
            mod.structs.push_back(std::move(t));
        }
        if (!has_struct("Camera2D")) {
            StructDecl c;
            c.name = "Camera2D"; c.align_bytes = 8; c.size_bytes = 24;
            add_f(c, "target",   F1uxType::make(TypeKind::Vec2), nullptr, 0);
            add_f(c, "offset",   F1uxType::make(TypeKind::Vec2), nullptr, 8);
            add_f(c, "zoom",     F1uxType::make(TypeKind::F32), mk_f32(1.0), 16);
            add_f(c, "rotation", F1uxType::make(TypeKind::F32), mk_f32(0.0), 20);
            mod.structs.push_back(std::move(c));
        }
    }

    void register_math_structs(ModuleAST& mod) {
        auto has_struct = [&](const std::string& nm) {
            for (const auto& s : mod.structs) if (s.name == nm) return true;
            return false;
        };
        auto add_f = [&](StructDecl& sd, const std::string& fn, F1uxType ft, int64_t off) {
            StructField f;
            f.name = fn; f.type = std::move(ft); f.offset = off;
            sd.fields.push_back(std::move(f));
        };
        if (!has_struct("AABB")) {
            StructDecl s; s.name = "AABB"; s.align_bytes = 8; s.size_bytes = 24;
            add_f(s, "min", F1uxType::make(TypeKind::Vec3), 0);
            add_f(s, "max", F1uxType::make(TypeKind::Vec3), 12);
            mod.structs.push_back(std::move(s));
        }
        if (!has_struct("Sphere")) {
            StructDecl s; s.name = "Sphere"; s.align_bytes = 8; s.size_bytes = 16;
            add_f(s, "center", F1uxType::make(TypeKind::Vec3), 0);
            add_f(s, "radius", F1uxType::make(TypeKind::F32), 12);
            mod.structs.push_back(std::move(s));
        }
        if (!has_struct("Ray")) {
            StructDecl s; s.name = "Ray"; s.align_bytes = 8; s.size_bytes = 24;
            add_f(s, "origin", F1uxType::make(TypeKind::Vec3), 0);
            add_f(s, "dir",    F1uxType::make(TypeKind::Vec3), 12);
            mod.structs.push_back(std::move(s));
        }
        if (!has_struct("RayHit")) {
            StructDecl s; s.name = "RayHit"; s.align_bytes = 8; s.size_bytes = 32;
            add_f(s, "hit",      F1uxType::make(TypeKind::Bool), 0);
            add_f(s, "distance", F1uxType::make(TypeKind::F32),  4);
            add_f(s, "point",    F1uxType::make(TypeKind::Vec3), 8);
            add_f(s, "normal",   F1uxType::make(TypeKind::Vec3), 20);
            mod.structs.push_back(std::move(s));
        }
    }

    bool parse_module(ModuleAST& mod, std::string& err) {
        cur_mod_ = &mod;
        while (!at_end()) {
            skip_newlines();
            if (at_end()) {
                break;
            }
            bool        attr_exported = false;
            std::string attr_section;
            int64_t     attr_align    = 0;
            bool        attr_packed   = false;
            while (match(TokKind::At)) {
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected attribute name after '@'");
                    return false;
                }
                const std::string aname = advance().text;
                if (aname == "export" || aname == "no_mangle") {
                    attr_exported = true;
                } else if (aname == "packed") {
                    attr_packed = true;
                } else if (aname == "section") {
                    if (!match(TokKind::LParen) || !check(TokKind::StrLit)) {
                        err = error_at("Expected '@section(\"...\")'");
                        return false;
                    }
                    attr_section = advance().text;
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected ')' after @section(...)");
                        return false;
                    }
                } else if (aname == "align") {
                    if (!match(TokKind::LParen) || !check(TokKind::IntLit)) {
                        err = error_at("Expected '@align(N)' attribute");
                        return false;
                    }
                    attr_align = advance().int_val;
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected ')' after @align(N)");
                        return false;
                    }
                } else {
                    err = error_at("Unknown attribute '@" + aname + "'");
                    return false;
                }
                skip_newlines();
            }

            if (match(TokKind::KwStruct)) {
                if (!parse_struct_decl(mod, attr_align, attr_packed, err)) {
                    return false;
                }
            } else if (match(TokKind::KwEnum)) {
                if (!parse_enum_decl(mod, err)) {
                    return false;
                }
            } else if (match(TokKind::KwImport)) {
                if (check(TokKind::Ident)) {
                    const std::string mod_name = advance().text;
                    mod.imported_modules.push_back(mod_name);
                    if (mod_name == "gfx3d") {
                        register_gfx3d_structs(mod);
                        register_math_structs(mod);
                    } else if (mod_name == "math") {
                        register_math_structs(mod);
                    } else if (mod_name == "gfx") {
                        register_gfx_structs(mod);
                    } else if (mod_name == "audio") {
                        register_audio_structs(mod);
                    }
                    consume_line_end();
                    continue;
                }
                if (!check(TokKind::StrLit)) {
                    err = error_at("Expected string path or module name after import");
                    return false;
                }
                const std::string rel = advance().text;
                consume_line_end();
                if (!load_import(rel, mod, err)) {
                    return false;
                }
            } else if (match(TokKind::KwExtern)) {
                if (!parse_extern_block(mod, err)) {
                    return false;
                }
            } else if (match(TokKind::KwConst) || match(TokKind::KwLet)) {
                const bool is_mut = (tokens_[pos_ - 1].kind == TokKind::KwLet);
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected name after 'const'/'let'");
                    return false;
                }
                ConstDecl cd;
                const Token nt = advance();
                cd.name         = nt.text;
                cd.line         = nt.line;
                cd.is_exported  = attr_exported;
                cd.is_mutable   = is_mut;
                cd.section_name = attr_section;
                if (match(TokKind::Colon)) {
                    if (!parse_type(cd.type, err)) return false;
                    cd.has_explicit_type = true;
                }
                if (!match(TokKind::Assign)) {
                    err = error_at("Expected '=' in global declaration");
                    return false;
                }
                cd.value = parse_expr(err);
                if (!cd.value) return false;
                consume_line_end();
                mod.constants.push_back(std::move(cd));
            } else if (match(TokKind::KwInline)) {
                if (!match(TokKind::KwFn) && !match(TokKind::KwDef)) {
                    err = error_at("Expected 'fn' or 'def' after 'inline'");
                    return false;
                }
                FnDecl fn;
                fn.is_inline    = true;
                fn.is_exported  = attr_exported;
                fn.section_name = attr_section;
                if (!parse_fn_decl(fn, false, "", err)) {
                    return false;
                }
                mod.functions.push_back(std::move(fn));
            } else if (match(TokKind::KwFn) || match(TokKind::KwDef)) {
                FnDecl fn;
                fn.is_exported  = attr_exported;
                fn.section_name = attr_section;
                if (!parse_fn_decl(fn, false, "", err)) {
                    return false;
                }
                mod.functions.push_back(std::move(fn));
            } else if (match(TokKind::KwUi)) {
                FnDecl fn;
                fn.is_exported  = attr_exported;
                fn.section_name = attr_section;
                if (!parse_ui_decl(fn, err)) {
                    return false;
                }
                mod.functions.push_back(std::move(fn));
            } else {
                err = error_at("Unexpected top-level token '" + peek().text + "'");
                return false;
            }
        }
        return true;
    }

private:
    std::vector<Token>               tokens_;
    size_t                           pos_ = 0;
    std::string                      filename_;
    std::vector<std::string>         include_dirs_;
    std::unordered_set<std::string>& visited_files_;
    ModuleAST*                       cur_mod_ = nullptr;
    std::string                      cur_struct_name_;

    const Token& peek(size_t offset = 0) const {
        const size_t idx = std::min(pos_ + offset, tokens_.size() - 1);
        return tokens_[idx];
    }
    bool at_end() const { return peek().kind == TokKind::Eof; }
    bool check(TokKind k) const { return peek().kind == k; }
    const Token& advance() {
        const Token& t = peek();
        if (!at_end()) ++pos_;
        return t;
    }
    bool match(TokKind k) {
        if (check(k)) { advance(); return true; }
        return false;
    }
    void skip_newlines() {
        while (match(TokKind::Newline)) {}
    }
    void consume_line_end() {
        while (match(TokKind::Newline)) {}
    }
    std::string error_at(const std::string& msg, const std::string& code = "E001") const {
        const Token& t = peek();
        if (cur_mod_ && cur_mod_->diag) {
            return cur_mod_->diag->format(code, filename_, t.line, t.col,
                                          std::max<int>(1, static_cast<int>(t.text.size())), msg);
        }
        return filename_ + ":" + std::to_string(t.line) + ":" + std::to_string(t.col) + ": " + msg;
    }

    bool parse_type(F1uxType& out, std::string& err) {
        if (match(TokKind::Star)) {
            F1uxType inner;
            if (!parse_type(inner, err)) return false;
            out = F1uxType::make_ptr(inner);
            return true;
        }
        if (match(TokKind::KwFn)) {
            if (!match(TokKind::LParen)) {
                err = error_at("Expected '(' after 'fn' in function type");
                return false;
            }
            std::vector<F1uxType> params;
            if (!check(TokKind::RParen)) {
                do {
                    if (check(TokKind::Ident) && peek(1).kind == TokKind::Colon) {
                        advance();
                        advance();
                    }
                    F1uxType pt;
                    if (!parse_type(pt, err)) return false;
                    params.push_back(std::move(pt));
                } while (match(TokKind::Comma));
            }
            if (!match(TokKind::RParen)) {
                err = error_at("Expected ')' after function parameter types");
                return false;
            }
            F1uxType ret = F1uxType::make(TypeKind::Void);
            if (match(TokKind::Arrow)) {
                if (!parse_type(ret, err)) return false;
            }
            out = F1uxType::make_fn(std::move(params), ret);
            return true;
        }
        if (!check(TokKind::Ident)) {
            err = error_at("Expected type name");
            return false;
        }
        const std::string name = advance().text;
        if (match(TokKind::Dot)) {
            if (!check(TokKind::Ident)) {
                err = error_at("Expected type name after '" + name + ".'");
                return false;
            }
            const std::string sub = advance().text;
            if (name == "net" && sub == "Socket") {
                out = F1uxType::make(TypeKind::I64);
                return true;
            }
            if (name == "gfx" || name == "mem" || name == "thread" || name == "io" ||
                name == "ml" || name == "net" || name == "input" || name == "strings" ||
                name == "os" || name == "json") {
                out = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                return true;
            }
            err = error_at("Unknown type '" + name + "." + sub + "'");
            return false;
        }
        if (name == "void")  { out = F1uxType::make(TypeKind::Void); return true; }
        if (name == "i8")    { out = F1uxType::make(TypeKind::I8);   return true; }
        if (name == "i16")   { out = F1uxType::make(TypeKind::I16);  return true; }
        if (name == "i32" || name == "int")   { out = F1uxType::make(TypeKind::I32);  return true; }
        if (name == "i64")   { out = F1uxType::make(TypeKind::I64);  return true; }
        if (name == "u8")    { out = F1uxType::make(TypeKind::U8);   return true; }
        if (name == "u16")   { out = F1uxType::make(TypeKind::U16);  return true; }
        if (name == "u32")   { out = F1uxType::make(TypeKind::U32);  return true; }
        if (name == "u64")   { out = F1uxType::make(TypeKind::U64);  return true; }
        if (name == "f32" || name == "float") { out = F1uxType::make(TypeKind::F32);  return true; }
        if (name == "f64")   { out = F1uxType::make(TypeKind::F64);  return true; }
        if (name == "bool")  { out = F1uxType::make(TypeKind::Bool); return true; }
        if (name == "str")   { out = F1uxType::make(TypeKind::Str);  return true; }
        if (name == "vec2")  { out = F1uxType::make(TypeKind::Vec2); return true; }
        if (name == "vec3")  { out = F1uxType::make(TypeKind::Vec3); return true; }
        if (name == "vec4")  { out = F1uxType::make(TypeKind::Vec4); return true; }
        if (name == "mat4")  { out = F1uxType::make(TypeKind::Mat4); return true; }

        if (name == "arr") {
            if (!match(TokKind::LBracket)) {
                err = error_at("Expected '[' after 'arr'");
                return false;
            }
            F1uxType elem;
            if (!parse_type(elem, err)) return false;
            if (!match(TokKind::Comma) || !check(TokKind::IntLit)) {
                err = error_at("Expected ', N' in arr[T, N]");
                return false;
            }
            const int64_t n = advance().int_val;
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' in arr[T, N]");
                return false;
            }
            out = F1uxType::make_array(elem, n);
            return true;
        }

        if (name == "slice") {
            if (!match(TokKind::LBracket)) {
                err = error_at("Expected '[' after 'slice'");
                return false;
            }
            F1uxType elem;
            if (!parse_type(elem, err)) return false;
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' in slice[T]");
                return false;
            }
            out = F1uxType::make_slice(elem);
            return true;
        }

        if (name == "list") {
            if (!match(TokKind::LBracket)) {
                err = error_at("Expected '[' after 'list'");
                return false;
            }
            F1uxType elem;
            if (!parse_type(elem, err)) return false;
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' in list[T]");
                return false;
            }
            out = F1uxType::make_list(elem);
            return true;
        }

        if (cur_mod_) {
            for (const auto& ed : cur_mod_->enums) {
                if (ed.name == name) {
                    out.kind         = TypeKind::Enum;
                    out.struct_name  = ed.name;
                    out.struct_size  = ed.size_bytes;
                    out.struct_align = ed.align_bytes;
                    return true;
                }
            }
            for (const auto& sd : cur_mod_->structs) {
                if (sd.name == name) {
                    out.kind         = TypeKind::Struct;
                    out.struct_name  = sd.name;
                    out.struct_size  = sd.size_bytes;
                    out.struct_align = sd.align_bytes;
                    return true;
                }
            }
        }
        if (!cur_struct_name_.empty() && name == cur_struct_name_) {
            out.kind         = TypeKind::Struct;
            out.struct_name  = cur_struct_name_;
            out.struct_size  = 8;
            out.struct_align = 8;
            return true;
        }

        if (name == "ptr") {
            if (!match(TokKind::LBracket)) {
                out = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                return true;
            }
            F1uxType inner;
            if (!parse_type(inner, err)) return false;
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' in ptr[T]");
                return false;
            }
            out = F1uxType::make_ptr(inner);
            return true;
        }

        if (name == "tensor") {
            if (!match(TokKind::LBracket)) {
                out = F1uxType::make_tensor({});
                return true;
            }
            F1uxType elem_type;
            if (!parse_type(elem_type, err)) return false;
            std::vector<int64_t> dims;
            while (match(TokKind::Comma)) {
                if (!check(TokKind::IntLit)) {
                    err = error_at("Expected integer dimension in tensor[f32, D1, ...]");
                    return false;
                }
                dims.push_back(advance().int_val);
            }
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' in tensor[...]");
                return false;
            }
            out = F1uxType::make_tensor(std::move(dims));
            return true;
        }

        err = error_at("Unknown type '" + name + "'");
        return false;
    }

    bool load_import(const std::string& rel_path, ModuleAST& mod, std::string& err) {
        fs::path resolved;
        const fs::path base_dir = fs::path(filename_).parent_path();
        if (!base_dir.empty() && fs::exists(base_dir / rel_path)) {
            resolved = base_dir / rel_path;
        } else if (fs::exists(rel_path)) {
            resolved = rel_path;
        } else {
            for (const auto& dir : include_dirs_) {
                if (fs::exists(fs::path(dir) / rel_path)) {
                    resolved = fs::path(dir) / rel_path;
                    break;
                }
            }
        }
        if (resolved.empty()) {
            err = error_at("Cannot find imported file: " + rel_path);
            return false;
        }

        const std::string canon = fs::weakly_canonical(resolved).string();
        if (visited_files_.count(canon) != 0) {
            return true;
        }
        visited_files_.insert(canon);
        mod.imported_files.push_back(canon);

        std::ifstream ifs(resolved);
        if (!ifs.is_open()) {
            err = error_at("Cannot open imported file: " + resolved.string());
            return false;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string imp_src = ss.str();
        if (mod.diag) {
            mod.diag->register_source(resolved.string(), imp_src);
        }

        std::vector<Token> imp_tokens;
        if (!lex_source(imp_src, imp_tokens, err, resolved.string(), mod.diag.get())) {
            return false;
        }
        Parser sub(std::move(imp_tokens), resolved.string(), include_dirs_, visited_files_);
        return sub.parse_module(mod, err);
    }

    bool parse_struct_decl(ModuleAST& mod, int64_t explicit_align, bool is_packed, std::string& err) {
        if (!check(TokKind::Ident)) {
            err = error_at("Expected struct name");
            return false;
        }
        StructDecl sd;
        const Token nt = advance();
        sd.name      = nt.text;
        sd.line      = nt.line;
        sd.is_packed = is_packed;
        if (!match(TokKind::Colon)) {
            err = error_at("Expected ':' after struct name");
            return false;
        }
        skip_newlines();
        if (!match(TokKind::Indent)) {
            err = error_at("Expected indented fields in struct");
            return false;
        }
        int64_t off = 0;
        int64_t max_align = (explicit_align > 0) ? explicit_align : 1;
        const std::string prev_struct = cur_struct_name_;
        cur_struct_name_ = sd.name;
        std::vector<size_t> method_indices;
        while (!check(TokKind::Dedent) && !at_end()) {
            skip_newlines();
            if (check(TokKind::Dedent) || at_end()) break;
            if (check(TokKind::KwFn) || check(TokKind::KwInline)) {
                const bool is_inline = match(TokKind::KwInline);
                if (!match(TokKind::KwFn)) {
                    cur_struct_name_ = prev_struct;
                    err = error_at("Expected 'fn' after 'inline' in struct");
                    return false;
                }
                FnDecl fn;
                fn.is_inline = is_inline;
                if (!parse_fn_decl(fn, false, "", err)) {
                    cur_struct_name_ = prev_struct;
                    return false;
                }
                fn.name = sd.name + "_" + fn.name;
                method_indices.push_back(mod.functions.size());
                mod.functions.push_back(std::move(fn));
                continue;
            }
            if (!check(TokKind::Ident)) {
                cur_struct_name_ = prev_struct;
                err = error_at("Expected field name or 'fn' in struct");
                return false;
            }
            StructField f;
            f.name = advance().text;
            if (!match(TokKind::Colon)) {
                cur_struct_name_ = prev_struct;
                err = error_at("Expected ':' after struct field name");
                return false;
            }
            if (!parse_type(f.type, err)) {
                cur_struct_name_ = prev_struct;
                return false;
            }
            if (match(TokKind::Assign)) {
                f.default_val = parse_expr(err);
                if (!f.default_val) {
                    cur_struct_name_ = prev_struct;
                    return false;
                }
            }
            consume_line_end();
            const int64_t fa = is_packed ? 1 : std::max<int64_t>(1, f.type.align_bytes());
            max_align = std::max(max_align, fa);
            off = (off + fa - 1) / fa * fa;
            f.offset = off;
            off += f.type.size_bytes();
            sd.fields.push_back(std::move(f));
        }
        cur_struct_name_ = prev_struct;
        match(TokKind::Dedent);
        sd.align_bytes = is_packed ? 1 : std::max<int64_t>(8, max_align);
        sd.size_bytes  = is_packed ? std::max<int64_t>(1, off)
                                   : std::max<int64_t>(8, (off + max_align - 1) / max_align * max_align);
        auto fix_self_type = [&](F1uxType& t) {
            if (t.kind == TypeKind::Struct && t.struct_name == sd.name) {
                t.struct_size  = sd.size_bytes;
                t.struct_align = sd.align_bytes;
            } else if (t.kind == TypeKind::Ptr && t.pointee &&
                       t.pointee->kind == TypeKind::Struct && t.pointee->struct_name == sd.name) {
                t.pointee->struct_size  = sd.size_bytes;
                t.pointee->struct_align = sd.align_bytes;
            }
        };
        for (size_t idx : method_indices) {
            fix_self_type(mod.functions[idx].return_type);
            for (auto& p : mod.functions[idx].params) fix_self_type(p.type);
        }
        mod.structs.push_back(std::move(sd));
        return true;
    }

    bool parse_enum_decl(ModuleAST& mod, std::string& err) {
        if (!check(TokKind::Ident)) {
            err = error_at("Expected enum name");
            return false;
        }
        EnumDecl ed;
        const Token nt = advance();
        ed.name = nt.text;
        ed.line = nt.line;
        if (!match(TokKind::Colon)) {
            err = error_at("Expected ':' after enum name");
            return false;
        }
        skip_newlines();
        if (!match(TokKind::Indent)) {
            err = error_at("Expected indented variants in enum");
            return false;
        }
        int32_t next_tag = 0;
        int64_t max_payload = 0;
        int64_t max_align = 4;
        while (!check(TokKind::Dedent) && !at_end()) {
            skip_newlines();
            if (check(TokKind::Dedent) || at_end()) break;
            if (!check(TokKind::Ident)) {
                err = error_at("Expected variant name in enum");
                return false;
            }
            EnumVariant ev;
            ev.name = advance().text;
            ev.tag  = next_tag++;
            int64_t poff = 0;
            if (match(TokKind::LParen)) {
                if (!check(TokKind::RParen)) {
                    do {
                        if (!check(TokKind::Ident)) {
                            err = error_at("Expected field name in enum variant");
                            return false;
                        }
                        StructField f;
                        f.name = advance().text;
                        if (!match(TokKind::Colon)) {
                            err = error_at("Expected ':' after enum variant field");
                            return false;
                        }
                        if (!parse_type(f.type, err)) return false;
                        const int64_t fa = std::max<int64_t>(1, f.type.align_bytes());
                        max_align = std::max(max_align, fa);
                        poff = (poff + fa - 1) / fa * fa;
                        f.offset = poff;
                        poff += f.type.size_bytes();
                        ev.fields.push_back(std::move(f));
                    } while (match(TokKind::Comma));
                }
                if (!match(TokKind::RParen)) {
                    err = error_at("Expected ')' after enum variant fields");
                    return false;
                }
            }
            max_payload = std::max(max_payload, poff);
            consume_line_end();
            ed.variants.push_back(std::move(ev));
        }
        match(TokKind::Dedent);
        ed.align_bytes    = max_align;
        ed.payload_offset = (4 + max_align - 1) / max_align * max_align;
        ed.size_bytes     = std::max<int64_t>(8, ((ed.payload_offset + max_payload) + max_align - 1) / max_align * max_align);
        mod.enums.push_back(std::move(ed));
        return true;
    }

    bool parse_extern_block(ModuleAST& mod, std::string& err) {
        std::string lib_name = "c";
        if (check(TokKind::StrLit)) {
            lib_name = advance().text;
        }
        if (!lib_name.empty() &&
            std::find(mod.linked_libs.begin(), mod.linked_libs.end(), lib_name) == mod.linked_libs.end()) {
            mod.linked_libs.push_back(lib_name);
        }

        if (!match(TokKind::Colon)) {
            if (match(TokKind::KwFn) || match(TokKind::KwDef)) {
                FnDecl fn;
                if (!parse_fn_decl(fn, true, lib_name, err)) return false;
                mod.functions.push_back(std::move(fn));
                return true;
            }
            err = error_at("Expected ':' or 'fn' after extern");
            return false;
        }

        skip_newlines();
        if (!match(TokKind::Indent)) {
            err = error_at("Expected indented declarations inside extern block");
            return false;
        }
        while (!check(TokKind::Dedent) && !at_end()) {
            skip_newlines();
            if (check(TokKind::Dedent) || at_end()) break;
            if (!match(TokKind::KwFn) && !match(TokKind::KwDef)) {
                err = error_at("Expected 'fn' declaration in extern block");
                return false;
            }
            FnDecl fn;
            if (!parse_fn_decl(fn, true, lib_name, err)) return false;
            mod.functions.push_back(std::move(fn));
        }
        match(TokKind::Dedent);
        return true;
    }

    static std::unique_ptr<Expr> make_ui_f32(double v, int ln) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::Kind::FloatLit;
        e->float_val = v;
        e->has_suffix = true;
        e->lit_type = F1uxType::make(TypeKind::F32);
        e->line = ln;
        return e;
    }

    static std::unique_ptr<Expr> make_ui_str(const std::string& s, int ln) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::Kind::StrLit;
        e->str_val = s;
        e->line = ln;
        return e;
    }

    static std::unique_ptr<Expr> make_ui_call(const std::string& fn,
                                              std::vector<std::unique_ptr<Expr>> args,
                                              int ln, int col = 1) {
        auto e = std::make_unique<Expr>();
        e->kind = Expr::Kind::Call;
        e->str_val = fn;
        e->args = std::move(args);
        e->line = ln;
        e->col = col;
        e->len = static_cast<int>(fn.size());
        return e;
    }

    static std::unique_ptr<Stmt> make_ui_expr_stmt(std::unique_ptr<Expr> expr, int ln) {
        auto st = std::make_unique<Stmt>();
        st->kind = Stmt::Kind::ExprStmt;
        st->expr = std::move(expr);
        st->line = ln;
        return st;
    }

    static std::unique_ptr<Expr> ui_lower_color(std::unique_ptr<Expr> raw, int ln) {
        if (!raw) {
            auto z = std::make_unique<Expr>();
            z->kind = Expr::Kind::IntLit;
            z->int_val = 0;
            z->line = ln;
            std::vector<std::unique_ptr<Expr>> ca;
            ca.push_back(std::move(z));
            return make_ui_call("f1ux_color_hex", std::move(ca), ln);
        }
        if (raw->kind == Expr::Kind::IntLit) {
            std::vector<std::unique_ptr<Expr>> ca;
            ca.push_back(std::move(raw));
            return make_ui_call("f1ux_color_hex", std::move(ca), ln);
        }
        return raw;
    }

    static bool ui_infer_bind_pointee(const Expr& e,
                                      const std::unordered_map<std::string, F1uxType>& ui_locals,
                                      F1uxType& out_pointee) {
        if (e.kind == Expr::Kind::Var) {
            auto it = ui_locals.find(e.str_val);
            if (it != ui_locals.end() && it->second.kind == TypeKind::Ptr && it->second.pointee) {
                out_pointee = *it->second.pointee;
                return true;
            }
            return false;
        }
        if (e.kind == Expr::Kind::Unary && e.op == "&" && e.lhs && e.lhs->kind == Expr::Kind::Var) {
            auto it = ui_locals.find(e.lhs->str_val);
            if (it != ui_locals.end()) {
                out_pointee = it->second;
                return true;
            }
            return false;
        }
        return false;
    }

    bool parse_ui_args(const std::string& tag,
                       std::vector<std::pair<std::string, std::unique_ptr<Expr>>>& out_args,
                       std::string& err) {
        if (!match(TokKind::LParen)) {
            err = error_at("Expected '(' after UI element '" + tag + "'");
            return false;
        }
        skip_newlines();
        if (!check(TokKind::RParen)) {
            do {
                skip_newlines();
                std::string aname;
                if (check(TokKind::Ident) && peek(1).kind == TokKind::Colon) {
                    aname = advance().text;
                    advance();
                }
                auto val = parse_expr(err);
                if (!val) return false;
                out_args.emplace_back(std::move(aname), std::move(val));
                skip_newlines();
            } while (match(TokKind::Comma));
        }
        skip_newlines();
        if (!match(TokKind::RParen)) {
            err = error_at("Expected ')' after attributes of '" + tag + "'");
            return false;
        }
        return true;
    }

    bool parse_ui_block(std::vector<std::unique_ptr<Stmt>>& out_stmts,
                        std::unordered_map<std::string, F1uxType>& ui_locals,
                        int loop_depth,
                        std::string& err) {
        if (!match(TokKind::LBrace)) {
            err = error_at("Expected '{' to start UI block");
            return false;
        }
        while (!at_end() && !check(TokKind::RBrace)) {
            skip_newlines();
            if (check(TokKind::RBrace)) break;
            if (!parse_ui_stmt(out_stmts, ui_locals, loop_depth, err)) return false;
        }
        if (!match(TokKind::RBrace)) {
            err = error_at("Expected '}' to close UI block");
            return false;
        }
        return true;
    }

    bool parse_ui_stmt(std::vector<std::unique_ptr<Stmt>>& out_stmts,
                       std::unordered_map<std::string, F1uxType>& ui_locals,
                       int loop_depth,
                       std::string& err) {
        if (match(TokKind::KwIf)) {
            const int ln = tokens_[pos_ - 1].line;
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::If;
            st->line = ln;
            st->expr = parse_expr(err);
            if (!st->expr) return false;
            skip_newlines();
            if (!parse_ui_block(st->body, ui_locals, loop_depth, err)) return false;
            skip_newlines();
            if (match(TokKind::KwElse)) {
                skip_newlines();
                if (check(TokKind::KwIf)) {
                    if (!parse_ui_stmt(st->else_body, ui_locals, loop_depth, err)) return false;
                } else {
                    if (!parse_ui_block(st->else_body, ui_locals, loop_depth, err)) return false;
                }
            }
            out_stmts.push_back(std::move(st));
            return true;
        }

        if (match(TokKind::KwFor)) {
            const int ln = tokens_[pos_ - 1].line;
            const bool has_paren = match(TokKind::LParen);
            if (!check(TokKind::Ident)) {
                err = error_at("Expected loop variable name after 'for'");
                return false;
            }
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::ForRange;
            st->line = ln;
            st->var_name = advance().text;
            if (!match(TokKind::KwIn)) {
                err = error_at("Expected 'in' after loop variable");
                return false;
            }
            st->range_start = parse_expr(err);
            if (!st->range_start) return false;
            if (match(TokKind::DotDotEq)) {
                st->range_inclusive = true;
            } else if (!match(TokKind::DotDot)) {
                err = error_at("Expected '..' or '..=' in UI for loop");
                return false;
            }
            st->range_end = parse_expr(err);
            if (!st->range_end) return false;
            if (has_paren && !match(TokKind::RParen)) {
                err = error_at("Expected ')' after for range");
                return false;
            }
            skip_newlines();

            auto saved_locals = ui_locals;
            ui_locals[st->var_name] = F1uxType::make(TypeKind::I64);

            auto push_var = std::make_unique<Expr>();
            push_var->kind = Expr::Kind::Var;
            push_var->str_val = st->var_name;
            push_var->line = ln;
            std::vector<std::unique_ptr<Expr>> pa;
            pa.push_back(std::move(push_var));
            st->body.push_back(make_ui_expr_stmt(make_ui_call("gfx_push_id", std::move(pa), ln), ln));

            if (!parse_ui_block(st->body, ui_locals, loop_depth + 1, err)) {
                ui_locals = std::move(saved_locals);
                return false;
            }
            ui_locals = std::move(saved_locals);
            st->body.push_back(make_ui_expr_stmt(make_ui_call("gfx_pop_id", {}, ln), ln));
            out_stmts.push_back(std::move(st));
            return true;
        }

        if (!check(TokKind::Ident)) {
            err = error_at("Expected UI element ('col', 'row', 'label', 'button', 'slider', 'checkbox', 'progressbar', 'if', 'for')");
            return false;
        }
        const Token tag_tok = advance();
        const std::string tag = tag_tok.text;
        const int ln = tag_tok.line;
        const int col = tag_tok.col;

        std::vector<std::pair<std::string, std::unique_ptr<Expr>>> attrs;
        if (!parse_ui_args(tag, attrs, err)) return false;

        if (tag == "col" || tag == "row") {
            std::unique_ptr<Expr> padding, gap, width, height, bg;
            for (auto& [k, v] : attrs) {
                if (k == "padding") padding = std::move(v);
                else if (k == "gap") gap = std::move(v);
                else if (k == "width" || k == "w") width = std::move(v);
                else if (k == "height" || k == "h") height = std::move(v);
                else if (k == "bg" || k == "bg_color") bg = std::move(v);
                else {
                    err = cur_mod_->diag
                        ? cur_mod_->diag->format("E004", filename_, v->line, v->col, std::max(1, v->len),
                                                 "Unknown attribute '" + k + "' in '" + tag + "'")
                        : error_at("Unknown attribute '" + k + "' in '" + tag + "'");
                    return false;
                }
            }
            if (!padding) padding = make_ui_f32(0.0, ln);
            if (!gap) gap = make_ui_f32(0.0, ln);
            if (!width) width = make_ui_f32(0.0, ln);
            if (!height) height = make_ui_f32(0.0, ln);
            bg = ui_lower_color(std::move(bg), ln);

            std::vector<std::unique_ptr<Expr>> b_args;
            b_args.push_back(std::move(padding));
            b_args.push_back(std::move(gap));
            b_args.push_back(std::move(width));
            b_args.push_back(std::move(height));
            b_args.push_back(std::move(bg));
            out_stmts.push_back(make_ui_expr_stmt(
                make_ui_call(tag == "col" ? "gfx_begin_col" : "gfx_begin_row", std::move(b_args), ln, col), ln));

            skip_newlines();
            if (!parse_ui_block(out_stmts, ui_locals, loop_depth, err)) return false;
            out_stmts.push_back(make_ui_expr_stmt(
                make_ui_call(tag == "col" ? "gfx_end_col" : "gfx_end_row", {}, ln, col), ln));
            return true;
        }

        if (tag == "label") {
            std::unique_ptr<Expr> text, size, color;
            for (auto& [k, v] : attrs) {
                if (k.empty() && !text) text = std::move(v);
                else if (k == "text") text = std::move(v);
                else if (k == "size") size = std::move(v);
                else if (k == "color") color = std::move(v);
                else {
                    err = error_at("Unknown attribute '" + k + "' in 'label'");
                    return false;
                }
            }
            if (!text) {
                err = error_at("'label' requires text");
                return false;
            }
            if (!size) size = make_ui_f32(16.0, ln);
            if (!color) {
                auto c = std::make_unique<Expr>();
                c->kind = Expr::Kind::IntLit;
                c->int_val = 0xEBF0FAFFLL;
                c->line = ln;
                color = ui_lower_color(std::move(c), ln);
            } else {
                color = ui_lower_color(std::move(color), ln);
            }
            std::vector<std::unique_ptr<Expr>> args;
            args.push_back(std::move(text));
            args.push_back(std::move(size));
            args.push_back(std::move(color));
            out_stmts.push_back(make_ui_expr_stmt(make_ui_call("gfx_label", std::move(args), ln, col), ln));
            return true;
        }

        if (tag == "button") {
            std::unique_ptr<Expr> text, on_click, id_expr;
            for (auto& [k, v] : attrs) {
                if (k.empty() && !text) text = std::move(v);
                else if (k == "text") text = std::move(v);
                else if (k == "on_click") on_click = std::move(v);
                else if (k == "id") id_expr = std::move(v);
                else {
                    err = error_at("Unknown attribute '" + k + "' in 'button'");
                    return false;
                }
            }
            if (!text) {
                err = error_at("'button' requires label text");
                return false;
            }
            if (!on_click || on_click->kind != Expr::Kind::Var) {
                err = error_at("'button' requires 'on_click: <fn_name>'");
                return false;
            }
            if (!id_expr) {
                std::string auto_id = "__ui_btn_" + filename_ + ":" + std::to_string(ln) + ":" + std::to_string(col);
                if (text->kind == Expr::Kind::StrLit) auto_id += "_" + text->str_val;
                id_expr = make_ui_str(auto_id, ln);
            }
            std::vector<std::unique_ptr<Expr>> b_args;
            b_args.push_back(std::move(id_expr));
            b_args.push_back(std::move(text));
            auto btn_call = make_ui_call("gfx_button", std::move(b_args), ln, col);

            auto if_st = std::make_unique<Stmt>();
            if_st->kind = Stmt::Kind::If;
            if_st->line = ln;
            if_st->expr = std::move(btn_call);
            if_st->body.push_back(make_ui_expr_stmt(
                make_ui_call(on_click->str_val, {}, on_click->line, on_click->col), on_click->line));
            out_stmts.push_back(std::move(if_st));
            return true;
        }

        if (tag == "slider") {
            std::unique_ptr<Expr> label, bind_e, min_e, max_e, id_expr;
            for (auto& [k, v] : attrs) {
                if (k.empty() && !label) label = std::move(v);
                else if (k == "label") label = std::move(v);
                else if (k == "bind") bind_e = std::move(v);
                else if (k == "min") min_e = std::move(v);
                else if (k == "max") max_e = std::move(v);
                else if (k == "id") id_expr = std::move(v);
                else {
                    err = error_at("Unknown attribute '" + k + "' in 'slider'");
                    return false;
                }
            }
            if (!label || !bind_e) {
                err = error_at("'slider' requires label and 'bind:' pointer");
                return false;
            }
            F1uxType pt;
            if (!ui_infer_bind_pointee(*bind_e, ui_locals, pt) ||
                (pt.kind != TypeKind::I32 && pt.kind != TypeKind::F32)) {
                err = cur_mod_->diag
                    ? cur_mod_->diag->format("E004", filename_, bind_e->line, bind_e->col, std::max(1, bind_e->len),
                                             "Type mismatch in 'slider' attribute 'bind': expected *int (*i32) or *float (*f32)")
                    : error_at("Type mismatch in 'slider' attribute 'bind'");
                return false;
            }
            const bool is_int = (pt.kind == TypeKind::I32);
            if (!min_e) {
                if (is_int) { min_e = std::make_unique<Expr>(); min_e->kind = Expr::Kind::IntLit; min_e->int_val = 0; min_e->line = ln; }
                else min_e = make_ui_f32(0.0, ln);
            }
            if (!max_e) {
                if (is_int) { max_e = std::make_unique<Expr>(); max_e->kind = Expr::Kind::IntLit; max_e->int_val = 100; max_e->line = ln; }
                else max_e = make_ui_f32(1.0, ln);
            }
            if (!id_expr) {
                std::string auto_id = "__ui_sld_" + filename_ + ":" + std::to_string(ln) + ":" + std::to_string(col);
                if (label->kind == Expr::Kind::StrLit) auto_id += "_" + label->str_val;
                id_expr = make_ui_str(auto_id, ln);
            }
            std::vector<std::unique_ptr<Expr>> s_args;
            s_args.push_back(std::move(id_expr));
            s_args.push_back(std::move(label));
            s_args.push_back(std::move(bind_e));
            s_args.push_back(std::move(min_e));
            s_args.push_back(std::move(max_e));
            out_stmts.push_back(make_ui_expr_stmt(
                make_ui_call(is_int ? "gfx_slider_int" : "gfx_slider_float", std::move(s_args), ln, col), ln));
            return true;
        }

        if (tag == "checkbox") {
            std::unique_ptr<Expr> label, bind_e, id_expr;
            for (auto& [k, v] : attrs) {
                if (k.empty() && !label) label = std::move(v);
                else if (k == "label") label = std::move(v);
                else if (k == "bind") bind_e = std::move(v);
                else if (k == "id") id_expr = std::move(v);
                else {
                    err = error_at("Unknown attribute '" + k + "' in 'checkbox'");
                    return false;
                }
            }
            if (!label || !bind_e) {
                err = error_at("'checkbox' requires label and 'bind:' pointer");
                return false;
            }
            F1uxType pt;
            if (!ui_infer_bind_pointee(*bind_e, ui_locals, pt) || pt.kind != TypeKind::Bool) {
                err = cur_mod_->diag
                    ? cur_mod_->diag->format("E004", filename_, bind_e->line, bind_e->col, std::max(1, bind_e->len),
                                             "Type mismatch in 'checkbox' attribute 'bind': expected *bool")
                    : error_at("Type mismatch in 'checkbox' attribute 'bind': expected *bool");
                return false;
            }
            if (!id_expr) {
                std::string auto_id = "__ui_chk_" + filename_ + ":" + std::to_string(ln) + ":" + std::to_string(col);
                if (label->kind == Expr::Kind::StrLit) auto_id += "_" + label->str_val;
                id_expr = make_ui_str(auto_id, ln);
            }
            std::vector<std::unique_ptr<Expr>> c_args;
            c_args.push_back(std::move(id_expr));
            c_args.push_back(std::move(label));
            c_args.push_back(std::move(bind_e));
            out_stmts.push_back(make_ui_expr_stmt(make_ui_call("gfx_checkbox", std::move(c_args), ln, col), ln));
            return true;
        }

        if (tag == "progressbar") {
            std::unique_ptr<Expr> val_e, h_e;
            for (auto& [k, v] : attrs) {
                if (k.empty() && !val_e) val_e = std::move(v);
                else if (k == "value" || k == "progress") val_e = std::move(v);
                else if (k == "height" || k == "h") h_e = std::move(v);
                else {
                    err = error_at("Unknown attribute '" + k + "' in 'progressbar'");
                    return false;
                }
            }
            if (!val_e) {
                err = error_at("'progressbar' requires 'value:'");
                return false;
            }
            if (!h_e) h_e = make_ui_f32(14.0, ln);
            std::vector<std::unique_ptr<Expr>> p_args;
            p_args.push_back(std::move(val_e));
            p_args.push_back(std::move(h_e));
            out_stmts.push_back(make_ui_expr_stmt(make_ui_call("gfx_progressbar", std::move(p_args), ln, col), ln));
            return true;
        }

        err = cur_mod_->diag
            ? cur_mod_->diag->format("E004", filename_, ln, col, std::max(1, static_cast<int>(tag.size())),
                                     "Unknown UI element '" + tag + "'")
            : error_at("Unknown UI element '" + tag + "'");
        return false;
    }

    bool parse_ui_decl(FnDecl& fn, std::string& err) {
        if (!check(TokKind::Ident)) {
            err = error_at("Expected UI component name");
            return false;
        }
        const Token name_tok = advance();
        fn.name = name_tok.text;
        fn.line = name_tok.line;
        fn.return_type = F1uxType::make(TypeKind::Void);

        if (!match(TokKind::LParen)) {
            err = error_at("Expected '(' after UI component name");
            return false;
        }
        std::unordered_map<std::string, F1uxType> ui_locals;
        if (!check(TokKind::RParen)) {
            do {
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected parameter name");
                    return false;
                }
                ParamDecl p;
                p.name = advance().text;
                if (!match(TokKind::Colon)) {
                    err = error_at("Expected ':' after parameter name");
                    return false;
                }
                if (!parse_type(p.type, err)) return false;
                ui_locals[p.name] = p.type;
                fn.params.push_back(std::move(p));
            } while (match(TokKind::Comma));
        }
        if (!match(TokKind::RParen)) {
            err = error_at("Expected ')' after UI component parameters");
            return false;
        }
        skip_newlines();
        return parse_ui_block(fn.body, ui_locals, 0, err);
    }

    bool parse_fn_decl(FnDecl& fn, bool is_extern, const std::string& extern_lib, std::string& err) {
        if (!check(TokKind::Ident)) {
            err = error_at("Expected function name");
            return false;
        }
        const Token name_tok = advance();
        fn.name       = name_tok.text;
        fn.line       = name_tok.line;
        fn.is_extern  = is_extern;
        fn.extern_lib = extern_lib;

        if (!match(TokKind::LParen)) {
            err = error_at("Expected '(' after function name");
            return false;
        }

        if (!check(TokKind::RParen)) {
            do {
                if (match(TokKind::Ellipsis)) {
                    fn.is_variadic = true;
                    break;
                }
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected parameter name");
                    return false;
                }
                ParamDecl p;
                p.name = advance().text;
                if (match(TokKind::Colon)) {
                    if (!parse_type(p.type, err)) return false;
                } else if (p.name == "self" && !cur_struct_name_.empty()) {
                    F1uxType st;
                    st.kind         = TypeKind::Struct;
                    st.struct_name  = cur_struct_name_;
                    st.struct_size  = 8;
                    st.struct_align = 8;
                    p.type = F1uxType::make_ptr(st);
                } else {
                    p.type = F1uxType::make(TypeKind::I64);
                }
                if (match(TokKind::Assign)) {
                    p.default_val = parse_expr(err);
                    if (!p.default_val) return false;
                }
                fn.params.push_back(std::move(p));
            } while (match(TokKind::Comma));
        }
        if (!match(TokKind::RParen)) {
            err = error_at("Expected ')' after parameter list");
            return false;
        }

        if (match(TokKind::Arrow)) {
            if (!parse_type(fn.return_type, err)) return false;
        } else {
            fn.return_type = (fn.name == "main")
                ? F1uxType::make(TypeKind::I32)
                : F1uxType::make(TypeKind::Void);
        }

        if (is_extern) {
            consume_line_end();
            return true;
        }

        if (!match(TokKind::Colon)) {
            err = error_at("Expected ':' before function body");
            return false;
        }
        return parse_block(fn.body, err);
    }

    bool parse_block(std::vector<std::unique_ptr<Stmt>>& out_stmts, std::string& err) {
        skip_newlines();
        if (!match(TokKind::Indent)) {
            err = error_at("Expected indented block");
            return false;
        }
        while (!check(TokKind::Dedent) && !at_end()) {
            skip_newlines();
            if (check(TokKind::Dedent) || at_end()) break;
            auto st = parse_stmt(err);
            if (!st) return false;
            out_stmts.push_back(std::move(st));
        }
        match(TokKind::Dedent);
        return true;
    }

    std::unique_ptr<Stmt> parse_stmt(std::string& err) {
        const int ln = peek().line;

        if (match(TokKind::KwReturn)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Return;
            st->line = ln;
            if (!check(TokKind::Newline) && !check(TokKind::Dedent) && !at_end()) {
                st->expr = parse_expr(err);
                if (!st->expr) return nullptr;
            }
            consume_line_end();
            return st;
        }
        if (match(TokKind::KwBreak)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Break;
            st->line = ln;
            consume_line_end();
            return st;
        }
        if (match(TokKind::KwContinue)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Continue;
            st->line = ln;
            consume_line_end();
            return st;
        }
        if (match(TokKind::KwPass)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Pass;
            st->line = ln;
            consume_line_end();
            return st;
        }
        if (match(TokKind::KwDefer)) {
            auto inner = parse_stmt(err);
            if (!inner) return nullptr;
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Defer;
            st->line = ln;
            st->body.push_back(std::move(inner));
            return st;
        }
        if (match(TokKind::KwMatch)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Match;
            st->line = ln;
            st->expr = parse_expr(err);
            if (!st->expr) return nullptr;
            if (!match(TokKind::Colon)) {
                err = error_at("Expected ':' after match expression");
                return nullptr;
            }
            skip_newlines();
            if (!match(TokKind::Indent)) {
                err = error_at("Expected indented match arms");
                return nullptr;
            }
            while (!check(TokKind::Dedent) && !at_end()) {
                skip_newlines();
                if (check(TokKind::Dedent) || at_end()) break;
                Stmt::MatchArm arm;
                arm.line = peek().line;
                arm.col  = peek().col;
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected pattern in match arm");
                    return nullptr;
                }
                const std::string pat = advance().text;
                if (pat == "_") {
                    arm.is_wildcard = true;
                } else {
                    if (match(TokKind::Dot)) {
                        if (!check(TokKind::Ident)) {
                            err = error_at("Expected variant name after '.'");
                            return nullptr;
                        }
                        arm.variant_name = advance().text;
                    } else {
                        arm.variant_name = pat;
                    }
                    if (match(TokKind::LParen)) {
                        if (!check(TokKind::RParen)) {
                            do {
                                if (!check(TokKind::Ident)) {
                                    err = error_at("Expected binding name in match pattern");
                                    return nullptr;
                                }
                                arm.bindings.push_back(advance().text);
                            } while (match(TokKind::Comma));
                        }
                        if (!match(TokKind::RParen)) {
                            err = error_at("Expected ')' in match pattern");
                            return nullptr;
                        }
                    }
                }
                if (!match(TokKind::Colon)) {
                    err = error_at("Expected ':' after match pattern");
                    return nullptr;
                }
                if (!parse_block(arm.body, err)) return nullptr;
                st->match_arms.push_back(std::move(arm));
            }
            match(TokKind::Dedent);
            return st;
        }
        if (match(TokKind::KwAsm)) {
            if (!match(TokKind::LParen) || !check(TokKind::StrLit)) {
                err = error_at("Expected asm(\"template\" ...)");
                return nullptr;
            }
            auto st = std::make_unique<Stmt>();
            st->kind         = Stmt::Kind::InlineAsm;
            st->line         = ln;
            st->asm_template = advance().text;
            auto parse_ops = [&](std::vector<Stmt::AsmOperand>& ops) -> bool {
                if (check(TokKind::Colon) || check(TokKind::RParen)) return true;
                do {
                    if (!check(TokKind::StrLit)) {
                        err = error_at("Expected constraint string in asm");
                        return false;
                    }
                    Stmt::AsmOperand op;
                    op.constraint = advance().text;
                    if (!match(TokKind::LParen)) {
                        err = error_at("Expected '(' after asm constraint");
                        return false;
                    }
                    if (op.constraint.find('=') != std::string::npos || op.constraint.find('+') != std::string::npos) {
                        if (!check(TokKind::Ident)) {
                            err = error_at("Expected variable name in asm output operand");
                            return false;
                        }
                        op.var_name = advance().text;
                    } else {
                        op.expr = parse_expr(err);
                        if (!op.expr) return false;
                    }
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected ')' after asm operand");
                        return false;
                    }
                    ops.push_back(std::move(op));
                } while (match(TokKind::Comma));
                return true;
            };
            if (match(TokKind::Colon)) {
                if (!parse_ops(st->asm_outputs)) return nullptr;
                if (match(TokKind::Colon)) {
                    if (!parse_ops(st->asm_inputs)) return nullptr;
                    if (match(TokKind::Colon)) {
                        if (!check(TokKind::RParen)) {
                            do {
                                if (!check(TokKind::StrLit)) {
                                    err = error_at("Expected clobber string in asm");
                                    return nullptr;
                                }
                                st->asm_clobbers.push_back(advance().text);
                            } while (match(TokKind::Comma));
                        }
                    }
                }
            }
            if (!match(TokKind::RParen)) {
                err = error_at("Expected ')' at end of asm(...)");
                return nullptr;
            }
            consume_line_end();
            return st;
        }
        if (match(TokKind::KwIf)) {
            return parse_if_stmt(ln, err);
        }
        if (match(TokKind::KwWhile)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::While;
            st->line = ln;
            st->expr = parse_expr(err);
            if (!st->expr) return nullptr;
            if (!match(TokKind::Colon)) {
                err = error_at("Expected ':' after while condition");
                return nullptr;
            }
            if (!parse_block(st->body, err)) return nullptr;
            return st;
        }
        if (match(TokKind::KwFor)) {
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::ForRange;
            st->line = ln;
            if (!check(TokKind::Ident)) {
                err = error_at("Expected loop variable name after 'for'");
                return nullptr;
            }
            st->var_name = advance().text;
            if (!match(TokKind::KwIn)) {
                err = error_at("Expected 'in' after loop variable");
                return nullptr;
            }
            if (match(TokKind::KwRange)) {
                if (!match(TokKind::LParen)) {
                    err = error_at("Expected '(' after 'range'");
                    return nullptr;
                }
                auto first = parse_expr(err);
                if (!first) return nullptr;
                if (match(TokKind::Comma)) {
                    st->range_start = std::move(first);
                    st->range_end   = parse_expr(err);
                    if (!st->range_end) return nullptr;
                } else {
                    auto zero = std::make_unique<Expr>();
                    zero->kind    = Expr::Kind::IntLit;
                    zero->int_val = 0;
                    zero->line    = ln;
                    st->range_start = std::move(zero);
                    st->range_end   = std::move(first);
                }
                if (!match(TokKind::RParen) || !match(TokKind::Colon)) {
                    err = error_at("Expected '):' after range(...)");
                    return nullptr;
                }
            } else {
                st->range_start = parse_expr(err);
                if (!st->range_start) return nullptr;
                if (match(TokKind::DotDotEq)) {
                    st->range_inclusive = true;
                } else if (!match(TokKind::DotDot)) {
                    err = error_at("Expected '..' or '..=' in for range loop");
                    return nullptr;
                }
                st->range_end = parse_expr(err);
                if (!st->range_end) return nullptr;
                if (match(TokKind::KwStep)) {
                    st->range_step = parse_expr(err);
                    if (!st->range_step) return nullptr;
                }
                if (!match(TokKind::Colon)) {
                    err = error_at("Expected ':' after for range");
                    return nullptr;
                }
            }
            if (!parse_block(st->body, err)) return nullptr;
            return st;
        }

        if (match(TokKind::KwLet)) {
            if (!check(TokKind::Ident)) {
                err = error_at("Expected variable name after 'let'");
                return nullptr;
            }
            auto st = std::make_unique<Stmt>();
            st->kind     = Stmt::Kind::VarDecl;
            st->line     = ln;
            st->var_name = advance().text;
            if (match(TokKind::Colon)) {
                if (!parse_type(st->var_type, err)) return nullptr;
                st->has_explicit_type = true;
            }
            if (match(TokKind::Assign)) {
                st->expr = parse_expr(err);
                if (!st->expr) return nullptr;
            }
            consume_line_end();
            return st;
        }

        if (match(TokKind::KwConst)) {
            if (!check(TokKind::Ident)) {
                err = error_at("Expected constant name after 'const'");
                return nullptr;
            }
            auto st = std::make_unique<Stmt>();
            st->kind     = Stmt::Kind::VarDecl;
            st->line     = ln;
            st->var_name = advance().text;
            if (match(TokKind::Colon)) {
                if (!parse_type(st->var_type, err)) return nullptr;
                st->has_explicit_type = true;
            }
            if (!match(TokKind::Assign)) {
                err = error_at("Expected '=' in const declaration");
                return nullptr;
            }
            st->expr = parse_expr(err);
            if (!st->expr) return nullptr;
            consume_line_end();
            return st;
        }

        if (check(TokKind::Ident) && peek(1).kind == TokKind::Colon) {
            auto st = std::make_unique<Stmt>();
            st->kind              = Stmt::Kind::VarDecl;
            st->line              = ln;
            st->var_name          = advance().text;
            st->has_explicit_type = true;
            advance();
            if (!parse_type(st->var_type, err)) return nullptr;
            if (match(TokKind::Assign)) {
                st->expr = parse_expr(err);
                if (!st->expr) return nullptr;
            }
            consume_line_end();
            return st;
        }

        if (check(TokKind::Ident) && peek(1).kind == TokKind::Assign) {
            auto st = std::make_unique<Stmt>();
            st->kind     = Stmt::Kind::Assign;
            st->line     = ln;
            st->var_name = advance().text;
            advance();
            st->expr = parse_expr(err);
            if (!st->expr) return nullptr;
            consume_line_end();
            return st;
        }

        if (check(TokKind::Ident) &&
            (peek(1).kind == TokKind::PlusEq || peek(1).kind == TokKind::MinusEq ||
             peek(1).kind == TokKind::StarEq || peek(1).kind == TokKind::SlashEq ||
             peek(1).kind == TokKind::PercentEq)) {
            auto st = std::make_unique<Stmt>();
            st->kind     = Stmt::Kind::Assign;
            st->line     = ln;
            st->var_name = advance().text;
            const Token op = advance();
            auto rhs = parse_expr(err);
            if (!rhs) return nullptr;
            auto var_ref = std::make_unique<Expr>();
            var_ref->kind = Expr::Kind::Var;
            var_ref->str_val = st->var_name;
            var_ref->line = ln;
            auto bin = std::make_unique<Expr>();
            bin->kind = Expr::Kind::Binary;
            bin->op   = op.text.substr(0, 1);
            bin->line = ln;
            bin->lhs  = std::move(var_ref);
            bin->rhs  = std::move(rhs);
            st->expr  = std::move(bin);
            consume_line_end();
            return st;
        }

        auto expr = parse_expr(err);
        if (!expr) return nullptr;
        if (check(TokKind::Assign) || check(TokKind::PlusEq) || check(TokKind::MinusEq) ||
            check(TokKind::StarEq) || check(TokKind::SlashEq) || check(TokKind::PercentEq)) {
            const Token op = advance();
            auto rhs = parse_expr(err);
            if (!rhs) return nullptr;
            auto st = std::make_unique<Stmt>();
            st->kind = Stmt::Kind::Assign;
            st->line = ln;
            if (op.kind != TokKind::Assign) {
                st->assign_op = op.text.substr(0, 1);
            }
            if (expr->kind == Expr::Kind::Var) {
                st->var_name = expr->str_val;
            } else {
                st->lhs_expr = std::move(expr);
            }
            st->expr = std::move(rhs);
            consume_line_end();
            return st;
        }
        auto st = std::make_unique<Stmt>();
        st->kind = Stmt::Kind::ExprStmt;
        st->line = ln;
        st->expr = std::move(expr);
        consume_line_end();
        return st;
    }

    std::unique_ptr<Stmt> parse_if_stmt(int ln, std::string& err) {
        auto st = std::make_unique<Stmt>();
        st->kind = Stmt::Kind::If;
        st->line = ln;
        st->expr = parse_expr(err);
        if (!st->expr) return nullptr;
        if (!match(TokKind::Colon)) {
            err = error_at("Expected ':' after if condition");
            return nullptr;
        }
        if (!parse_block(st->body, err)) return nullptr;
        skip_newlines();
        if (match(TokKind::KwElif)) {
            auto elif_st = parse_if_stmt(peek().line, err);
            if (!elif_st) return nullptr;
            st->else_body.push_back(std::move(elif_st));
        } else if (match(TokKind::KwElse)) {
            if (!match(TokKind::Colon)) {
                err = error_at("Expected ':' after else");
                return nullptr;
            }
            if (!parse_block(st->else_body, err)) return nullptr;
        }
        return st;
    }

    std::unique_ptr<Expr> parse_expr(std::string& err) { return parse_or(err); }

    std::unique_ptr<Expr> parse_or(std::string& err) {
        auto lhs = parse_and(err);
        if (!lhs) return nullptr;
        while (match(TokKind::KwOr)) {
            const int ln = peek().line;
            auto rhs = parse_and(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = "or";
            e->line = ln;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_and(std::string& err) {
        auto lhs = parse_eq(err);
        if (!lhs) return nullptr;
        while (match(TokKind::KwAnd)) {
            const int ln = peek().line;
            auto rhs = parse_eq(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = "and";
            e->line = ln;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_eq(std::string& err) {
        auto lhs = parse_cmp(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Eq) || check(TokKind::Neq)) {
            const Token op = advance();
            auto rhs = parse_cmp(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_cmp(std::string& err) {
        auto lhs = parse_bitor(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Lt) || check(TokKind::Le) || check(TokKind::Gt) || check(TokKind::Ge)) {
            const Token op = advance();
            auto rhs = parse_bitor(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_bitor(std::string& err) {
        auto lhs = parse_bitxor(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Pipe)) {
            const Token op = advance();
            auto rhs = parse_bitxor(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_bitxor(std::string& err) {
        auto lhs = parse_bitand(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Caret)) {
            const Token op = advance();
            auto rhs = parse_bitand(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_bitand(std::string& err) {
        auto lhs = parse_shift(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Amp)) {
            const Token op = advance();
            auto rhs = parse_shift(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_shift(std::string& err) {
        auto lhs = parse_add(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Shl) || check(TokKind::Shr)) {
            const Token op = advance();
            auto rhs = parse_add(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_add(std::string& err) {
        auto lhs = parse_mul(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Plus) || check(TokKind::Minus)) {
            const Token op = advance();
            auto rhs = parse_mul(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_mul(std::string& err) {
        auto lhs = parse_pow(err);
        if (!lhs) return nullptr;
        while (check(TokKind::Star) || check(TokKind::Slash) || check(TokKind::Percent) || check(TokKind::At)) {
            const Token op = advance();
            auto rhs = parse_pow(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->col  = op.col;
            e->len  = static_cast<int>(op.text.size());
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            lhs = std::move(e);
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_pow(std::string& err) {
        auto lhs = parse_cast(err);
        if (!lhs) return nullptr;
        if (check(TokKind::StarStar)) {
            const Token op = advance();
            auto rhs = parse_pow(err);
            if (!rhs) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Binary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(lhs);
            e->rhs  = std::move(rhs);
            return e;
        }
        return lhs;
    }

    std::unique_ptr<Expr> parse_cast(std::string& err) {
        auto expr = parse_unary(err);
        if (!expr) return nullptr;
        while (match(TokKind::KwAs)) {
            F1uxType t;
            if (!parse_type(t, err)) return nullptr;
            auto cast = std::make_unique<Expr>();
            cast->kind        = Expr::Kind::Cast;
            cast->line        = expr->line;
            cast->lhs         = std::move(expr);
            cast->target_type = std::move(t);
            expr = std::move(cast);
        }
        return expr;
    }

    std::unique_ptr<Expr> parse_unary(std::string& err) {
        if (check(TokKind::Minus) || check(TokKind::Bang) || check(TokKind::KwNot) ||
            check(TokKind::Tilde) || check(TokKind::Amp) || check(TokKind::Star)) {
            const Token op = advance();
            auto sub = parse_unary(err);
            if (!sub) return nullptr;
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::Unary;
            e->op   = op.text;
            e->line = op.line;
            e->lhs  = std::move(sub);
            return e;
        }
        return parse_postfix(err);
    }

    std::unique_ptr<Expr> parse_postfix(std::string& err) {
        auto expr = parse_primary(err);
        if (!expr) return nullptr;

        while (true) {
            if (match(TokKind::Dot)) {
                if (!check(TokKind::Ident)) {
                    err = error_at("Expected field or method name after '.'");
                    return nullptr;
                }
                const Token fld = advance();
                /* '[' после поля — это generic-вызов field[T](...) только если
                   после ']' действительно идёт '('. Иначе это обычная индексация:
                   st.lines[i], buf.arr[0] и т.п. */
                bool is_generic = false;
                F1uxType tparam;
                size_t save_pos = pos_;
                if (check(TokKind::LBracket)) {
                    advance();
                    std::string t_err;
                    if (parse_type(tparam, t_err) && check(TokKind::RBracket)) {
                        advance();
                        if (check(TokKind::LParen)) {
                            is_generic = true;
                    } else {
                            pos_ = save_pos;
                        }
                    } else {
                        pos_ = save_pos;
                    }
                } else if (check(TokKind::LParen)) {
                    is_generic = true;
                }
                if (is_generic) {
                    if (!match(TokKind::LParen)) {
                        err = error_at("Expected '(' after method name");
                        return nullptr;
                    }
                    auto skip_ws_in_parens = [&]() {
                        while (check(TokKind::Newline) || check(TokKind::Indent) || check(TokKind::Dedent)) {
                            advance();
                        }
                    };
                    std::vector<std::unique_ptr<Expr>> args;
                    std::vector<std::string> arg_names;
                    skip_ws_in_parens();
                    if (!check(TokKind::RParen)) {
                        do {
                            skip_ws_in_parens();
                            if (check(TokKind::RParen)) break;
                            std::string aname;
                            if (check(TokKind::Ident) && (peek(1).kind == TokKind::Assign || peek(1).kind == TokKind::Colon)) {
                                aname = advance().text;
                                advance();
                            }
                            auto arg = parse_expr(err);
                            if (!arg) return nullptr;
                            args.push_back(std::move(arg));
                            arg_names.push_back(std::move(aname));
                            skip_ws_in_parens();
                        } while (match(TokKind::Comma));
                    }
                    skip_ws_in_parens();
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected ')' after method arguments");
                        return nullptr;
                    }
                    auto mc = std::make_unique<Expr>();
                    mc->kind        = Expr::Kind::MethodCall;
                    mc->op          = fld.text;
                    mc->line        = fld.line;
                    mc->col         = fld.col;
                    mc->len         = std::max(1, static_cast<int>(fld.text.size()));
                    mc->lhs         = std::move(expr);
                    mc->args        = std::move(args);
                    mc->arg_names   = std::move(arg_names);
                    mc->target_type = std::move(tparam);
                    expr = std::move(mc);
                } else {
                    auto access = std::make_unique<Expr>();
                    access->kind = Expr::Kind::Unary;
                    access->op   = "." + fld.text;
                    access->line = fld.line;
                    access->col  = fld.col;
                    access->len  = std::max(1, static_cast<int>(fld.text.size()));
                    access->lhs  = std::move(expr);
                    expr = std::move(access);
                }
            } else if (match(TokKind::LBracket)) {
                auto idx = parse_expr(err);
                if (!idx) return nullptr;
                if (match(TokKind::DotDot)) {
                    auto end_e = parse_expr(err);
                    if (!end_e) return nullptr;
                    if (!match(TokKind::RBracket)) {
                        err = error_at("Expected ']' after slice range");
                        return nullptr;
                    }
                    auto sl = std::make_unique<Expr>();
                    sl->kind = Expr::Kind::SliceExpr;
                    sl->line = expr->line;
                    sl->lhs  = std::move(expr);
                    sl->args.push_back(std::move(idx));
                    sl->args.push_back(std::move(end_e));
                    expr = std::move(sl);
                } else {
                    if (!match(TokKind::RBracket)) {
                        err = error_at(check(TokKind::Comma)
                                           ? "Expected ']' after index\nHint: use a[i][j] for 2D indexing instead of a[i, j]"
                                           : "Expected ']' after index");
                        return nullptr;
                    }
                    auto ix = std::make_unique<Expr>();
                    ix->kind = Expr::Kind::Index;
                    ix->line = expr->line;
                    ix->lhs  = std::move(expr);
                    ix->rhs  = std::move(idx);
                    expr = std::move(ix);
                }
            } else {
                break;
            }
        }
        return expr;
    }

    std::unique_ptr<Expr> parse_primary(std::string& err) {
        const Token& t = peek();

        if (match(TokKind::IntLit)) {
            auto e = std::make_unique<Expr>();
            e->kind       = Expr::Kind::IntLit;
            e->int_val    = t.int_val;
            e->has_suffix = t.has_suffix;
            e->lit_type   = t.suffix_type;
            e->line       = t.line;
            return e;
        }
        if (match(TokKind::FloatLit)) {
            auto e = std::make_unique<Expr>();
            e->kind       = Expr::Kind::FloatLit;
            e->float_val  = t.float_val;
            e->has_suffix = t.has_suffix;
            e->lit_type   = t.suffix_type;
            e->line       = t.line;
            return e;
        }
        if (match(TokKind::KwTrue)) {
            auto e = std::make_unique<Expr>();
            e->kind     = Expr::Kind::BoolLit;
            e->bool_val = true;
            e->line     = t.line;
            return e;
        }
        if (match(TokKind::KwFalse)) {
            auto e = std::make_unique<Expr>();
            e->kind     = Expr::Kind::BoolLit;
            e->bool_val = false;
            e->line     = t.line;
            return e;
        }
        if (match(TokKind::StrLit)) {
            auto e = std::make_unique<Expr>();
            e->kind    = Expr::Kind::StrLit;
            e->str_val = t.text;
            e->line    = t.line;
            return e;
        }
        if (match(TokKind::LBracket)) {
            auto e = std::make_unique<Expr>();
            e->kind = Expr::Kind::ArrayLit;
            e->line = t.line;
            if (!check(TokKind::RBracket)) {
                do {
                    auto item = parse_expr(err);
                    if (!item) return nullptr;
                    e->args.push_back(std::move(item));
                } while (match(TokKind::Comma));
            }
            if (!match(TokKind::RBracket)) {
                err = error_at("Expected ']' after array literal");
                return nullptr;
            }
            return e;
        }
        if (match(TokKind::LParen)) {
            auto inner = parse_expr(err);
            if (!inner) return nullptr;
            if (!match(TokKind::RParen)) {
                err = error_at("Expected ')'");
                return nullptr;
            }
            return inner;
        }

        if (check(TokKind::Ident)) {
            const Token id = advance();

            if (id.text == "sizeof" && match(TokKind::LBracket)) {
                F1uxType st_type;
                if (!parse_type(st_type, err)) return nullptr;
                if (!match(TokKind::RBracket)) {
                    err = error_at("Expected ']' in sizeof[T]");
                    return nullptr;
                }
                if (match(TokKind::LParen)) {
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected '()' after sizeof[T]");
                        return nullptr;
                    }
                }
                auto e = std::make_unique<Expr>();
                e->kind        = Expr::Kind::SizeOf;
                e->line        = id.line;
                e->target_type = std::move(st_type);
                return e;
            }

            if (id.text == "tensor" && match(TokKind::LBracket)) {
                F1uxType elem;
                if (!parse_type(elem, err)) return nullptr;
                std::vector<int64_t> dims;
                while (match(TokKind::Comma)) {
                    if (!check(TokKind::IntLit)) {
                        err = error_at("Expected integer dimension in tensor[...]");
                        return nullptr;
                    }
                    dims.push_back(advance().int_val);
                }
                if (!match(TokKind::RBracket)) {
                    err = error_at("Expected ']' in tensor[...]");
                    return nullptr;
                }
                if (match(TokKind::LParen)) {
                    if (!match(TokKind::RParen)) {
                        err = error_at("Expected '()' after tensor[...]");
                        return nullptr;
                    }
                }
                auto e = std::make_unique<Expr>();
                e->kind        = Expr::Kind::TensorAlloc;
                e->line        = id.line;
                e->target_type = F1uxType::make_tensor(std::move(dims));
                return e;
            }

            if (match(TokKind::LParen)) {
                std::vector<std::unique_ptr<Expr>> args;
                std::vector<std::string> arg_names;
                auto skip_ws_in_parens = [&]() {
                    while (check(TokKind::Newline) || check(TokKind::Indent) || check(TokKind::Dedent)) {
                        advance();
                    }
                };
                skip_ws_in_parens();
                if (!check(TokKind::RParen)) {
                    do {
                        skip_ws_in_parens();
                        if (check(TokKind::RParen)) break;
                        std::string aname;
                        if (check(TokKind::Ident) && (peek(1).kind == TokKind::Assign || peek(1).kind == TokKind::Colon)) {
                            aname = advance().text;
                            advance();
                        }
                        auto arg = parse_expr(err);
                        if (!arg) return nullptr;
                        args.push_back(std::move(arg));
                        arg_names.push_back(std::move(aname));
                        skip_ws_in_parens();
                    } while (match(TokKind::Comma));
                }
                skip_ws_in_parens();
                if (!match(TokKind::RParen)) {
                    err = error_at("Expected ')' after arguments");
                    return nullptr;
                }
                if (id.text == "vec2" || id.text == "vec3" || id.text == "vec4") {
                    auto e = std::make_unique<Expr>();
                    e->kind = Expr::Kind::VecCtor;
                    e->op   = id.text;
                    e->line = id.line;
                    e->args = std::move(args);
                    return e;
                }
                auto e = std::make_unique<Expr>();
                e->kind      = Expr::Kind::Call;
                e->str_val   = id.text;
                e->line      = id.line;
                e->col       = id.col;
                e->len       = std::max(1, static_cast<int>(id.text.size()));
                e->args      = std::move(args);
                e->arg_names = std::move(arg_names);
                return e;
            }

            auto e = std::make_unique<Expr>();
            e->kind    = Expr::Kind::Var;
            e->str_val = id.text;
            e->line    = id.line;
            e->col     = id.col;
            e->len     = std::max(1, static_cast<int>(id.text.size()));
            return e;
        }

        err = error_at("Unexpected token in expression: '" + t.text + "'");
        return nullptr;
    }
};

struct FnSig {
    std::string           c_name;
    std::vector<F1uxType> params;
    F1uxType              ret;
    bool                  is_variadic = false;
};

struct LocalVar {
    F1uxType type;
    int64_t  rbp_offset = 0;
};

struct StringLiteral {
    std::string label;
    std::string value;
};

struct FloatLiteral {
    std::string label;
    uint64_t    bits   = 0;
    bool        is_f64 = true;
};

class X64Emitter {
public:
    X64Emitter(const ModuleAST& mod, const CodegenOptions& opts)
        : mod_(mod), opts_(opts), abi_(Codegen::abi_for_target(opts.target)) {
        register_builtin_sigs();
        for (const auto& fn : mod_.functions) {
            FnSig sig;
            sig.c_name      = fn.name;
            sig.ret         = fn.return_type;
            sig.is_variadic = fn.is_variadic;
            for (const auto& p : fn.params) {
                sig.params.push_back(p.type);
            }
            fn_sigs_[fn.name] = std::move(sig);
            fn_decls_[fn.name] = &fn;
        }
        for (const auto& c : mod_.constants) {
            const_decls_[c.name] = &c;
        }
        for (const auto& s : mod_.structs) {
            struct_decls_[s.name] = &s;
        }
        for (const auto& e : mod_.enums) {
            enum_decls_[e.name] = &e;
        }
    }

    bool emit(std::string& out_asm, std::string& out_error) {
        if (opts_.kernel_mode && !validate_kernel_mode(out_error)) {
            return false;
        }
        if (!evaluate_comptime_constants(out_error)) {
            return false;
        }
        std::ostringstream code;
        for (const auto& fn : mod_.functions) {
            if (fn.is_extern) {
                continue;
            }
            if (!emit_function(fn, code, out_error)) {
                return false;
            }
        }

        std::ostringstream full;
        full << ".intel_syntax noprefix\n";
        if (opts_.emit_comments) {
            full << "# Generated by F1ux Codegen (target="
                 << target_platform_name(opts_.target) << ")\n";
            for (const auto& fn : mod_.functions) {
                if (fn.is_extern) {
                    full << "# extern \"" << fn.extern_lib << "\" " << fn.name << "\n";
                }
            }
        }

        emit_rodata_section(full);
        emit_global_data_sections(full);
        emit_text_header(full);
        full << code.str();

        if (abi_ == TargetABI::LinuxSysV) {
            full << "\n.section .note.GNU-stack,\"\",@progbits\n";
        }

        out_asm = full.str();
        return true;
    }

private:
    const ModuleAST&                       mod_;
    const CodegenOptions&                  opts_;
    TargetABI                              abi_;
    std::unordered_map<std::string, FnSig> fn_sigs_;
    std::unordered_map<std::string, const FnDecl*> fn_decls_;
    std::unordered_map<std::string, const ConstDecl*> const_decls_;
    std::unordered_map<std::string, const StructDecl*> struct_decls_;
    std::unordered_map<std::string, const EnumDecl*>   enum_decls_;
    std::vector<std::vector<Stmt*>>                    defer_scopes_;
    std::vector<size_t>                                loop_defer_depths_;

    struct ComptimeVal {
        bool    is_float = false;
        bool    is_arr   = false;
        int64_t ival     = 0;
        double  fval     = 0.0;
        std::vector<ComptimeVal> arr;
        double as_f64() const { return is_float ? fval : static_cast<double>(ival); }
        int64_t as_i64() const { return is_float ? static_cast<int64_t>(fval) : ival; }
    };
    struct RodataBlob {
        std::string          label;
        std::vector<uint8_t> bytes;
    };
    std::unordered_map<std::string, ComptimeVal> comptime_scalars_;
    std::unordered_map<std::string, std::string> comptime_arr_labels_;
    std::vector<RodataBlob>                      rodata_blobs_;

    bool eval_ct_expr(const Expr* e, std::unordered_map<std::string, ComptimeVal>& env,
                      ComptimeVal& out, int depth, std::string& err) {
        if (!e) return false;
        if (depth > 64) { err = "Comptime recursion limit exceeded"; return false; }
        switch (e->kind) {
            case Expr::Kind::IntLit:
                out = {false, false, e->int_val, 0.0, {}};
                if (e->has_suffix && e->lit_type.is_float()) { out.is_float = true; out.fval = static_cast<double>(e->int_val); }
                return true;
            case Expr::Kind::FloatLit:
                out = {true, false, 0, e->float_val, {}};
                return true;
            case Expr::Kind::BoolLit:
                out = {false, false, e->bool_val ? 1 : 0, 0.0, {}};
                return true;
            case Expr::Kind::Var: {
                auto it = env.find(e->str_val);
                if (it != env.end()) { out = it->second; return true; }
                auto sit = comptime_scalars_.find(e->str_val);
                if (sit != comptime_scalars_.end()) { out = sit->second; return true; }
                auto cit = const_decls_.find(e->str_val);
                if (cit != const_decls_.end() && cit->second->value && !cit->second->is_mutable) {
                    return eval_ct_expr(cit->second->value.get(), env, out, depth + 1, err);
                }
                err = "Non-comptime identifier '" + e->str_val + "'";
                return false;
            }
            case Expr::Kind::Cast: {
                if (!eval_ct_expr(e->lhs.get(), env, out, depth + 1, err)) return false;
                if (e->target_type.is_float()) { out.fval = out.as_f64(); out.is_float = true; }
                else                           { out.ival = out.as_i64(); out.is_float = false; }
                return true;
            }
            case Expr::Kind::ArrayLit: {
                out = ComptimeVal{};
                out.is_arr = true;
                for (const auto& a : e->args) {
                    ComptimeVal item;
                    if (!eval_ct_expr(a.get(), env, item, depth + 1, err)) return false;
                    out.arr.push_back(std::move(item));
                }
                return true;
            }
            case Expr::Kind::Index: {
                ComptimeVal arr, idx;
                if (!eval_ct_expr(e->lhs.get(), env, arr, depth + 1, err)) return false;
                if (!eval_ct_expr(e->rhs.get(), env, idx, depth + 1, err)) return false;
                const size_t k = static_cast<size_t>(idx.as_i64());
                if (!arr.is_arr || k >= arr.arr.size()) { err = "Comptime index out of bounds"; return false; }
                out = arr.arr[k];
                return true;
            }
            case Expr::Kind::Unary: {
                if (!eval_ct_expr(e->lhs.get(), env, out, depth + 1, err)) return false;
                if (e->op == "-") {
                    if (out.is_float) out.fval = -out.fval; else out.ival = -out.ival;
                } else if (e->op == "!" || e->op == "not") {
                    out = {false, false, (out.as_i64() == 0) ? 1 : 0, 0.0, {}};
                } else if (e->op == "~") {
                    out = {false, false, ~out.as_i64(), 0.0, {}};
                }
                return true;
            }
            case Expr::Kind::Binary: {
                ComptimeVal l, r;
                if (!eval_ct_expr(e->lhs.get(), env, l, depth + 1, err)) return false;
                if (!eval_ct_expr(e->rhs.get(), env, r, depth + 1, err)) return false;
                const bool flt = l.is_float || r.is_float;
                if (flt) {
                    const double a = l.as_f64(), b = r.as_f64();
                    if (e->op == "+")       out = {true, false, 0, a + b, {}};
                    else if (e->op == "-")  out = {true, false, 0, a - b, {}};
                    else if (e->op == "*")  out = {true, false, 0, a * b, {}};
                    else if (e->op == "/")  out = {true, false, 0, a / b, {}};
                    else if (e->op == "**") out = {true, false, 0, std::pow(a, b), {}};
                    else if (e->op == "<")  out = {false, false, a < b, 0.0, {}};
                    else if (e->op == "<=") out = {false, false, a <= b, 0.0, {}};
                    else if (e->op == ">")  out = {false, false, a > b, 0.0, {}};
                    else if (e->op == ">=") out = {false, false, a >= b, 0.0, {}};
                    else if (e->op == "==") out = {false, false, a == b, 0.0, {}};
                    else if (e->op == "!=") out = {false, false, a != b, 0.0, {}};
                } else {
                    const int64_t a = l.as_i64(), b = r.as_i64();
                    if (e->op == "+")       out = {false, false, a + b, 0.0, {}};
                    else if (e->op == "-")  out = {false, false, a - b, 0.0, {}};
                    else if (e->op == "*")  out = {false, false, a * b, 0.0, {}};
                    else if (e->op == "/")  out = {false, false, b ? (a / b) : 0, 0.0, {}};
                    else if (e->op == "%")  out = {false, false, b ? (a % b) : 0, 0.0, {}};
                    else if (e->op == "<<") out = {false, false, a << b, 0.0, {}};
                    else if (e->op == ">>") out = {false, false, a >> b, 0.0, {}};
                    else if (e->op == "&")  out = {false, false, a & b, 0.0, {}};
                    else if (e->op == "|")  out = {false, false, a | b, 0.0, {}};
                    else if (e->op == "^")  out = {false, false, a ^ b, 0.0, {}};
                    else if (e->op == "**") out = {false, false, static_cast<int64_t>(std::pow(static_cast<double>(a), static_cast<double>(b))), 0.0, {}};
                    else if (e->op == "<")  out = {false, false, a < b, 0.0, {}};
                    else if (e->op == "<=") out = {false, false, a <= b, 0.0, {}};
                    else if (e->op == ">")  out = {false, false, a > b, 0.0, {}};
                    else if (e->op == ">=") out = {false, false, a >= b, 0.0, {}};
                    else if (e->op == "==") out = {false, false, a == b, 0.0, {}};
                    else if (e->op == "!=") out = {false, false, a != b, 0.0, {}};
                    else if (e->op == "and")out = {false, false, (a && b) ? 1 : 0, 0.0, {}};
                    else if (e->op == "or") out = {false, false, (a || b) ? 1 : 0, 0.0, {}};
                }
                return true;
            }
            case Expr::Kind::MethodCall:
            case Expr::Kind::Call: {
                const std::string fn_name = (e->kind == Expr::Kind::MethodCall) ? e->op : e->str_val;
                std::vector<ComptimeVal> args;
                for (const auto& a : e->args) {
                    ComptimeVal v;
                    if (!eval_ct_expr(a.get(), env, v, depth + 1, err)) return false;
                    args.push_back(std::move(v));
                }
                if (fn_name == "sin" && args.size() == 1)   { out = {true, false, 0, std::sin(args[0].as_f64()), {}}; return true; }
                if (fn_name == "cos" && args.size() == 1)   { out = {true, false, 0, std::cos(args[0].as_f64()), {}}; return true; }
                if (fn_name == "sqrt" && args.size() == 1)  { out = {true, false, 0, std::sqrt(args[0].as_f64()), {}}; return true; }
                if (fn_name == "floor" && args.size() == 1) { out = {true, false, 0, std::floor(args[0].as_f64()), {}}; return true; }
                if (fn_name == "ceil" && args.size() == 1)  { out = {true, false, 0, std::ceil(args[0].as_f64()), {}}; return true; }
                if (fn_name == "pow" && args.size() == 2)   { out = {true, false, 0, std::pow(args[0].as_f64(), args[1].as_f64()), {}}; return true; }
                auto dit = fn_decls_.find(fn_name);
                if (dit != fn_decls_.end() && !dit->second->is_extern) {
                    const FnDecl* fn = dit->second;
                    std::unordered_map<std::string, ComptimeVal> sub_env;
                    for (size_t i = 0; i < fn->params.size() && i < args.size(); ++i) {
                        sub_env[fn->params[i].name] = args[i];
                    }
                    bool returned = false;
                    ComptimeVal ret_val;
                    for (const auto& st : fn->body) {
                        if (!eval_ct_stmt(st.get(), sub_env, returned, ret_val, depth + 1, err)) return false;
                        if (returned) break;
                    }
                    out = ret_val;
                    return true;
                }
                err = "Function '" + fn_name + "' is not pure comptime";
                return false;
            }
            default:
                return false;
        }
    }

    bool eval_ct_stmt(const Stmt* st, std::unordered_map<std::string, ComptimeVal>& env,
                      bool& returned, ComptimeVal& ret_val, int depth, std::string& err) {
        if (!st) return true;
        switch (st->kind) {
            case Stmt::Kind::Pass: return true;
            case Stmt::Kind::Return:
                returned = true;
                if (st->expr) return eval_ct_expr(st->expr.get(), env, ret_val, depth, err);
                return true;
            case Stmt::Kind::VarDecl: {
                ComptimeVal v;
                if (st->expr) {
                    if (!eval_ct_expr(st->expr.get(), env, v, depth, err)) return false;
                } else if (st->var_type.kind == TypeKind::Array) {
                    v.is_arr = true;
                    const bool flt = st->var_type.elem_type && st->var_type.elem_type->is_float();
                    v.arr.assign(static_cast<size_t>(st->var_type.array_len), ComptimeVal{flt, false, 0, 0.0, {}});
                }
                env[st->var_name] = std::move(v);
                return true;
            }
            case Stmt::Kind::Assign: {
                ComptimeVal v;
                if (!eval_ct_expr(st->expr.get(), env, v, depth, err)) return false;
                if (!st->lhs_expr) {
                    env[st->var_name] = std::move(v);
                } else if (st->lhs_expr->kind == Expr::Kind::Index && st->lhs_expr->lhs->kind == Expr::Kind::Var) {
                    ComptimeVal idx;
                    if (!eval_ct_expr(st->lhs_expr->rhs.get(), env, idx, depth, err)) return false;
                    auto& arr = env[st->lhs_expr->lhs->str_val];
                    const size_t k = static_cast<size_t>(idx.as_i64());
                    if (arr.is_arr && k < arr.arr.size()) arr.arr[k] = std::move(v);
                }
                return true;
            }
            case Stmt::Kind::If: {
                ComptimeVal c;
                if (!eval_ct_expr(st->expr.get(), env, c, depth, err)) return false;
                const auto& blk = (c.as_i64() != 0) ? st->body : st->else_body;
                for (const auto& s : blk) {
                    if (!eval_ct_stmt(s.get(), env, returned, ret_val, depth, err)) return false;
                    if (returned) return true;
                }
                return true;
            }
            case Stmt::Kind::ForRange: {
                ComptimeVal sv, ev, stp{false, false, 1, 0.0, {}};
                if (!eval_ct_expr(st->range_start.get(), env, sv, depth, err)) return false;
                if (!eval_ct_expr(st->range_end.get(), env, ev, depth, err)) return false;
                if (st->range_step && !eval_ct_expr(st->range_step.get(), env, stp, depth, err)) return false;
                int64_t cur = sv.as_i64(), end = ev.as_i64(), step = stp.as_i64();
                for (int iter = 0; iter < 100000; ++iter) {
                    if (step >= 0 ? (st->range_inclusive ? cur > end : cur >= end)
                                  : (st->range_inclusive ? cur < end : cur <= end)) break;
                    env[st->var_name] = {false, false, cur, 0.0, {}};
                    for (const auto& s : st->body) {
                        if (!eval_ct_stmt(s.get(), env, returned, ret_val, depth, err)) return false;
                        if (returned) return true;
                    }
                    cur += step;
                }
                return true;
            }
            default:
                return true;
        }
    }

    bool evaluate_comptime_constants(std::string& err) {
        for (const auto& c : mod_.constants) {
            if (c.is_mutable || !c.value) continue;
            if (c.value->kind == Expr::Kind::IntLit || c.value->kind == Expr::Kind::FloatLit ||
                c.value->kind == Expr::Kind::BoolLit || c.value->kind == Expr::Kind::StrLit) {
                continue;
            }
            std::unordered_map<std::string, ComptimeVal> env;
            ComptimeVal res;
            if (!eval_ct_expr(c.value.get(), env, res, 0, err)) return false;
            if (res.is_arr) {
                RodataBlob blob;
                blob.label = ".LC_ct_" + c.name;
                F1uxType elem_t = (c.has_explicit_type && c.type.kind == TypeKind::Array && c.type.elem_type)
                                ? *c.type.elem_type
                                : F1uxType::make((!res.arr.empty() && res.arr[0].is_float) ? TypeKind::F64 : TypeKind::I64);
                const int64_t esz = elem_t.size_bytes();
                blob.bytes.resize(res.arr.size() * static_cast<size_t>(esz), 0);
                for (size_t i = 0; i < res.arr.size(); ++i) {
                    uint8_t* dst = blob.bytes.data() + i * static_cast<size_t>(esz);
                    if (elem_t.kind == TypeKind::F32) {
                        float v = static_cast<float>(res.arr[i].as_f64());
                        std::memcpy(dst, &v, 4);
                    } else if (elem_t.kind == TypeKind::F64) {
                        double v = res.arr[i].as_f64();
                        std::memcpy(dst, &v, 8);
                    } else {
                        int64_t v = res.arr[i].as_i64();
                        std::memcpy(dst, &v, static_cast<size_t>(std::min<int64_t>(8, esz)));
                    }
                }
                comptime_arr_labels_[c.name] = blob.label;
                rodata_blobs_.push_back(std::move(blob));
            } else {
                comptime_scalars_[c.name] = res;
            }
        }
        return true;
    }
    std::vector<StringLiteral>             str_lits_;
    std::vector<FloatLiteral>              float_lits_;
    int                                    label_seq_ = 0;

    std::ostringstream                             body_os_;
    std::unordered_map<std::string, LocalVar>      locals_;
    std::vector<std::pair<std::string, std::string>> loop_labels_;
    std::string                                    cur_epilogue_label_;
    int64_t                                        cur_stack_bytes_    = 0;
    int64_t                                        max_out_stack_args_ = 0;
    bool                                           has_hidden_sret_    = false;
    int64_t                                        hidden_sret_slot_   = 0;
    F1uxType                                       cur_ret_type_       = F1uxType::make(TypeKind::Void);
    // тип слота назначения для текущей записи агрегата (нужен литералам массивов,
    // чтобы брать размер элемента из объявленного типа, а не из выведенного i64)
    const F1uxType*                                slot_dst_type_      = nullptr;

    std::string lbl_prefix() const {
        return (abi_ == TargetABI::MacosSysV) ? "L" : ".L";
    }
    std::string new_label(const std::string& hint) {
        return lbl_prefix() + hint + "_" + std::to_string(label_seq_++);
    }
    std::string mangle_sym(const std::string& name) const {
        return (abi_ == TargetABI::MacosSysV) ? ("_" + name) : name;
    }

    std::string intern_string(const std::string& val) {
        for (const auto& s : str_lits_) {
            if (s.value == val) return s.label;
        }
        const std::string lbl = new_label("str");
        str_lits_.push_back({lbl, val});
        return lbl;
    }

    std::string intern_f64(double v) {
        uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        for (const auto& fl : float_lits_) {
            if (fl.is_f64 && fl.bits == bits) return fl.label;
        }
        const std::string lbl = new_label("f64");
        float_lits_.push_back({lbl, bits, true});
        return lbl;
    }

    std::string intern_f32(float v) {
        uint32_t bits32 = 0;
        std::memcpy(&bits32, &v, sizeof(bits32));
        const uint64_t bits = bits32;
        for (const auto& fl : float_lits_) {
            if (!fl.is_f64 && fl.bits == bits) return fl.label;
        }
        const std::string lbl = new_label("f32");
        float_lits_.push_back({lbl, bits, false});
        return lbl;
    }

    int64_t alloc_stack(int64_t size, int64_t align = 8) {
        const int64_t a = std::max<int64_t>(8, align);
        cur_stack_bytes_ = (cur_stack_bytes_ + a - 1) & ~(a - 1);
        cur_stack_bytes_ += std::max<int64_t>(8, (size + 7) & ~7LL);
        return cur_stack_bytes_;
    }

    void register_builtin_sigs() {
        const auto i32 = F1uxType::make(TypeKind::I32);
        const auto i64 = F1uxType::make(TypeKind::I64);
        const auto f32 = F1uxType::make(TypeKind::F32);
        const auto f64 = F1uxType::make(TypeKind::F64);
        const auto bl  = F1uxType::make(TypeKind::Bool);
        const auto st  = F1uxType::make(TypeKind::Str);
        const auto vd  = F1uxType::make(TypeKind::Void);
        const auto ptr = F1uxType::make_ptr(vd);
        const auto v2  = F1uxType::make(TypeKind::Vec2);
        const auto v3  = F1uxType::make(TypeKind::Vec3);
        const auto v4  = F1uxType::make(TypeKind::Vec4);
        const auto tns = F1uxType::make_tensor({});

        auto add = [&](const std::string& name, std::vector<F1uxType> p, F1uxType r) {
            fn_sigs_[name] = FnSig{name, std::move(p), std::move(r), false};
        };

        add("f1ux_print_str",        {st},             vd);
        add("f1ux_println_str",      {st},             vd);
        add("f1ux_print_cstr",       {ptr},            vd);
        add("f1ux_print_i64",        {i64},            vd);
        add("f1ux_print_f64",        {f64},            vd);
        add("f1ux_print_bool",       {bl},             vd);
        add("f1ux_print_newline",    {},               vd);
        add("f1ux_str_from_cstr",    {ptr},            st);
        add("f1ux_str_concat",       {ptr, st, st},    st);
        add("f1ux_str_eq",           {st, st},         bl);
        add("f1ux_file_exists",      {ptr},            bl);
        add("f1ux_read_entire_file", {ptr, ptr},       st);
        add("f1ux_write_entire_file",{ptr, ptr, i64},  bl);

        add("f1ux_aligned_alloc",        {i64, i64},      ptr);
        add("f1ux_aligned_free",         {ptr},           vd);
        add("f1ux_arena_create",         {i64},           ptr);
        add("f1ux_arena_alloc_aligned",  {ptr, i64, i64}, ptr);
        add("f1ux_arena_alloc",          {ptr, i64},      ptr);
        add("f1ux_arena_reset",          {ptr},           vd);
        add("f1ux_arena_destroy",        {ptr},           vd);

        add("f1ux_tensor_create",      {i64, ptr},        tns);
        add("f1ux_tensor_create_1d",   {i64},             tns);
        add("f1ux_tensor_create_2d",   {i64, i64},        tns);
        add("f1ux_tensor_create_3d",   {i64, i64, i64},   tns);
        add("f1ux_tensor_destroy",     {tns},             vd);
        add("f1ux_zeros_2d",           {i64, i64},        tns);
        add("f1ux_randn_2d",           {i64, i64},        tns);
        add("f1ux_tensor_fill_zeros",  {tns},             vd);
        add("f1ux_tensor_fill_randn",  {tns},             vd);
        add("f1ux_ml_seed",            {i64},             vd);
        add("f1ux_matmul",             {tns, tns, tns},   vd);
        add("f1ux_tensor_add",         {tns, tns, tns},   vd);
        add("f1ux_relu",               {tns, tns},        vd);
        add("f1ux_tensor_scale",       {tns, f32, tns},   vd);
        add("f1ux_softmax",            {tns, tns},        vd);
        add("f1ux_tensor_dot",         {tns, tns},        f32);
        add("f1ux_tensor_sum",         {tns},             f32);
        add("f1ux_tensor_get",         {tns, i64},        f32);
        add("f1ux_tensor_set",         {tns, i64, f32},   vd);
        add("f1ux_tensor_get_2d",      {tns, i64, i64},   f32);
        add("f1ux_tensor_set_2d",      {tns, i64, i64, f32}, vd);
        add("f1ux_tensor_print",       {tns},             vd);
        add("f1ux_ml_has_cuda",        {},                bl);
        add("f1ux_ml_has_rocm",        {},                bl);
        add("f1ux_ml_set_device",      {ptr},             bl);
        add("f1ux_ml_device",          {},                st);
        add("f1ux_tensor_add_new",     {tns, tns},        tns);
        add("f1ux_tensor_mul_new",     {tns, tns},        tns);
        add("f1ux_tensor_scale_new",   {tns, f32},        tns);
        add("f1ux_tensor_transpose_new",{tns},            tns);
        add("f1ux_silu_new",           {tns},             tns);
        add("f1ux_rms_norm_new",       {tns, tns, f32},   tns);
        add("f1ux_softmax_rows_new",   {tns},             tns);
        add("f1ux_rope_new",           {tns, i64, f32},   tns);
        add("f1ux_rope_neox_new",      {tns, i64, f32},   tns);
        add("f1ux_embedding_new",      {tns, i64},        tns);
        add("f1ux_tensor_argmax",      {tns},             i64);
        add("f1ux_tensor_reshape_2d",  {tns, i64, i64},   tns);
        add("f1ux_load_safetensors",   {ptr, ptr},        tns);
        add("f1ux_kv_cache_update",    {tns, i64, tns},   vd);
        add("f1ux_attention_step",     {tns, tns, tns, i64, i64, i64, i64}, tns);
        add("f1ux_tokenizer_load",     {ptr},             ptr);
        add("f1ux_tokenizer_encode",   {ptr, ptr, ptr},   F1uxType::make_slice(i64));
        add("f1ux_tokenizer_decode",   {ptr, i64},        st);
        add("f1ux_dequant_q8_0",       {ptr, i64, i64, i64}, tns);
        add("f1ux_dequant_q4_k",       {ptr, i64, i64, i64}, tns);
        add("f1ux_dequant_q6_k",       {ptr, i64, i64, i64}, tns);
        add("f1ux_matmul_q8_0",        {tns, ptr, i64, i64}, tns);
        add("f1ux_matmul_q4_k",        {tns, ptr, i64, i64}, tns);
        add("f1ux_matmul_q6_k",        {tns, ptr, i64, i64}, tns);

        add("f1ux_tensor_grad",        {tns},             tns);
        add("f1ux_tensor_zero_grad",   {tns},             vd);
        add("f1ux_gelu_new",           {tns},             tns);
        add("f1ux_matmul_backward",    {tns, tns, tns, tns, tns}, vd);
        add("f1ux_add_backward",       {tns, tns, tns},   vd);
        add("f1ux_bias_add_backward",  {tns, tns},        vd);
        add("f1ux_relu_backward",      {tns, tns, tns},   vd);
        add("f1ux_gelu_backward",      {tns, tns, tns},   vd);
        add("f1ux_silu_backward",      {tns, tns, tns},   vd);
        add("f1ux_softmax_backward",   {tns, tns, tns},   vd);
        add("f1ux_rmsnorm_backward",   {tns, tns, tns, f32, tns, tns}, vd);
        add("f1ux_embedding_backward", {tns, i64, tns},   vd);
        add("f1ux_embedding_backward_batch", {tns, ptr, i64, tns}, vd);
        add("f1ux_mse_loss",           {tns, tns},        f32);
        add("f1ux_mse_loss_backward",  {tns, tns, tns},   vd);
        add("f1ux_cross_entropy_loss", {tns, ptr, i64},   f32);
        add("f1ux_cross_entropy_loss_backward", {tns, ptr, i64, tns}, vd);
        add("f1ux_sgd_create",         {f32, f32},        ptr);
        add("f1ux_sgd_step",           {ptr, ptr, i64},   vd);
        add("f1ux_sgd_set_lr",         {ptr, f32},        vd);
        add("f1ux_sgd_destroy",        {ptr},             vd);
        add("f1ux_adamw_create",       {f32, f32, f32, f32, f32}, ptr);
        add("f1ux_adamw_step",         {ptr, ptr, i64},   vd);
        add("f1ux_adamw_set_lr",       {ptr, f32},        vd);
        add("f1ux_adamw_destroy",      {ptr},             vd);
        add("f1ux_clip_grad_norm",     {ptr, i64, f32},   f32);
        add("f1ux_cosine_annealing_lr",{i64, i64, f32, f32}, f32);
        add("f1ux_xavier_uniform",     {tns, i64, i64},   vd);
        add("f1ux_kaiming_normal",     {tns, i64},        vd);
        add("f1ux_save_safetensors",   {ptr, ptr, ptr, i64}, bl);
        add("f1ux_load_safetensors_into", {ptr, ptr, tns}, bl);

        add("f1ux_mmap_open",          {ptr},             ptr);
        add("f1ux_mmap_close",         {ptr},             vd);
        add("f1ux_mmap_data",          {ptr},             ptr);
        add("f1ux_mmap_size",          {ptr},             i64);

        add("f1ux_rms_norm_into",      {tns, tns, f32, tns}, vd);
        add("f1ux_silu_inplace",       {tns},             vd);
        add("f1ux_silu_mul_into",      {tns, tns, tns},   vd);
        add("f1ux_tensor_add_inplace", {tns, tns},        vd);
        add("f1ux_tensor_mul_inplace", {tns, tns},        vd);
        add("f1ux_rope_inplace",       {tns, i64, f32},   vd);
        add("f1ux_rope_neox_inplace",  {tns, i64, f32},   vd);
        add("f1ux_softmax_rows_inplace",{tns},            vd);
        add("f1ux_matmul_q8_0_into",   {tns, ptr, i64, i64, tns}, vd);
        add("f1ux_matmul_q4_k_into",   {tns, ptr, i64, i64, tns}, vd);
        add("f1ux_matmul_q6_k_into",   {tns, ptr, i64, i64, tns}, vd);
        add("f1ux_attention_step_into",{tns, tns, tns, i64, i64, i64, i64, tns}, vd);
        add("f1ux_ml_gpu_sync",        {},                vd);
        add("f1ux_ml_to_cpu",          {tns},             vd);
        add("f1ux_tensor_is_contiguous", {tns},           bl);
        add("f1ux_tensor_slice",       {tns, i64, i64, i64}, tns);
        add("f1ux_tensor_transpose_view", {tns},          tns);
        add("f1ux_tensor_reshape_view", {tns, i64, i64},  tns);

        add("f1ux_gfx_run_loop",       {i32, i32, ptr, ptr, ptr}, vd);
        add("f1ux_gfx_set_vsync",      {bl},              vd);
        add("f1ux_gfx_quit",           {},                vd);
        add("f1ux_begin_frame",        {v4},              vd);
        add("f1ux_end_frame",          {},                vd);
        add("f1ux_screen_width",       {},                i32);
        add("f1ux_screen_height",      {},                i32);
        add("f1ux_color",              {f32, f32, f32, f32}, v4);
        add("f1ux_draw_rect",          {f32, f32, f32, f32, v4}, vd);
        add("f1ux_draw_rect_rounded",  {f32, f32, f32, f32, f32, v4}, vd);
        add("f1ux_gfx_load_texture_out",{ptr, ptr},       vd);
        add("f1ux_gfx_texture_destroy",{ptr},             vd);
        add("f1ux_gfx_begin_2d",       {ptr},             vd);
        add("f1ux_gfx_end_2d",         {},                vd);
        add("f1ux_draw_texture",       {ptr, f32, f32, f32, f32, v4}, vd);
        add("f1ux_draw_sprite",        {ptr, f32, f32, f32, f32, f32, f32, f32, f32, f32, v4}, vd);
        add("f1ux_draw_circle",        {f32, f32, f32, v4}, vd);
        add("f1ux_draw_line",          {f32, f32, f32, f32, f32, v4}, vd);
        add("f1ux_draw_text",          {ptr, f32, f32, f32, v4}, vd);
        add("f1ux_draw_text_n",        {ptr, i64, f32, f32, f32, v4}, vd);
        add("f1ux_measure_text_n",     {ptr, i64, f32},   f32);
        add("f1ux_draw_text_range",    {ptr, i64, i64, f32, f32, f32, v4}, vd);
        add("f1ux_draw_number",        {i64, f32, f32, f32, v4}, vd);
        add("f1ux_input_text",         {},                st);
        add("f1ux_font_load",          {ptr, i32},        ptr);
        add("f1ux_font_set",           {ptr},             vd);
        add("f1ux_font_ready",         {ptr},             bl);
        add("f1ux_font_space_width",   {f32},             f32);
        add("f1ux_clipboard_set",      {ptr, i64},        vd);
        add("f1ux_clipboard_get",      {},                st);
        add("f1ux_run_command",        {ptr},             i32);
        add("f1ux_run_command_quiet",  {ptr},             i32);
        add("f1ux_ui_begin_panel",     {ptr, f32, f32, f32, f32}, vd);
        add("f1ux_ui_end_panel",       {},                vd);
        add("f1ux_ui_button",          {ptr},             bl);
        add("f1ux_ui_slider",          {ptr, ptr, f32, f32}, bl);
        add("f1ux_ui_text",            {ptr},             vd);
        add("f1ux_begin_3d",           {ptr},             vd);
        add("f1ux_end_3d",             {},                vd);
        add("f1ux_draw_cube",          {v3, v3, v4},      vd);
        add("f1ux_draw_grid",          {i32, f32, v4},    vd);
        add("f1ux_load_obj",           {ptr},             ptr);
        add("f1ux_unload_mesh",        {ptr},             vd);
        add("f1ux_delta_time",         {},                f32);
        add("f1ux_elapsed_time",       {},                f64);
        add("f1ux_fps",                {},                i32);
        add("f1ux_key_down",           {i32},             bl);
        add("f1ux_key_pressed",        {i32},             bl);
        add("f1ux_mouse_pos",          {},                v2);
        add("f1ux_mouse_delta",        {},                v2);
        add("f1ux_set_cursor_locked",  {bl},              vd);
        add("f1ux_window_open",        {ptr, i32, i32},   ptr);
        add("f1ux_window_is_open",     {ptr},             bl);
        add("f1ux_window_present",     {ptr},             vd);
        add("f1ux_window_close",       {ptr},             vd);
        add("f1ux_begin_frame",        {v4},              vd);
        add("f1ux_end_frame",          {},                vd);
        add("f1ux_color_rgb8",         {i32, i32, i32, i32}, v4);
        add("f1ux_mouse_button_down",  {i32},             bl);
        add("f1ux_mouse_button_pressed",{i32},            bl);
        add("f1ux_mouse_wheel",        {},                f32);

        add("gfx_begin_row",           {f32, f32, f32, f32, v4}, vd);
        add("gfx_end_row",             {},                vd);
        add("gfx_begin_col",           {f32, f32, f32, f32, v4}, vd);
        add("gfx_end_col",             {},                vd);
        add("gfx_label",               {ptr, f32, v4},    vd);
        add("gfx_button",              {ptr, ptr},        bl);
        add("gfx_slider_float",        {ptr, ptr, ptr, f32, f32}, bl);
        add("gfx_slider_int",          {ptr, ptr, ptr, i32, i32}, bl);
        add("gfx_checkbox",            {ptr, ptr, ptr},   bl);
        add("gfx_progressbar",         {f32, f32},        vd);
        add("gfx_push_id",             {i64},             vd);
        add("gfx_pop_id",              {},                vd);
        add("f1ux_color_hex",          {F1uxType::make(TypeKind::U32)}, v4);
        add("f1ux_gfx3d_begin",        {ptr, ptr},        vd);
        add("f1ux_gfx3d_end",          {},                vd);
        add("f1ux_gfx3d_wireframe",    {bl},              vd);
        add("f1ux_gfx3d_ambient",      {v4, f32},         vd);
        add("f1ux_gfx3d_light_dir",    {v3, v4, f32},     vd);
        add("f1ux_gfx3d_light_point",  {v3, v4, f32, f32}, vd);
        add("f1ux_gfx3d_shader_load_out",        {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_shader_from_source_out", {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_use_shader_ptr",         {ptr},           vd);
        add("f1ux_gfx3d_use_shader_default",     {},              vd);
        add("f1ux_gfx3d_shader_set_i32",         {ptr, ptr, i32}, vd);
        add("f1ux_gfx3d_shader_set_f32",         {ptr, ptr, f32}, vd);
        add("f1ux_gfx3d_shader_set_vec2",        {ptr, ptr, v2},  vd);
        add("f1ux_gfx3d_shader_set_vec3",        {ptr, ptr, v3},  vd);
        add("f1ux_gfx3d_shader_set_vec4",        {ptr, ptr, v4},  vd);
        add("f1ux_gfx3d_shader_set_mat4",        {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_shader_set_texture_ptr", {ptr, ptr, i32, ptr}, vd);
        add("f1ux_gfx3d_shader_destroy",         {ptr},           vd);
        add("f1ux_gfx3d_mesh_create_out",        {ptr, i64, ptr, i64, ptr, i64, ptr, i64, ptr}, vd);
        add("f1ux_gfx3d_mesh_cube_out",          {f32, ptr},      vd);
        add("f1ux_gfx3d_mesh_sphere_out",        {f32, i32, ptr}, vd);
        add("f1ux_gfx3d_mesh_plane_out",         {f32, f32, ptr}, vd);
        add("f1ux_gfx3d_load_obj_out",           {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_load_fbx_out",           {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_mesh_destroy",           {ptr},           vd);
        add("f1ux_gfx3d_load_texture_out",       {ptr, ptr},      vd);
        add("f1ux_gfx3d_texture_destroy",        {ptr},           vd);
        add("f1ux_gfx3d_draw_mesh_ptr",          {ptr, v3, v3, v3, v4}, vd);
        add("f1ux_gfx3d_draw_mesh_tex_ptr",      {ptr, ptr, v3, v3, v3, v4}, vd);
        add("f1ux_gfx3d_draw_mesh_mat_ptr",      {ptr, ptr, v4},  vd);
        add("f1ux_gfx3d_draw_line_3d",           {v3, v3, v4},    vd);
        add("f1ux_gfx3d_draw_grid",              {i32, f32},      vd);
        add("f1ux_gfx3d_screen_to_ray_out",      {ptr, ptr, v2, ptr}, vd);
        add("f1ux_gfx3d_load_skinned_fbx_out",   {ptr, ptr, ptr}, vd);
        add("f1ux_gfx3d_skinned_mesh_update",    {ptr, i32, f32}, vd);
        add("f1ux_gfx3d_skinned_mesh_destroy",   {ptr},           vd);
        add("f1ux_gfx3d_draw_skinned_mesh_ptr",  {ptr, v3, v3, v3, v4}, vd);
        add("f1ux_math_check_aabb",              {ptr, ptr},      bl);
        add("f1ux_math_check_sphere",            {ptr, ptr},      bl);
        add("f1ux_math_check_aabb_sphere",       {ptr, ptr},      bl);
        add("f1ux_math_raycast_aabb_out",        {ptr, ptr, ptr}, vd);
        add("f1ux_math_raycast_sphere_out",      {ptr, ptr, ptr}, vd);
        add("f1ux_math_seed",                    {i64},           vd);
        add("f1ux_math_rand_i32",                {i32, i32},      i32);
        add("f1ux_math_rand_f32",                {},              f32);
        add("f1ux_math_rand_range",              {f32, f32},      f32);
        add("f1ux_gamepad_connected",            {i32},           bl);
        add("f1ux_gamepad_button",               {i32, i32},      bl);
        add("f1ux_gamepad_axis",                 {i32, i32},      f32);
        add("f1ux_audio_init",                   {},              bl);
        add("f1ux_audio_shutdown",               {},              vd);
        add("f1ux_audio_set_master_volume",      {f32},           vd);
        add("f1ux_audio_load_sound_out",         {ptr, ptr},      vd);
        add("f1ux_audio_sound_play",             {ptr},           vd);
        add("f1ux_audio_sound_stop",             {ptr},           vd);
        add("f1ux_audio_sound_set_volume",       {ptr, f32},      vd);
        add("f1ux_audio_sound_set_pitch",        {ptr, f32},      vd);
        add("f1ux_audio_sound_destroy",          {ptr},           vd);
        add("f1ux_audio_load_music_out",         {ptr, ptr},      vd);
        add("f1ux_audio_music_play",             {ptr},           vd);
        add("f1ux_audio_music_pause",            {ptr},           vd);
        add("f1ux_audio_music_stop",             {ptr},           vd);
        add("f1ux_audio_music_set_loop",         {ptr, bl},       vd);
        add("f1ux_audio_music_set_volume",       {ptr, f32},      vd);
        add("f1ux_audio_music_is_playing",       {ptr},           bl);
        add("f1ux_audio_music_destroy",          {ptr},           vd);
        add("f1ux_matmul_new",         {F1uxType::make_tensor({}), F1uxType::make_tensor({})},
                                       F1uxType::make_tensor({}));
        add("pow",                     {f64, f64},        f64);
        add("sqrt",                    {f64},             f64);
        add("sin",                     {f64},             f64);
        add("cos",                     {f64},             f64);
        add("tan",                     {f64},             f64);
        add("floor",                   {f64},             f64);
        add("ceil",                    {f64},             f64);
        add("fabs",                    {f64},             f64);
        add("f1ux_arena_create",       {i64},             ptr);
        add("f1ux_arena_alloc_aligned",{ptr, i64, i64},   ptr);
        add("f1ux_arena_reset",        {ptr},             vd);
        add("f1ux_arena_destroy",      {ptr},             vd);
        add("f1ux_arena_used",         {ptr},             i64);
        add("syscall",                 {i64, i64, i64, i64, i64, i64, i64}, i64);
        add("atomic_load",             {ptr},             i64);
        add("atomic_store",            {ptr, i64},        vd);
        add("atomic_add",              {ptr, i64},        i64);
        add("atomic_cas",              {ptr, i64, i64},   bl);
        add("f1ux_thread_spawn",       {ptr, ptr},        ptr);
        add("f1ux_thread_join",        {ptr},             vd);
        add("f1ux_thread_cpu_count",   {},                i32);
        add("f1ux_thread_sleep_ms",    {i32},             vd);
        add("f1ux_mutex_create",       {},                ptr);
        add("f1ux_mutex_lock",         {ptr},             vd);
        add("f1ux_mutex_unlock",       {ptr},             vd);
        add("f1ux_mutex_destroy",      {ptr},             vd);
        add("f1ux_read_entire_file",   {ptr, ptr},        st);
        add("f1ux_write_entire_file",  {ptr, ptr, i64},   bl);
        add("f1ux_file_exists",        {ptr},             bl);
        add("f1ux_io_input",           {ptr},             st);
        add("f1ux_io_input_word",      {ptr},             st);
        add("f1ux_io_input_i32",       {ptr},             i32);
        add("f1ux_io_input_i64",       {ptr},             i64);
        add("f1ux_io_input_f32",       {ptr},             f32);
        add("f1ux_io_input_f64",       {ptr},             f64);
        add("f1ux_io_has_next",        {},                bl);
        add("f1ux_net_tcp_connect",    {ptr, i32},        i64);
        add("f1ux_net_tcp_listen",     {i32},             i64);
        add("f1ux_net_tcp_accept",     {i64},             i64);
        add("f1ux_net_send",           {i64, ptr, i64},   i32);
        add("f1ux_net_recv",           {i64, ptr, i64},   i32);
        add("f1ux_net_close",          {i64},             vd);
        add("f1ux_io_mkdir",           {ptr},             bl);
        add("f1ux_io_is_dir",          {ptr},             bl);
        add("f1ux_io_remove",          {ptr},             bl);
        add("f1ux_io_remove_tree",     {ptr},             bl);
        add("f1ux_io_remove_tree_in",  {ptr, ptr},        bl);
        add("f1ux_io_copy_file",       {ptr, ptr},        bl);
        add("f1ux_io_list_dir",        {ptr, ptr},        F1uxType::make_slice(st));
        add("f1ux_io_sha256",          {ptr, ptr},        st);
        add("f1ux_io_sha256_str",      {st, ptr},         st);
        add("f1ux_last_error",         {},                st);
        add("f1ux_net_http_get",       {ptr, ptr},        st);
        add("f1ux_net_download_file",  {ptr, ptr},        bl);
        add("f1ux_archive_extract",    {ptr, ptr},        bl);
        add("f1ux_archive_pack",       {ptr, ptr},        bl);
        add("f1ux_json_parse",         {st, ptr},         ptr);
        add("f1ux_json_is_valid",      {ptr},             bl);
        add("f1ux_json_get",           {ptr, ptr},        ptr);
        add("f1ux_json_get_str",       {ptr, ptr},        st);
        add("f1ux_json_get_i64",       {ptr, ptr},        i64);
        add("f1ux_json_get_f64",       {ptr, ptr},        F1uxType::make(TypeKind::F64));
        add("f1ux_json_get_bool",      {ptr, ptr},        bl);
        add("f1ux_json_has",           {ptr, ptr},        bl);
        add("f1ux_json_len",           {ptr},             i64);
        add("f1ux_json_elem",          {ptr, i64},        ptr);
        add("f1ux_json_as_str",        {ptr},             st);
        add("f1ux_json_as_i64",        {ptr},             i64);
        add("f1ux_json_as_f64",        {ptr},             F1uxType::make(TypeKind::F64));
        add("f1ux_json_as_bool",       {ptr},             bl);
        add("f1ux_str_contains",       {st, st},          bl);
        add("f1ux_str_starts_with",    {st, st},          bl);
        add("f1ux_str_trim",           {st},              st);
        add("f1ux_str_split",          {st, st, ptr},     F1uxType::make_slice(st));
        add("f1ux_str_parse_i64",      {st},              i64);
        add("f1ux_str_parse_f32",      {st},              f32);
        add("f1ux_str_from_i64",       {i64, ptr},        st);
        add("f1ux_str_from_f32",       {f32, i32, ptr},   st);
        add("f1ux_strings_concat",     {st, st, ptr},     st);
        add("f1ux_os_args",            {},                F1uxType::make_slice(st));
        add("f1ux_os_env",             {ptr},             st);
        add("f1ux_os_exit",            {i32},             vd);
    }

    static bool is_forbidden_kernel_type(const F1uxType& t) {
        if (t.is_float() || t.kind == TypeKind::Vec2 || t.kind == TypeKind::Vec3 ||
            t.kind == TypeKind::Vec4 || t.kind == TypeKind::Mat4 || t.kind == TypeKind::Tensor) {
            return true;
        }
        if (t.pointee && is_forbidden_kernel_type(*t.pointee)) return true;
        if (t.elem_type && is_forbidden_kernel_type(*t.elem_type)) return true;
        return false;
    }

    bool validate_kernel_expr(const Expr* e, std::string& err) const {
        if (!e) return true;
        if (e->kind == Expr::Kind::FloatLit) {
            err = "KernelModeError: floating-point literal is forbidden in --kernel-mode at line " +
                  std::to_string(e->line);
            return false;
        }
        if (e->kind == Expr::Kind::VecCtor || e->kind == Expr::Kind::TensorAlloc) {
            err = "KernelModeError: SIMD/tensor expression is forbidden in --kernel-mode at line " +
                  std::to_string(e->line);
            return false;
        }
        if ((e->kind == Expr::Kind::Cast || e->kind == Expr::Kind::SizeOf) &&
            is_forbidden_kernel_type(e->target_type)) {
            err = "KernelModeError: floating-point/SIMD type '" + e->target_type.to_string() +
                  "' is forbidden in --kernel-mode at line " + std::to_string(e->line);
            return false;
        }
        if (!validate_kernel_expr(e->lhs.get(), err) || !validate_kernel_expr(e->rhs.get(), err)) {
            return false;
        }
        for (const auto& a : e->args) {
            if (!validate_kernel_expr(a.get(), err)) return false;
        }
        return true;
    }

    bool validate_kernel_stmt(const Stmt* s, std::string& err) const {
        if (!s) return true;
        if (s->has_explicit_type && is_forbidden_kernel_type(s->var_type)) {
            err = "KernelModeError: floating-point/SIMD type '" + s->var_type.to_string() +
                  "' is forbidden in --kernel-mode at line " + std::to_string(s->line);
            return false;
        }
        if (!validate_kernel_expr(s->lhs_expr.get(), err) || !validate_kernel_expr(s->expr.get(), err) ||
            !validate_kernel_expr(s->range_start.get(), err) || !validate_kernel_expr(s->range_end.get(), err) ||
            !validate_kernel_expr(s->range_step.get(), err)) {
            return false;
        }
        for (const auto& sub : s->body) {
            if (!validate_kernel_stmt(sub.get(), err)) return false;
        }
        for (const auto& sub : s->else_body) {
            if (!validate_kernel_stmt(sub.get(), err)) return false;
        }
        return true;
    }

    bool validate_kernel_mode(std::string& err) const {
        for (const auto& mod_name : mod_.imported_modules) {
            if (mod_name == "gfx" || mod_name == "audio" || mod_name == "ml") {
                err = "KernelModeError: userspace runtime module '" + mod_name +
                      "' cannot be imported in --kernel-mode";
                return false;
            }
        }
        for (const auto& sd : mod_.structs) {
            for (const auto& f : sd.fields) {
                if (is_forbidden_kernel_type(f.type)) {
                    err = "KernelModeError: struct field '" + sd.name + "." + f.name +
                          "' uses forbidden float/SIMD type '" + f.type.to_string() + "'";
                    return false;
                }
                if (!validate_kernel_expr(f.default_val.get(), err)) return false;
            }
        }
        for (const auto& c : mod_.constants) {
            if (c.has_explicit_type && is_forbidden_kernel_type(c.type)) {
                err = "KernelModeError: global '" + c.name + "' uses forbidden float/SIMD type '" +
                      c.type.to_string() + "'";
                return false;
            }
            if (!validate_kernel_expr(c.value.get(), err)) return false;
        }
        for (const auto& fn : mod_.functions) {
            if (is_forbidden_kernel_type(fn.return_type)) {
                err = "KernelModeError: function '" + fn.name + "' returns forbidden float/SIMD type '" +
                      fn.return_type.to_string() + "'";
                return false;
            }
            for (const auto& p : fn.params) {
                if (is_forbidden_kernel_type(p.type)) {
                    err = "KernelModeError: parameter '" + p.name + "' of '" + fn.name +
                          "' uses forbidden float/SIMD type '" + p.type.to_string() + "'";
                    return false;
                }
                if (!validate_kernel_expr(p.default_val.get(), err)) return false;
            }
            for (const auto& st : fn.body) {
                if (!validate_kernel_stmt(st.get(), err)) return false;
            }
        }
        return true;
    }

    std::string diag_err(const std::string& code, int line, int col, int len, const std::string& msg) const {
        if (mod_.diag) {
            return mod_.diag->format(code, mod_.filename, line, col, len, msg);
        }
        return mod_.filename + ":" + std::to_string(line) + ":" + std::to_string(col) + ": " + msg;
    }

    F1uxType infer_expr_type(Expr& e) {
        switch (e.kind) {
            case Expr::Kind::IntLit:
                e.inferred_type = e.has_suffix ? e.lit_type : F1uxType::make(TypeKind::I64);
                return e.inferred_type;
            case Expr::Kind::FloatLit:
                e.inferred_type = e.has_suffix ? e.lit_type : F1uxType::make(TypeKind::F64);
                return e.inferred_type;
            case Expr::Kind::BoolLit:  e.inferred_type = F1uxType::make(TypeKind::Bool); return e.inferred_type;
            case Expr::Kind::StrLit:   e.inferred_type = F1uxType::make(TypeKind::Str);  return e.inferred_type;
            case Expr::Kind::TensorAlloc:
                e.inferred_type = e.target_type;
                return e.inferred_type;
            case Expr::Kind::ArrayLit: {
                for (auto& a : e.args) infer_expr_type(*a);
                F1uxType elem = e.args.empty() ? F1uxType::make(TypeKind::I64) : e.args[0]->inferred_type;
                e.inferred_type = F1uxType::make_array(elem, static_cast<int64_t>(e.args.size()));
                return e.inferred_type;
            }
            case Expr::Kind::SizeOf:
                e.inferred_type = F1uxType::make(TypeKind::I64);
                return e.inferred_type;
            case Expr::Kind::SliceExpr: {
                const F1uxType base = infer_expr_type(*e.lhs);
                for (auto& a : e.args) infer_expr_type(*a);
                if (base.kind == TypeKind::Array && base.elem_type) {
                    e.inferred_type = F1uxType::make_slice(*base.elem_type);
                } else if (base.kind == TypeKind::Ptr && base.pointee) {
                    e.inferred_type = F1uxType::make_slice(*base.pointee);
                } else {
                    e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::F32));
                }
                return e.inferred_type;
            }
            case Expr::Kind::MethodCall: {
                for (auto& a : e.args) infer_expr_type(*a);
        if (e.lhs->kind == Expr::Kind::Var) {
                    const std::string& ns = e.lhs->str_val;
                    if (ns == "math") {
                        auto mk_st = [&](const std::string& nm, int64_t sz) -> F1uxType {
                            F1uxType t; t.kind = TypeKind::Struct; t.struct_name = nm;
                            t.struct_size = sz; t.struct_align = 8;
                            return t;
                        };
                        if (e.op == "length" || e.op == "length_sq" || e.op == "dot") {
                            e.inferred_type = F1uxType::make(TypeKind::F32);
                        } else if (e.op == "normalize") {
                            e.inferred_type = !e.args.empty() ? e.args[0]->inferred_type : F1uxType::make(TypeKind::Vec3);
                        } else if (e.op == "cross") {
                            e.inferred_type = F1uxType::make(TypeKind::Vec3);
                        } else if (e.op == "check_aabb" || e.op == "check_sphere" || e.op == "check_aabb_sphere") {
                            e.inferred_type = F1uxType::make(TypeKind::Bool);
                        } else if (e.op == "seed") {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        } else if (e.op == "rand_i32") {
                            e.inferred_type = F1uxType::make(TypeKind::I32);
                        } else if (e.op == "rand_f32" || e.op == "rand_range") {
                            e.inferred_type = F1uxType::make(TypeKind::F32);
                        } else if (e.op == "AABB") {
                            e.inferred_type = mk_st("AABB", 24);
                        } else if (e.op == "Sphere") {
                            e.inferred_type = mk_st("Sphere", 16);
                        } else if (e.op == "Ray") {
                            e.inferred_type = mk_st("Ray", 24);
                        } else if (e.op == "RayHit" || e.op == "raycast_aabb" || e.op == "raycast_sphere") {
                            e.inferred_type = mk_st("RayHit", 32);
                        } else if (e.op == "abs" || e.op == "min" || e.op == "max" || e.op == "clamp") {
                            e.inferred_type = !e.args.empty() ? e.args[0]->inferred_type : F1uxType::make(TypeKind::F64);
                        } else {
                            e.inferred_type = F1uxType::make(TypeKind::F64);
                        }
                        return e.inferred_type;
                    }
                    if (ns == "mem" && e.op == "arena_create") {
                        e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        return e.inferred_type;
                    }
                    if (ns == "gfx") {
                        if (e.op == "Window") {
                            e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        } else if (e.op == "load_texture") {
                            F1uxType t; t.kind = TypeKind::Struct; t.struct_name = "Texture2D";
                            t.struct_size = 16; t.struct_align = 8;
                            e.inferred_type = t;
                        } else if (e.op == "Camera2D") {
                            F1uxType t; t.kind = TypeKind::Struct; t.struct_name = "Camera2D";
                            t.struct_size = 24; t.struct_align = 8;
                            e.inferred_type = t;
                        } else if (e.op == "rgb" || e.op == "rgba" || e.op == "color") {
                            e.inferred_type = F1uxType::make(TypeKind::Vec4);
                        } else if (e.op == "button" || e.op == "slider_float" || e.op == "slider_int" || e.op == "checkbox") {
                            e.inferred_type = F1uxType::make(TypeKind::Bool);
                        } else if (e.lhs->kind == Expr::Kind::Var && enum_decls_.count(e.lhs->str_val) != 0) {
                        const EnumDecl* ed = enum_decls_[e.lhs->str_val];
                        F1uxType et;
                        et.kind         = TypeKind::Enum;
                        et.struct_name  = ed->name;
                        et.struct_size  = ed->size_bytes;
                        et.struct_align = ed->align_bytes;
                        e.inferred_type = et;
                        return e.inferred_type;
                    } else {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        }
                        return e.inferred_type;
                    }
                    if (ns == "gfx3d") {
                        auto mk_st = [&](const std::string& nm) -> F1uxType {
                            F1uxType t;
                            t.kind        = TypeKind::Struct;
                            t.struct_name = nm;
                            auto it = struct_decls_.find(nm);
                            if (it != struct_decls_.end()) {
                                t.struct_size  = it->second->size_bytes;
                                t.struct_align = it->second->align_bytes;
                            } else {
                                t.struct_size  = 16;
                                t.struct_align = 8;
                            }
                            return t;
                        };
                        if (e.op == "Camera") {
                            e.inferred_type = mk_st("Camera");
                        } else if (e.op == "shader_load" || e.op == "shader_from_source") {
                            e.inferred_type = mk_st("Shader");
                        } else if (e.op == "mesh_create" || e.op == "mesh_cube" || e.op == "mesh_sphere" ||
                                   e.op == "mesh_plane" || e.op == "load_obj" || e.op == "load_fbx") {
                            e.inferred_type = mk_st("Mesh");
                        } else if (e.op == "load_texture") {
                            e.inferred_type = mk_st("Texture");
                        } else if (e.op == "load_skinned_fbx") {
                            e.inferred_type = mk_st("SkinnedMesh");
                        } else if (e.op == "screen_to_ray") {
                            e.inferred_type = mk_st("Ray");
                        } else {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        }
                        return e.inferred_type;
                    }
                    if (ns == "audio") {
                        auto mk_st = [&](const std::string& nm) -> F1uxType {
                            F1uxType t;
                            t.kind = TypeKind::Struct; t.struct_name = nm;
                            t.struct_size = 8; t.struct_align = 8;
                            return t;
                        };
                        if (e.op == "init") e.inferred_type = F1uxType::make(TypeKind::Bool);
                        else if (e.op == "load_sound") e.inferred_type = mk_st("Sound");
                        else if (e.op == "load_music") e.inferred_type = mk_st("Music");
                        else e.inferred_type = F1uxType::make(TypeKind::Void);
                        return e.inferred_type;
                    }
            if (ns == "input") {
                        if (e.op == "mouse_pos" || e.op == "mouse_delta") {
                            e.inferred_type = F1uxType::make(TypeKind::Vec2);
                        } else if (e.op == "mouse_wheel" || e.op == "gamepad_axis") {
                            e.inferred_type = F1uxType::make(TypeKind::F32);
                    } else {
                            e.inferred_type = F1uxType::make(TypeKind::Bool);
                        }
                        return e.inferred_type;
                    }
                    if (ns == "thread") {
                        if (e.op == "spawn" || e.op == "mutex_create") e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        else if (e.op == "cpu_count") e.inferred_type = F1uxType::make(TypeKind::I32);
                        else e.inferred_type = F1uxType::make(TypeKind::Void);
                        return e.inferred_type;
                    }
                    if (ns == "io") {
                        if (e.op == "read_file") e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                        else if (e.op == "list_dir") e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::Str));
                        else if (e.op == "mmap_open" || e.op == "mmap_data") e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        else if (e.op == "mmap_size") e.inferred_type = F1uxType::make(TypeKind::I64);
                        else if (e.op == "mmap_close") e.inferred_type = F1uxType::make(TypeKind::Void);
                        else if (e.op == "input" || e.op == "input_word" || e.op == "sha256" || e.op == "sha256_str" || e.op == "last_error") e.inferred_type = F1uxType::make(TypeKind::Str);
                        else if (e.op == "input_i32") e.inferred_type = F1uxType::make(TypeKind::I32);
                        else if (e.op == "input_i64") e.inferred_type = F1uxType::make(TypeKind::I64);
                        else if (e.op == "input_f32") e.inferred_type = F1uxType::make(TypeKind::F32);
                        else if (e.op == "input_f64") e.inferred_type = F1uxType::make(TypeKind::F64);
                        else e.inferred_type = F1uxType::make(TypeKind::Bool);
                        return e.inferred_type;
                    }
                    if (ns == "net") {
                        if (e.op == "tcp_connect" || e.op == "tcp_listen" || e.op == "tcp_accept") e.inferred_type = F1uxType::make(TypeKind::I64);
                        else if (e.op == "send" || e.op == "recv") e.inferred_type = F1uxType::make(TypeKind::I32);
                        else if (e.op == "http_get" || e.op == "last_error") e.inferred_type = F1uxType::make(TypeKind::Str);
                        else if (e.op == "download_file") e.inferred_type = F1uxType::make(TypeKind::Bool);
                        else e.inferred_type = F1uxType::make(TypeKind::Void);
                        return e.inferred_type;
                    }
                    if (ns == "archive") {
                        e.inferred_type = (e.op == "last_error") ? F1uxType::make(TypeKind::Str) : F1uxType::make(TypeKind::Bool);
                        return e.inferred_type;
                    }
                    if (ns == "json") {
                        if (e.op == "parse" || e.op == "get" || e.op == "elem") {
                            e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        } else if (e.op == "get_str" || e.op == "as_str" || e.op == "last_error") {
                            e.inferred_type = F1uxType::make(TypeKind::Str);
                        } else if (e.op == "get_i64" || e.op == "as_i64" || e.op == "len") {
                            e.inferred_type = F1uxType::make(TypeKind::I64);
                        } else if (e.op == "get_f64" || e.op == "as_f64") {
                            e.inferred_type = F1uxType::make(TypeKind::F64);
                        } else if (e.op == "get_bool" || e.op == "as_bool" || e.op == "has" || e.op == "is_valid") {
                            e.inferred_type = F1uxType::make(TypeKind::Bool);
                        } else {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        }
                        return e.inferred_type;
                    }
                    if (ns == "mem" && e.op == "list") {
                        e.inferred_type = F1uxType::make_list(e.target_type);
                        return e.inferred_type;
                    }
                    if (ns == "strings") {
                        if (e.op == "contains" || e.op == "starts_with") e.inferred_type = F1uxType::make(TypeKind::Bool);
                        else if (e.op == "trim" || e.op == "from_i64" || e.op == "from_f32" || e.op == "concat") e.inferred_type = F1uxType::make(TypeKind::Str);
                        else if (e.op == "split") e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::Str));
                        else if (e.op == "parse_i64") e.inferred_type = F1uxType::make(TypeKind::I64);
                        else if (e.op == "parse_f32") e.inferred_type = F1uxType::make(TypeKind::F32);
                        else e.inferred_type = F1uxType::make(TypeKind::Void);
                        return e.inferred_type;
                    }
                    if (ns == "os") {
                        if (e.op == "args") e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::Str));
                        else if (e.op == "env") e.inferred_type = F1uxType::make(TypeKind::Str);
                        else e.inferred_type = F1uxType::make(TypeKind::Void);
                        return e.inferred_type;
                    }
                    if (ns == "ml") {
                        if (e.op == "has_cuda" || e.op == "has_rocm" || e.op == "set_device" ||
                            e.op == "save_safetensors" || e.op == "load_safetensors_into" ||
                            e.op == "is_contiguous") {
                            e.inferred_type = F1uxType::make(TypeKind::Bool);
                        } else if (e.op == "device") {
                            e.inferred_type = F1uxType::make(TypeKind::Str);
                        } else if (e.op == "argmax") {
                            e.inferred_type = F1uxType::make(TypeKind::I64);
                        } else if (e.op == "mse_loss" || e.op == "cross_entropy_loss" ||
                                   e.op == "clip_grad_norm" || e.op == "cosine_annealing_lr") {
                            e.inferred_type = F1uxType::make(TypeKind::F32);
                        } else if (e.op == "tokenizer_load" || e.op == "sgd_create" || e.op == "adamw_create") {
                            e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                        } else if (e.op == "tokenizer_encode") {
                            e.inferred_type = F1uxType::make_slice(F1uxType::make(TypeKind::I64));
                        } else if (e.op == "tokenizer_decode") {
                            e.inferred_type = F1uxType::make(TypeKind::Str);
                        } else if (e.op == "kv_cache_update" || e.op == "seed" || e.op == "zero_grad" ||
                                   e.op == "matmul_backward" || e.op == "add_backward" ||
                                   e.op == "bias_add_backward" || e.op == "relu_backward" ||
                                   e.op == "gelu_backward" || e.op == "silu_backward" ||
                                   e.op == "softmax_backward" || e.op == "rmsnorm_backward" ||
                                   e.op == "embedding_backward" || e.op == "embedding_backward_batch" ||
                                   e.op == "mse_loss_backward" || e.op == "cross_entropy_loss_backward" ||
                                   e.op == "sgd_step" || e.op == "sgd_set_lr" || e.op == "sgd_destroy" ||
                                   e.op == "adamw_step" || e.op == "adamw_set_lr" || e.op == "adamw_destroy" ||
                                   e.op == "xavier_uniform" || e.op == "kaiming_normal" ||
                                   e.op == "rms_norm_into" || e.op == "silu_inplace" || e.op == "silu_mul_into" ||
                                   e.op == "add_inplace" || e.op == "mul_inplace" ||
                                   e.op == "rope_inplace" || e.op == "rope_neox_inplace" ||
                                   e.op == "softmax_inplace" || e.op == "attention_step_into" ||
                                   e.op == "matmul_q8_0_into" || e.op == "matmul_q4_k_into" || e.op == "matmul_q6_k_into" ||
                                   e.op == "gpu_sync" || e.op == "to_cpu") {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        } else if (e.op == "grad") {
                            e.inferred_type = (!e.args.empty() && e.args[0]->inferred_type.kind == TypeKind::Tensor)
                                ? F1uxType::make_tensor(e.args[0]->inferred_type.tensor_dims)
                                : F1uxType::make_tensor({});
                        } else if (e.op == "null_tensor") {
                            e.inferred_type = F1uxType::make_tensor({});
                        } else if (e.op == "add" || e.op == "mul" || e.op == "scale" ||
                                   e.op == "transpose" || e.op == "silu" || e.op == "gelu" ||
                                   e.op == "rms_norm" ||
                                   e.op == "softmax" || e.op == "rope" || e.op == "rope_neox" || e.op == "embedding" ||
                                   e.op == "load_safetensors" || e.op == "attention_step" ||
                                   e.op == "reshape_2d" || e.op == "tensor_slice" ||
                                   e.op == "tensor_transpose" || e.op == "tensor_reshape" ||
                                   e.op == "dequant_q8_0" ||
                                   e.op == "dequant_q4_k" || e.op == "dequant_q6_k" ||
                                   e.op == "matmul_q8_0" || e.op == "matmul_q4_k" || e.op == "matmul_q6_k") {
                            e.inferred_type = F1uxType::make_tensor({});
                        } else if (e.op == "zeros" || e.op == "ones" || e.op == "randn") {
                            std::vector<int64_t> dims;
                            if (!e.args.empty() && e.args[0]->kind == Expr::Kind::ArrayLit) {
                                for (const auto& d : e.args[0]->args) {
                                    if (d->kind == Expr::Kind::IntLit) dims.push_back(d->int_val);
                                }
                            }
                            e.inferred_type = F1uxType::make_tensor(std::move(dims));
                        } else {
                            e.inferred_type = F1uxType::make(TypeKind::Void);
                        }
                        return e.inferred_type;
                    }
                    auto eit = enum_decls_.find(ns);
                    if (eit != enum_decls_.end()) {
                        F1uxType et;
                        et.kind         = TypeKind::Enum;
                        et.struct_name  = eit->second->name;
                        et.struct_size  = eit->second->size_bytes;
                        et.struct_align = eit->second->align_bytes;
                        e.inferred_type = et;
                        return e.inferred_type;
                    }
                }
                const F1uxType lhs_t = infer_expr_type(*e.lhs);
                std::string sname;
                if (lhs_t.kind == TypeKind::Struct) sname = lhs_t.struct_name;
                else if (lhs_t.kind == TypeKind::Ptr && lhs_t.pointee && lhs_t.pointee->kind == TypeKind::Struct)
                    sname = lhs_t.pointee->struct_name;
                if (!sname.empty()) {
                    auto dit = fn_decls_.find(sname + "_" + e.op);
                    if (dit != fn_decls_.end()) {
                        for (auto& a : e.args) infer_expr_type(*a);
                        e.inferred_type = dit->second->return_type;
                        return e.inferred_type;
                    }
                    auto sit = struct_decls_.find(sname);
                    if (sit != struct_decls_.end()) {
                        for (const auto& f : sit->second->fields) {
                            if (f.name == e.op && f.type.kind == TypeKind::FnPtr) {
                                for (auto& a : e.args) infer_expr_type(*a);
                                e.inferred_type = f.type.fn_ret ? *f.type.fn_ret : F1uxType::make(TypeKind::Void);
                                return e.inferred_type;
                            }
                        }
                    }
                }
                if (lhs_t.kind == TypeKind::List) {
                    for (auto& a : e.args) infer_expr_type(*a);
                    if (e.op == "pop") {
                        e.inferred_type = lhs_t.elem_type ? *lhs_t.elem_type : F1uxType::make(TypeKind::I64);
                    } else if (e.op == "len") {
                        e.inferred_type = F1uxType::make(TypeKind::I64);
                    } else {
                        e.inferred_type = F1uxType::make(TypeKind::Void);
                    }
                    return e.inferred_type;
                }
                if (e.op == "alloc") {
                    e.inferred_type = F1uxType::make_ptr(e.target_type);
                } else if (e.op == "list") {
                    e.inferred_type = F1uxType::make_list(e.target_type);
                } else if (e.op == "used") {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                } else if (e.op == "is_open" || e.op == "is_playing") {
                    e.inferred_type = F1uxType::make(TypeKind::Bool);
                } else if (e.op == "width" || e.op == "height" || e.op == "fps") {
                    e.inferred_type = F1uxType::make(TypeKind::I32);
                } else if (e.op == "delta_time") {
                    e.inferred_type = F1uxType::make(TypeKind::F32);
                } else {
                    e.inferred_type = F1uxType::make(TypeKind::Void);
                }
                return e.inferred_type;
            }
            case Expr::Kind::Index: {
                const F1uxType base = infer_expr_type(*e.lhs);
                infer_expr_type(*e.rhs);
                if (base.kind == TypeKind::Tensor) {
                    if (e.lhs->kind == Expr::Kind::Index || base.tensor_dims.size() == 1) {
                        e.inferred_type = F1uxType::make(TypeKind::F32);
                    } else {
                        e.inferred_type = F1uxType::make_tensor({});
                    }
                } else if ((base.kind == TypeKind::Array || base.kind == TypeKind::Slice || base.kind == TypeKind::List) && base.elem_type) {
                    e.inferred_type = *base.elem_type;
                } else if (base.kind == TypeKind::Ptr && base.pointee) {
                    e.inferred_type = *base.pointee;
                } else {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                }
                return e.inferred_type;
            }
            case Expr::Kind::VecCtor:
                for (auto& a : e.args) infer_expr_type(*a);
                if (e.op == "vec2") e.inferred_type = F1uxType::make(TypeKind::Vec2);
                else if (e.op == "vec3") e.inferred_type = F1uxType::make(TypeKind::Vec3);
                else e.inferred_type = F1uxType::make(TypeKind::Vec4);
                return e.inferred_type;
            case Expr::Kind::Var: {
                auto it = locals_.find(e.str_val);
                if (it != locals_.end()) {
                    e.inferred_type = it->second.type;
                } else if (const_decls_.count(e.str_val) != 0) {
                    const ConstDecl* c = const_decls_[e.str_val];
                    if (c->has_explicit_type) {
                        e.inferred_type = c->type;
                    } else if (c->value) {
                        e.inferred_type = infer_expr_type(*c->value);
                    } else {
                        e.inferred_type = F1uxType::make(TypeKind::I64);
                    }
                } else if (fn_sigs_.count(e.str_val) != 0) {
                    const auto& sig = fn_sigs_[e.str_val];
                    e.inferred_type = F1uxType::make_fn(sig.params, sig.ret);
                } else {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                }
                return e.inferred_type;
            }
            case Expr::Kind::Cast:
                infer_expr_type(*e.lhs);
                e.inferred_type = e.target_type;
                return e.inferred_type;
            case Expr::Kind::Unary: {
                const F1uxType sub = infer_expr_type(*e.lhs);
                if (e.op == "!" || e.op == "not") {
                    e.inferred_type = F1uxType::make(TypeKind::Bool);
                } else if (e.op == "&") {
                    e.inferred_type = F1uxType::make_ptr(sub);
                } else if (e.op == "*") {
                    e.inferred_type = sub.pointee ? *sub.pointee : F1uxType::make(TypeKind::I64);
                } else if (!e.op.empty() && e.op[0] == '.') {
                    if (e.op == ".len") e.inferred_type = F1uxType::make(TypeKind::I64);
                    else if (e.op == ".data") e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                    else if (e.lhs->kind == Expr::Kind::Var &&
                             (e.lhs->str_val == "Key" || e.lhs->str_val == "Mouse")) {
                        e.inferred_type = F1uxType::make(TypeKind::I32);
                    } else if (e.lhs->kind == Expr::Kind::Unary && e.lhs->op == ".Color" &&
                               e.lhs->lhs && e.lhs->lhs->kind == Expr::Kind::Var &&
                               e.lhs->lhs->str_val == "gfx") {
                        e.inferred_type = F1uxType::make(TypeKind::Vec4);
                    } else if (e.lhs->kind == Expr::Kind::Var && enum_decls_.count(e.lhs->str_val) != 0) {
                        const EnumDecl* ed = enum_decls_[e.lhs->str_val];
                        F1uxType et;
                        et.kind         = TypeKind::Enum;
                        et.struct_name  = ed->name;
                        et.struct_size  = ed->size_bytes;
                        et.struct_align = ed->align_bytes;
                        e.inferred_type = et;
                        return e.inferred_type;
                    } else {
                        const F1uxType st_t = (sub.kind == TypeKind::Ptr && sub.pointee) ? *sub.pointee : sub;
                        if (st_t.kind == TypeKind::Struct) {
                            auto sit = struct_decls_.find(st_t.struct_name);
                            if (sit != struct_decls_.end()) {
                                const std::string fname = e.op.substr(1);
                                for (const auto& f : sit->second->fields) {
                                    if (f.name == fname) {
                                        e.inferred_type = f.type;
                                        return e.inferred_type;
                                    }
                                }
                            }
                        }
                        e.inferred_type = F1uxType::make(TypeKind::F32);
                    }
                } else {
                    e.inferred_type = sub;
                }
                return e.inferred_type;
            }
            case Expr::Kind::Binary: {
                const F1uxType l = infer_expr_type(*e.lhs);
                const F1uxType r = infer_expr_type(*e.rhs);
                if (e.op == "@") {
                    std::vector<int64_t> dims;
                    if (l.tensor_dims.size() == 2 && r.tensor_dims.size() == 2) {
                        dims = {l.tensor_dims[0], r.tensor_dims[1]};
                    }
                    e.inferred_type = F1uxType::make_tensor(std::move(dims));
                } else if (e.op == "==" || e.op == "!=" || e.op == "<" || e.op == "<=" ||
                           e.op == ">" || e.op == ">=" || e.op == "and" || e.op == "or") {
                    e.inferred_type = F1uxType::make(TypeKind::Bool);
                } else if (l.kind == TypeKind::Vec2 || l.kind == TypeKind::Vec3 || l.kind == TypeKind::Vec4) {
                    e.inferred_type = l;
                } else if (r.kind == TypeKind::Vec2 || r.kind == TypeKind::Vec3 || r.kind == TypeKind::Vec4) {
                    e.inferred_type = r;
                } else if (l.kind == TypeKind::F64 || r.kind == TypeKind::F64) {
                    e.inferred_type = F1uxType::make(TypeKind::F64);
                } else if (l.kind == TypeKind::F32 || r.kind == TypeKind::F32) {
                    e.inferred_type = F1uxType::make(TypeKind::F32);
                } else if (l.kind == TypeKind::U64 || r.kind == TypeKind::U64) {
                    e.inferred_type = F1uxType::make(TypeKind::U64);
                } else if (l.kind == TypeKind::I64 || r.kind == TypeKind::I64) {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                } else if (l.kind == r.kind) {
                    e.inferred_type = l;
                } else if (l.size_bytes() >= r.size_bytes()) {
                    e.inferred_type = l;
                } else {
                    e.inferred_type = r;
                }
                return e.inferred_type;
            }
            case Expr::Kind::Call: {
                for (auto& a : e.args) infer_expr_type(*a);
                if (struct_decls_.count(e.str_val) != 0) {
                    const StructDecl* sd = struct_decls_[e.str_val];
                    F1uxType st_t;
                    st_t.kind         = TypeKind::Struct;
                    st_t.struct_name  = sd->name;
                    st_t.struct_size  = sd->size_bytes;
                    st_t.struct_align = sd->align_bytes;
                    e.inferred_type   = st_t;
                } else if (e.str_val == "syscall") {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                } else if (e.str_val == "atomic_load" || e.str_val == "atomic_add") {
                    if (!e.args.empty() && e.args[0]->inferred_type.kind == TypeKind::Ptr && e.args[0]->inferred_type.pointee) {
                        e.inferred_type = *e.args[0]->inferred_type.pointee;
                    } else {
                        e.inferred_type = F1uxType::make(TypeKind::I64);
                    }
                } else if (e.str_val == "atomic_cas") {
                    e.inferred_type = F1uxType::make(TypeKind::Bool);
                } else if (e.str_val == "atomic_store") {
                    e.inferred_type = F1uxType::make(TypeKind::Void);
                } else if (e.str_val == "zeros" || e.str_val == "randn") {
                    std::vector<int64_t> dims;
                    for (const auto& a : e.args) {
                        if (a->kind == Expr::Kind::IntLit) dims.push_back(a->int_val);
                    }
                    e.inferred_type = F1uxType::make_tensor(std::move(dims));
                } else if (e.str_val == "abs" || e.str_val == "min" || e.str_val == "max" || e.str_val == "clamp") {
                    e.inferred_type = !e.args.empty() ? e.args[0]->inferred_type : F1uxType::make(TypeKind::I64);
                } else if (e.str_val == "sqrt" || e.str_val == "sin" || e.str_val == "cos" ||
                           e.str_val == "tan" || e.str_val == "floor" || e.str_val == "ceil") {
                    e.inferred_type = F1uxType::make(TypeKind::F64);
                } else if (e.str_val == "matmul" || e.str_val == "tensor_add" ||
                           e.str_val == "relu" || e.str_val == "print" || e.str_val == "print_raw") {
                    e.inferred_type = F1uxType::make(TypeKind::Void);
                } else if (e.str_val == "cstr") {
                    e.inferred_type = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                } else if (locals_.count(e.str_val) != 0 && locals_[e.str_val].type.kind == TypeKind::FnPtr) {
                    const F1uxType& ft = locals_[e.str_val].type;
                    e.inferred_type = ft.fn_ret ? *ft.fn_ret : F1uxType::make(TypeKind::Void);
                } else if (fn_sigs_.count(e.str_val) != 0) {
                    e.inferred_type = fn_sigs_[e.str_val].ret;
                } else {
                    e.inferred_type = F1uxType::make(TypeKind::I64);
                }
                return e.inferred_type;
            }
        }
        return F1uxType::make(TypeKind::I64);
    }

    bool uses_hidden_sret(const F1uxType& ret) const {
        if (abi_ != TargetABI::WindowsX64) return false;
        const int64_t sz = ret.size_bytes();
        return ret.is_aggregate() && sz != 1 && sz != 2 && sz != 4 && sz != 8;
    }

    bool win64_pass_by_ref(const F1uxType& t) const {
        if (abi_ != TargetABI::WindowsX64) return false;
        const int64_t sz = t.size_bytes();
        return t.is_aggregate() && sz != 1 && sz != 2 && sz != 4 && sz != 8;
    }

    bool emit_function(const FnDecl& fn, std::ostringstream& out_code, std::string& out_error) {
        body_os_.str("");
        body_os_.clear();
        locals_.clear();
        loop_labels_.clear();
        cur_stack_bytes_    = 0;
        max_out_stack_args_ = 32;
        cur_ret_type_       = fn.return_type;
        cur_epilogue_label_ = new_label("epilogue_" + fn.name);

        has_hidden_sret_  = uses_hidden_sret(fn.return_type);
        hidden_sret_slot_ = has_hidden_sret_ ? alloc_stack(8, 8) : 0;

        emit_param_prologue(fn);

        defer_scopes_.clear();
        loop_defer_depths_.clear();
        defer_scopes_.emplace_back();
        for (const auto& st : fn.body) {
            if (!emit_stmt(*st, out_error)) {
                return false;
            }
        }
        if (!emit_defers_from(0, out_error)) return false;
        defer_scopes_.pop_back();

        if (fn.name == "main") {
            body_os_ << "    xor eax, eax\n";
        }
        body_os_ << cur_epilogue_label_ << ":\n";

        const int64_t total_frame = ((cur_stack_bytes_ + max_out_stack_args_ + 15) & ~15LL);
        const std::string sym = fn.is_exported ? fn.name : mangle_sym(fn.name);

        if (!fn.section_name.empty()) {
            if (abi_ == TargetABI::LinuxSysV) {
                out_code << "\n    .section " << fn.section_name << ",\"ax\",@progbits\n";
            } else {
                out_code << "\n    .section " << fn.section_name << "\n";
            }
        } else {
            out_code << "\n    .text\n";
        }
        out_code << "    .globl " << sym << "\n";
        if (fn.is_exported && abi_ == TargetABI::WindowsX64) {
            out_code << "    .section .drectve,\"yn\"\n";
            out_code << "    .ascii \" -export:" << sym << "\"\n";
            out_code << "    .text\n";
        }
        if (abi_ == TargetABI::LinuxSysV) {
            out_code << "    .type " << sym << ", @function\n";
        }
        out_code << sym << ":\n";
        out_code << "    push rbp\n";
        out_code << "    mov rbp, rsp\n";
        if (total_frame > 0) {
            out_code << "    sub rsp, " << total_frame << "\n";
        }
        out_code << body_os_.str();
        out_code << "    mov rsp, rbp\n";
        out_code << "    pop rbp\n";
        out_code << "    ret\n";
        return true;
    }

    void emit_param_prologue(const FnDecl& fn) {
        static const char* kSysVInt64[]  = {"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
        static const char* kWin64Int64[] = {"rcx", "rdx", "r8",  "r9"};

        if (abi_ == TargetABI::WindowsX64) {
            int slot = 0;
            if (has_hidden_sret_) {
                body_os_ << "    mov qword ptr [rbp - " << hidden_sret_slot_ << "], rcx\n";
                ++slot;
            }
            for (const auto& p : fn.params) {
                const int64_t off = alloc_stack(p.type.size_bytes(), p.type.align_bytes());
                locals_[p.name] = {p.type, off};

                if (slot < 4) {
                    if (p.type.is_float()) {
                        const std::string xmm = "xmm" + std::to_string(slot);
                        if (p.type.kind == TypeKind::F32) {
                            body_os_ << "    movss dword ptr [rbp - " << off << "], " << xmm << "\n";
                    } else {
                            body_os_ << "    movsd qword ptr [rbp - " << off << "], " << xmm << "\n";
                        }
                    } else if (win64_pass_by_ref(p.type)) {
                        copy_mem_from_reg(kWin64Int64[slot], off, p.type.size_bytes());
                    } else {
                        body_os_ << "    mov qword ptr [rbp - " << off << "], " << kWin64Int64[slot] << "\n";
                    }
                } else {
                    const int64_t caller_off = 16 + 32 + (slot - 4) * 8;
                    if (win64_pass_by_ref(p.type)) {
                        body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                        copy_mem_from_reg("r11", off, p.type.size_bytes());
                    } else {
                        body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                    }
                }
                ++slot;
            }
            return;
        }

        int int_idx = 0;
        int xmm_idx = 0;
        int stk_idx = 0;
        for (const auto& p : fn.params) {
            const int64_t off = alloc_stack(p.type.size_bytes(), p.type.align_bytes());
            locals_[p.name] = {p.type, off};

            if (p.type.is_float()) {
                if (xmm_idx < 8) {
                    const std::string xmm = "xmm" + std::to_string(xmm_idx++);
                    if (p.type.kind == TypeKind::F32) {
                        body_os_ << "    movss dword ptr [rbp - " << off << "], " << xmm << "\n";
                    } else {
                        body_os_ << "    movsd qword ptr [rbp - " << off << "], " << xmm << "\n";
                    }
                } else {
                    const int64_t caller_off = 16 + (stk_idx++) * 8;
                    body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                }
            } else if (p.type.kind == TypeKind::Str || p.type.kind == TypeKind::Slice) {
                if (int_idx + 1 < 6) {
                    body_os_ << "    mov qword ptr [rbp - " << off << "], " << kSysVInt64[int_idx++] << "\n";
                    body_os_ << "    mov qword ptr [rbp - " << (off - 8) << "], " << kSysVInt64[int_idx++] << "\n";
                } else {
                    const int64_t caller_off = 16 + stk_idx * 8;
                    stk_idx += 2;
                    body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                    body_os_ << "    mov r11, qword ptr [rbp + " << (caller_off + 8) << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << (off - 8) << "], r11\n";
                }
            } else if (p.type.kind == TypeKind::Vec2) {
                if (xmm_idx < 8) {
                    body_os_ << "    movq qword ptr [rbp - " << off << "], xmm" << xmm_idx++ << "\n";
                } else {
                    const int64_t caller_off = 16 + (stk_idx++) * 8;
                    body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                }
            } else if (p.type.kind == TypeKind::Vec3 || p.type.kind == TypeKind::Vec4) {
                if (xmm_idx + 1 < 8) {
                    body_os_ << "    movq qword ptr [rbp - " << off << "], xmm" << xmm_idx++ << "\n";
                    if (p.type.kind == TypeKind::Vec4) {
                        body_os_ << "    movq qword ptr [rbp - " << (off - 8) << "], xmm" << xmm_idx++ << "\n";
                    } else {
                        body_os_ << "    movss dword ptr [rbp - " << (off - 8) << "], xmm" << xmm_idx++ << "\n";
                    }
                } else {
                    const int64_t caller_off = 16 + stk_idx * 8;
                    stk_idx += 2;
                    body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                    body_os_ << "    mov r11d, dword ptr [rbp + " << (caller_off + 8) << "]\n";
                    body_os_ << "    mov dword ptr [rbp - " << (off - 8) << "], r11d\n";
                }
            } else {
                if (int_idx < 6) {
                    body_os_ << "    mov qword ptr [rbp - " << off << "], " << kSysVInt64[int_idx++] << "\n";
                } else {
                    const int64_t caller_off = 16 + (stk_idx++) * 8;
                    body_os_ << "    mov r11, qword ptr [rbp + " << caller_off << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << off << "], r11\n";
                }
            }
        }
    }

    void copy_mem_from_reg(const std::string& src_ptr_reg, int64_t dst_rbp_off, int64_t size) {
        for (int64_t pos = 0; pos < size; ) {
            const int64_t rem = size - pos;
            if (rem >= 8) {
                body_os_ << "    mov r10, qword ptr [" << src_ptr_reg << " + " << pos << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << (dst_rbp_off - pos) << "], r10\n";
                pos += 8;
            } else {
                body_os_ << "    mov r10d, dword ptr [" << src_ptr_reg << " + " << pos << "]\n";
                body_os_ << "    mov dword ptr [rbp - " << (dst_rbp_off - pos) << "], r10d\n";
                pos += 4;
            }
        }
    }

    void copy_mem_to_reg_ptr(int64_t src_rbp_off, const std::string& dst_ptr_reg, int64_t size) {
        for (int64_t pos = 0; pos < size; ) {
            const int64_t rem = size - pos;
            if (rem >= 8) {
                body_os_ << "    mov r10, qword ptr [rbp - " << (src_rbp_off - pos) << "]\n";
                body_os_ << "    mov qword ptr [" << dst_ptr_reg << " + " << pos << "], r10\n";
                pos += 8;
            } else {
                body_os_ << "    mov r10d, dword ptr [rbp - " << (src_rbp_off - pos) << "]\n";
                body_os_ << "    mov dword ptr [" << dst_ptr_reg << " + " << pos << "], r10d\n";
                pos += 4;
            }
        }
    }

    bool emit_defers_from(size_t min_depth, std::string& err) {
        for (size_t d = defer_scopes_.size(); d > min_depth; --d) {
            const auto& vec = defer_scopes_[d - 1];
            for (size_t i = vec.size(); i > 0; --i) {
                if (!emit_stmt(*vec[i - 1], err)) return false;
            }
        }
        return true;
    }

    bool emit_stmt(Stmt& st, std::string& err) {
        switch (st.kind) {
            case Stmt::Kind::Block:
                defer_scopes_.emplace_back();
                for (auto& s : st.body) {
                    if (!emit_stmt(*s, err)) return false;
                }
                if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                defer_scopes_.pop_back();
                return true;

            case Stmt::Kind::Pass:
                return true;

            case Stmt::Kind::Defer:
                if (!st.body.empty() && !defer_scopes_.empty()) {
                    defer_scopes_.back().push_back(st.body[0].get());
                }
                return true;

            case Stmt::Kind::Match: {
                const F1uxType et = infer_expr_type(*st.expr);
                if (et.kind != TypeKind::Enum) {
                    err = diag_err("E003", st.line, 1, 5, "match requires an enum expression");
                    return false;
                }
                const EnumDecl* ed = enum_decls_[et.struct_name];
                if (!ed) return false;
                bool has_wild = false;
                std::unordered_set<std::string> covered;
                for (const auto& arm : st.match_arms) {
                    if (arm.is_wildcard) has_wild = true;
                    else covered.insert(arm.variant_name);
                }
                if (!has_wild) {
                    for (const auto& ev : ed->variants) {
                        if (covered.count(ev.name) == 0) {
                            err = diag_err("E003", st.line, 1, 5,
                                "Non-exhaustive match on enum '" + ed->name + "': missing variant '" + ev.name + "'");
                            return false;
                        }
                    }
                }
                const int64_t val_slot = alloc_stack(ed->size_bytes, ed->align_bytes);
                if (!emit_store_expr_to_slot(*st.expr, et, val_slot, err)) return false;
                const std::string end_lbl = new_label("match_end");
                for (size_t i = 0; i < st.match_arms.size(); ++i) {
                    const auto& arm = st.match_arms[i];
                    const std::string next_lbl = new_label("match_next");
                    const EnumVariant* matched_ev = nullptr;
                    if (!arm.is_wildcard) {
                        for (const auto& ev : ed->variants) {
                            if (ev.name == arm.variant_name) { matched_ev = &ev; break; }
                        }
                        if (!matched_ev) {
                            err = diag_err("E003", arm.line, arm.col, 1,
                                "Unknown enum variant '" + arm.variant_name + "' in match");
                            return false;
                        }
                        body_os_ << "    mov eax, dword ptr [rbp - " << val_slot << "]\n";
                        body_os_ << "    cmp eax, " << matched_ev->tag << "\n";
                        body_os_ << "    jne " << next_lbl << "\n";
                        for (size_t k = 0; k < arm.bindings.size() && k < matched_ev->fields.size(); ++k) {
                            const auto& f = matched_ev->fields[k];
                            const int64_t boff = alloc_stack(std::max<int64_t>(8, f.type.size_bytes()), f.type.align_bytes());
                            locals_[arm.bindings[k]] = {f.type, boff};
                            const int64_t src_off = val_slot - (ed->payload_offset + f.offset);
                            body_os_ << "    lea rax, [rbp - " << src_off << "]\n";
                            emit_load_from_addr_rax(f.type, boff);
                            if (!f.type.is_aggregate()) {
                                if (f.type.kind == TypeKind::F32)      body_os_ << "    movss dword ptr [rbp - " << boff << "], xmm0\n";
                                else if (f.type.kind == TypeKind::F64) body_os_ << "    movsd qword ptr [rbp - " << boff << "], xmm0\n";
                                else if (f.type.size_bytes() == 1)     body_os_ << "    mov byte ptr [rbp - " << boff << "], al\n";
                                else if (f.type.size_bytes() == 2)     body_os_ << "    mov word ptr [rbp - " << boff << "], ax\n";
                                else if (f.type.size_bytes() == 4)     body_os_ << "    mov dword ptr [rbp - " << boff << "], eax\n";
                                else                                   body_os_ << "    mov qword ptr [rbp - " << boff << "], rax\n";
                            }
                        }
                    }
                    defer_scopes_.emplace_back();
                    for (auto& s : arm.body) {
                        if (!emit_stmt(*s, err)) return false;
                    }
                    if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                    defer_scopes_.pop_back();
                    body_os_ << "    jmp " << end_lbl << "\n";
                    body_os_ << next_lbl << ":\n";
                }
                body_os_ << end_lbl << ":\n";
                return true;
            }

            case Stmt::Kind::InlineAsm: {
                static const char* kPool[] = {"r10", "r11", "rsi", "rdi", "r8", "r9"};
                int pool_idx = 0;
                auto pick_reg = [&](const std::string& c) -> std::string {
                    if (c.find('a') != std::string::npos) return "rax";
                    if (c.find('d') != std::string::npos) return "rdx";
                    if (c.find('c') != std::string::npos) return "rcx";
                    if (c.find('b') != std::string::npos) return "rbx";
                    return kPool[pool_idx++ % 6];
                };
                std::vector<std::string> op_regs;
                for (const auto& o : st.asm_outputs) op_regs.push_back(pick_reg(o.constraint));
                for (const auto& in : st.asm_inputs) {
                    const std::string reg = pick_reg(in.constraint);
                    op_regs.push_back(reg);
                    if (in.expr) {
                        infer_expr_type(*in.expr);
                        if (!emit_expr(*in.expr, 0, err)) return false;
                        if (reg != "rax") body_os_ << "    mov " << reg << ", rax\n";
                    }
                }
                std::string tmpl = st.asm_template;
                std::string rendered;
                for (size_t i = 0; i < tmpl.size(); ++i) {
                    if (tmpl[i] == '%' && i + 1 < tmpl.size() && std::isdigit(static_cast<unsigned char>(tmpl[i + 1]))) {
                        const size_t idx = static_cast<size_t>(tmpl[i + 1] - '0');
                        rendered += (idx < op_regs.size()) ? op_regs[idx] : "rax";
                        ++i;
                    } else if (tmpl[i] == '%' && i + 1 < tmpl.size() && tmpl[i + 1] == '%') {
                        rendered.push_back('%');
                        ++i;
                    } else {
                        rendered.push_back(tmpl[i]);
                    }
                }
                body_os_ << "    " << rendered << "\n";
                for (size_t i = 0; i < st.asm_outputs.size(); ++i) {
                    const auto& o = st.asm_outputs[i];
                    auto lit = locals_.find(o.var_name);
                    if (lit == locals_.end()) {
                        err = diag_err("E004", st.line, 1, 1, "Undeclared asm output variable '" + o.var_name + "'");
                        return false;
                    }
                    const std::string& reg = op_regs[i];
                    if (reg != "rax") body_os_ << "    mov rax, " << reg << "\n";
                    if (lit->second.type.size_bytes() == 4)      body_os_ << "    mov dword ptr [rbp - " << lit->second.rbp_offset << "], eax\n";
                    else if (lit->second.type.size_bytes() == 1) body_os_ << "    mov byte ptr [rbp - " << lit->second.rbp_offset << "], al\n";
                    else if (lit->second.type.size_bytes() == 2) body_os_ << "    mov word ptr [rbp - " << lit->second.rbp_offset << "], ax\n";
                    else                                         body_os_ << "    mov qword ptr [rbp - " << lit->second.rbp_offset << "], rax\n";
                }
                return true;
            }

            case Stmt::Kind::VarDecl: {
                F1uxType vt = st.var_type;
                if (st.expr) {
                    const F1uxType et = infer_expr_type(*st.expr);
                    if (!st.has_explicit_type) {
                        vt = et;
                    }
                }
                const int64_t off = alloc_stack(vt.size_bytes(), vt.align_bytes());
                locals_[st.var_name] = {vt, off};
                if (st.expr) {
                    return emit_store_expr_to_slot(*st.expr, vt, off, err);
                }
                for (int64_t pos = 0; pos < vt.size_bytes(); pos += 8) {
                    body_os_ << "    mov qword ptr [rbp - " << (off - pos) << "], 0\n";
                }
                return true;
            }

            case Stmt::Kind::Assign: {
                if (st.lhs_expr) {
                    const F1uxType lt = infer_expr_type(*st.lhs_expr);
                    const F1uxType rt = infer_expr_type(*st.expr);
                    if (st.lhs_expr->kind == Expr::Kind::Index && st.assign_op.empty()) {
                        Expr& ix = *st.lhs_expr;
                        const F1uxType tns_t = F1uxType::make_tensor({});
                        const F1uxType i64_t = F1uxType::make(TypeKind::I64);
                        const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                        if (ix.lhs->kind == Expr::Kind::Index && ix.lhs->lhs->inferred_type.kind == TypeKind::Tensor) {
                            const int64_t st_slot = alloc_stack(8, 8);
                            const int64_t si_slot = alloc_stack(8, 8);
                            const int64_t sj_slot = alloc_stack(8, 8);
                            const int64_t sv_slot = alloc_stack(8, 8);
                            if (!emit_store_expr_to_slot(*ix.lhs->lhs, tns_t, st_slot, err)) return false;
                            if (!emit_store_expr_to_slot(*ix.lhs->rhs, i64_t, si_slot, err)) return false;
                            if (!emit_store_expr_to_slot(*ix.rhs,      i64_t, sj_slot, err)) return false;
                            if (!emit_store_expr_to_slot(*st.expr,     f32_t, sv_slot, err)) return false;
                            emit_abi_call("f1ux_tensor_set_2d",
                                          {{tns_t, st_slot}, {i64_t, si_slot}, {i64_t, sj_slot}, {f32_t, sv_slot}},
                                          false, F1uxType::make(TypeKind::Void), 0);
                            return true;
                        }
                        if (ix.lhs->inferred_type.kind == TypeKind::Tensor) {
                            const int64_t st_slot = alloc_stack(8, 8);
                            const int64_t si_slot = alloc_stack(8, 8);
                            const int64_t sv_slot = alloc_stack(8, 8);
                            if (!emit_store_expr_to_slot(*ix.lhs,  tns_t, st_slot, err)) return false;
                            if (!emit_store_expr_to_slot(*ix.rhs,  i64_t, si_slot, err)) return false;
                            if (!emit_store_expr_to_slot(*st.expr, f32_t, sv_slot, err)) return false;
                            emit_abi_call("f1ux_tensor_set",
                                          {{tns_t, st_slot}, {i64_t, si_slot}, {f32_t, sv_slot}},
                                          false, F1uxType::make(TypeKind::Void), 0);
                            return true;
                        }
                    }
                    const int64_t addr_slot = alloc_stack(8, 8);
                    if (!emit_lvalue_addr(*st.lhs_expr, err)) return false;
                    body_os_ << "    mov qword ptr [rbp - " << addr_slot << "], rax\n";
                    if (st.assign_op.empty()) {
                        if (lt.is_aggregate()) {
                            const int64_t tmp = alloc_stack(lt.size_bytes(), lt.align_bytes());
                            if (!emit_store_expr_to_slot(*st.expr, lt, tmp, err)) return false;
                            body_os_ << "    mov rcx, qword ptr [rbp - " << addr_slot << "]\n";
                            copy_mem_to_reg_ptr(tmp, "rcx", lt.size_bytes());
                    } else {
                            if (!emit_expr(*st.expr, 0, err)) return false;
                            emit_convert_scalar(rt, lt);
                            body_os_ << "    mov rcx, qword ptr [rbp - " << addr_slot << "]\n";
                            emit_store_to_addr_rcx(lt);
                        }
                    } else {
                        Expr cur_val;
                        cur_val.kind = Expr::Kind::IntLit;
                        cur_val.inferred_type = lt;
                        if (!emit_lvalue_addr(*st.lhs_expr, err)) return false;
                        emit_load_from_addr_rax(lt, 0);
                        const int64_t lhs_slot = alloc_stack(8, 8);
                        if (lt.kind == TypeKind::F32)      body_os_ << "    movss dword ptr [rbp - " << lhs_slot << "], xmm0\n";
                        else if (lt.kind == TypeKind::F64) body_os_ << "    movsd qword ptr [rbp - " << lhs_slot << "], xmm0\n";
                        else                               body_os_ << "    mov qword ptr [rbp - " << lhs_slot << "], rax\n";
                        if (!emit_expr(*st.expr, 0, err)) return false;
                        emit_convert_scalar(rt, lt);
                        if (lt.kind == TypeKind::F32) {
                            body_os_ << "    movss xmm1, xmm0\n";
                            body_os_ << "    movss xmm0, dword ptr [rbp - " << lhs_slot << "]\n";
                            if (st.assign_op == "+")      body_os_ << "    addss xmm0, xmm1\n";
                            else if (st.assign_op == "-") body_os_ << "    subss xmm0, xmm1\n";
                            else if (st.assign_op == "*") body_os_ << "    mulss xmm0, xmm1\n";
                            else if (st.assign_op == "/") body_os_ << "    divss xmm0, xmm1\n";
                        } else if (lt.kind == TypeKind::F64) {
                            body_os_ << "    movsd xmm1, xmm0\n";
                            body_os_ << "    movsd xmm0, qword ptr [rbp - " << lhs_slot << "]\n";
                            if (st.assign_op == "+")      body_os_ << "    addsd xmm0, xmm1\n";
                            else if (st.assign_op == "-") body_os_ << "    subsd xmm0, xmm1\n";
                            else if (st.assign_op == "*") body_os_ << "    mulsd xmm0, xmm1\n";
                            else if (st.assign_op == "/") body_os_ << "    divsd xmm0, xmm1\n";
                    } else {
                            body_os_ << "    mov rcx, rax\n";
                            body_os_ << "    mov rax, qword ptr [rbp - " << lhs_slot << "]\n";
                            if (st.assign_op == "+")      body_os_ << "    add rax, rcx\n";
                            else if (st.assign_op == "-") body_os_ << "    sub rax, rcx\n";
                            else if (st.assign_op == "*") body_os_ << "    imul rax, rcx\n";
                            else if (st.assign_op == "/") { body_os_ << "    cqo\n    idiv rcx\n"; }
                            else if (st.assign_op == "%") { body_os_ << "    cqo\n    idiv rcx\n    mov rax, rdx\n"; }
                        }
                        body_os_ << "    mov rcx, qword ptr [rbp - " << addr_slot << "]\n";
                        emit_store_to_addr_rcx(lt);
                    }
                    return true;
                }
                auto it = locals_.find(st.var_name);
                if (it == locals_.end()) {
                    err = "Assignment to undeclared variable '" + st.var_name +
                          "' at line " + std::to_string(st.line);
                    return false;
                }
                infer_expr_type(*st.expr);
                return emit_store_expr_to_slot(*st.expr, it->second.type, it->second.rbp_offset, err);
            }

            case Stmt::Kind::ExprStmt: {
                infer_expr_type(*st.expr);
                return emit_expr(*st.expr, 0, err);
            }

            case Stmt::Kind::If: {
                const std::string else_lbl = new_label("else");
                const std::string end_lbl  = new_label("endif");
                infer_expr_type(*st.expr);
                if (!emit_expr(*st.expr, 0, err)) return false;
                body_os_ << "    test al, al\n";
                body_os_ << "    jz " << (st.else_body.empty() ? end_lbl : else_lbl) << "\n";
                defer_scopes_.emplace_back();
                for (auto& s : st.body) {
                    if (!emit_stmt(*s, err)) return false;
                }
                if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                defer_scopes_.pop_back();
                if (!st.else_body.empty()) {
                    body_os_ << "    jmp " << end_lbl << "\n";
                    body_os_ << else_lbl << ":\n";
                    defer_scopes_.emplace_back();
                    for (auto& s : st.else_body) {
                        if (!emit_stmt(*s, err)) return false;
                    }
                    if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                    defer_scopes_.pop_back();
                }
                body_os_ << end_lbl << ":\n";
                return true;
            }

            case Stmt::Kind::While: {
                const std::string cond_lbl = new_label("while_cond");
                const std::string end_lbl  = new_label("while_end");
                loop_labels_.push_back({cond_lbl, end_lbl});
                loop_defer_depths_.push_back(defer_scopes_.size());

                body_os_ << cond_lbl << ":\n";
                infer_expr_type(*st.expr);
                if (!emit_expr(*st.expr, 0, err)) return false;
                body_os_ << "    test al, al\n";
                body_os_ << "    jz " << end_lbl << "\n";
                defer_scopes_.emplace_back();
                for (auto& s : st.body) {
                    if (!emit_stmt(*s, err)) return false;
                }
                if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                defer_scopes_.pop_back();
                body_os_ << "    jmp " << cond_lbl << "\n";
                body_os_ << end_lbl << ":\n";

                loop_defer_depths_.pop_back();
                loop_labels_.pop_back();
                return true;
            }

            case Stmt::Kind::ForRange: {
                const F1uxType i64_t = F1uxType::make(TypeKind::I64);
                const int64_t var_off  = alloc_stack(8, 8);
                const int64_t end_off  = alloc_stack(8, 8);
                const int64_t step_off = alloc_stack(8, 8);
                locals_[st.var_name] = {i64_t, var_off};

                infer_expr_type(*st.range_start);
                if (!emit_store_expr_to_slot(*st.range_start, i64_t, var_off, err)) return false;
                infer_expr_type(*st.range_end);
                if (!emit_store_expr_to_slot(*st.range_end, i64_t, end_off, err)) return false;
                if (st.range_step) {
                    infer_expr_type(*st.range_step);
                    if (!emit_store_expr_to_slot(*st.range_step, i64_t, step_off, err)) return false;
                } else {
                    body_os_ << "    mov qword ptr [rbp - " << step_off << "], 1\n";
                }

                const std::string cond_lbl = new_label("for_cond");
                const std::string neg_lbl  = new_label("for_neg");
                const std::string body_lbl = new_label("for_body");
                const std::string step_lbl = new_label("for_step");
                const std::string end_lbl  = new_label("for_end");
                loop_labels_.push_back({step_lbl, end_lbl});
                loop_defer_depths_.push_back(defer_scopes_.size());

                body_os_ << cond_lbl << ":\n";
                body_os_ << "    mov rax, qword ptr [rbp - " << var_off << "]\n";
                body_os_ << "    mov rcx, qword ptr [rbp - " << end_off << "]\n";
                body_os_ << "    mov rdx, qword ptr [rbp - " << step_off << "]\n";
                body_os_ << "    test rdx, rdx\n";
                body_os_ << "    js " << neg_lbl << "\n";
                body_os_ << "    cmp rax, rcx\n";
                body_os_ << (st.range_inclusive ? "    jg " : "    jge ") << end_lbl << "\n";
                body_os_ << "    jmp " << body_lbl << "\n";
                body_os_ << neg_lbl << ":\n";
                body_os_ << "    cmp rax, rcx\n";
                body_os_ << (st.range_inclusive ? "    jl " : "    jle ") << end_lbl << "\n";
                body_os_ << body_lbl << ":\n";
                defer_scopes_.emplace_back();
                for (auto& s : st.body) {
                    if (!emit_stmt(*s, err)) return false;
                }
                if (!emit_defers_from(defer_scopes_.size() - 1, err)) return false;
                defer_scopes_.pop_back();
                body_os_ << step_lbl << ":\n";
                body_os_ << "    mov rdx, qword ptr [rbp - " << step_off << "]\n";
                body_os_ << "    add qword ptr [rbp - " << var_off << "], rdx\n";
                body_os_ << "    jmp " << cond_lbl << "\n";
                body_os_ << end_lbl << ":\n";

                loop_defer_depths_.pop_back();
                loop_labels_.pop_back();
                return true;
            }

            case Stmt::Kind::Break:
                if (loop_labels_.empty()) {
                    err = diag_err("E004", st.line, st.col, 5, "'break' outside loop");
                    return false;
                }
                if (!loop_defer_depths_.empty()) {
                    if (!emit_defers_from(loop_defer_depths_.back(), err)) return false;
                }
                body_os_ << "    jmp " << loop_labels_.back().second << "\n";
                return true;

            case Stmt::Kind::Continue:
                if (loop_labels_.empty()) {
                    err = diag_err("E004", st.line, st.col, 8, "'continue' outside loop");
                    return false;
                }
                if (!loop_defer_depths_.empty()) {
                    if (!emit_defers_from(loop_defer_depths_.back(), err)) return false;
                }
                body_os_ << "    jmp " << loop_labels_.back().first << "\n";
                return true;

            case Stmt::Kind::Return:
                if (st.expr) {
                    const F1uxType et = infer_expr_type(*st.expr);
                    if (cur_ret_type_.is_aggregate()) {
                        const int64_t tmp = alloc_stack(cur_ret_type_.size_bytes(), cur_ret_type_.align_bytes());
                        if (!emit_store_expr_to_slot(*st.expr, cur_ret_type_, tmp, err)) return false;
                        if (has_hidden_sret_) {
                            body_os_ << "    mov r11, qword ptr [rbp - " << hidden_sret_slot_ << "]\n";
                            copy_mem_to_reg_ptr(tmp, "r11", cur_ret_type_.size_bytes());
                            body_os_ << "    mov rax, r11\n";
                        } else if (cur_ret_type_.kind == TypeKind::Str || cur_ret_type_.kind == TypeKind::Slice) {
                            body_os_ << "    mov rax, qword ptr [rbp - " << tmp << "]\n";
                            body_os_ << "    mov rdx, qword ptr [rbp - " << (tmp - 8) << "]\n";
                        } else if (cur_ret_type_.kind == TypeKind::Vec2) {
                            if (abi_ == TargetABI::WindowsX64) {
                                body_os_ << "    mov rax, qword ptr [rbp - " << tmp << "]\n";
                    } else {
                                body_os_ << "    movq xmm0, qword ptr [rbp - " << tmp << "]\n";
                            }
                        } else if (cur_ret_type_.kind == TypeKind::Vec3 || cur_ret_type_.kind == TypeKind::Vec4) {
                            body_os_ << "    movq xmm0, qword ptr [rbp - " << tmp << "]\n";
                            body_os_ << "    movq xmm1, qword ptr [rbp - " << (tmp - 8) << "]\n";
                        } else {
                            // маленький агрегат (1/2/4/8 байт) на Win64 возвращается в rax
                            const int64_t rsz = cur_ret_type_.size_bytes();
                            if (rsz == 1)      body_os_ << "    movzx eax, byte ptr [rbp - " << tmp << "]\n";
                            else if (rsz == 2) body_os_ << "    movzx eax, word ptr [rbp - " << tmp << "]\n";
                            else if (rsz == 4) body_os_ << "    mov eax, dword ptr [rbp - " << tmp << "]\n";
                            else               body_os_ << "    mov rax, qword ptr [rbp - " << tmp << "]\n";
                        }
                    } else {
                        if (!emit_expr(*st.expr, 0, err)) return false;
                        emit_convert_scalar(et, cur_ret_type_);
                        if (!defer_scopes_.empty()) {
                            const int64_t rtmp = alloc_stack(8, 8);
                            if (cur_ret_type_.kind == TypeKind::F32)      body_os_ << "    movss dword ptr [rbp - " << rtmp << "], xmm0\n";
                            else if (cur_ret_type_.kind == TypeKind::F64) body_os_ << "    movsd qword ptr [rbp - " << rtmp << "], xmm0\n";
                            else                                          body_os_ << "    mov qword ptr [rbp - " << rtmp << "], rax\n";
                            if (!emit_defers_from(0, err)) return false;
                            if (cur_ret_type_.kind == TypeKind::F32)      body_os_ << "    movss xmm0, dword ptr [rbp - " << rtmp << "]\n";
                            else if (cur_ret_type_.kind == TypeKind::F64) body_os_ << "    movsd xmm0, qword ptr [rbp - " << rtmp << "]\n";
                            else                                          body_os_ << "    mov rax, qword ptr [rbp - " << rtmp << "]\n";
                            body_os_ << "    jmp " << cur_epilogue_label_ << "\n";
                            return true;
                        }
                    }
                }
                if (!emit_defers_from(0, err)) return false;
                body_os_ << "    jmp " << cur_epilogue_label_ << "\n";
                return true;
        }
        return false;
    }

    void emit_convert_scalar(const F1uxType& from, const F1uxType& to) {
        if (from.kind == to.kind) return;
        if (to.kind == TypeKind::F64) {
            if (from.kind == TypeKind::F32) {
                body_os_ << "    cvtss2sd xmm0, xmm0\n";
            } else if (from.is_integer()) {
                if (from.kind == TypeKind::I8)       body_os_ << "    movsx rax, al\n";
                else if (from.kind == TypeKind::I16) body_os_ << "    movsx rax, ax\n";
                else if (from.kind == TypeKind::I32) body_os_ << "    movsxd rax, eax\n";
                else if (from.kind == TypeKind::U8)  body_os_ << "    movzx eax, al\n";
                else if (from.kind == TypeKind::U16) body_os_ << "    movzx eax, ax\n";
                else if (from.kind == TypeKind::U32) body_os_ << "    mov eax, eax\n";
                body_os_ << "    cvtsi2sd xmm0, rax\n";
            }
        } else if (to.kind == TypeKind::F32) {
            if (from.kind == TypeKind::F64) {
                body_os_ << "    cvtsd2ss xmm0, xmm0\n";
            } else if (from.is_integer()) {
                if (from.kind == TypeKind::I8)       body_os_ << "    movsx rax, al\n";
                else if (from.kind == TypeKind::I16) body_os_ << "    movsx rax, ax\n";
                else if (from.kind == TypeKind::I32) body_os_ << "    movsxd rax, eax\n";
                else if (from.kind == TypeKind::U8)  body_os_ << "    movzx eax, al\n";
                else if (from.kind == TypeKind::U16) body_os_ << "    movzx eax, ax\n";
                else if (from.kind == TypeKind::U32) body_os_ << "    mov eax, eax\n";
                body_os_ << "    cvtsi2ss xmm0, rax\n";
            }
        } else if (to.is_integer()) {
            if (from.kind == TypeKind::F64) {
                body_os_ << "    cvttsd2si rax, xmm0\n";
            } else if (from.kind == TypeKind::F32) {
                body_os_ << "    cvttss2si rax, xmm0\n";
            } else if (from.kind == TypeKind::I8 && to.size_bytes() > 1) {
                body_os_ << "    movsx rax, al\n";
            } else if (from.kind == TypeKind::I16 && to.size_bytes() > 2) {
                body_os_ << "    movsx rax, ax\n";
            } else if (from.kind == TypeKind::I32 && to.size_bytes() > 4) {
                body_os_ << "    movsxd rax, eax\n";
            } else if (from.kind == TypeKind::U8) {
                body_os_ << "    movzx eax, al\n";
            } else if (from.kind == TypeKind::U16) {
                body_os_ << "    movzx eax, ax\n";
            } else if (from.kind == TypeKind::U32) {
                body_os_ << "    mov eax, eax\n";
            }
            if (to.kind == TypeKind::Bool) {
                body_os_ << "    test rax, rax\n";
                body_os_ << "    setne al\n";
                body_os_ << "    movzx eax, al\n";
            } else if (to.kind == TypeKind::U8) {
                body_os_ << "    movzx eax, al\n";
            } else if (to.kind == TypeKind::U16) {
                body_os_ << "    movzx eax, ax\n";
            } else if (to.kind == TypeKind::U32) {
                body_os_ << "    mov eax, eax\n";
            } else if (to.kind == TypeKind::I8) {
                body_os_ << "    movsx rax, al\n";
            } else if (to.kind == TypeKind::I16) {
                body_os_ << "    movsx rax, ax\n";
            }
        }
    }

    bool emit_store_expr_to_slot(Expr& e, const F1uxType& dst_type, int64_t rbp_off, std::string& err) {
        if (dst_type.kind == TypeKind::Ptr && e.inferred_type.kind == TypeKind::Str) {
            const int64_t str_slot = alloc_stack(16, 8);
            if (!emit_expr(e, str_slot, err)) return false;
            body_os_ << "    mov rax, qword ptr [rbp - " << str_slot << "]\n";
            body_os_ << "    mov qword ptr [rbp - " << rbp_off << "], rax\n";
            return true;
        }
        if (dst_type.is_aggregate()) {
            const F1uxType* prev_hint = slot_dst_type_;
            slot_dst_type_ = &dst_type;
            const bool ok = emit_expr(e, rbp_off, err);
            slot_dst_type_ = prev_hint;
            return ok;
        }
        if (!emit_expr(e, 0, err)) return false;
        emit_convert_scalar(e.inferred_type, dst_type);
        if (dst_type.kind == TypeKind::F32) {
            body_os_ << "    movss dword ptr [rbp - " << rbp_off << "], xmm0\n";
        } else if (dst_type.kind == TypeKind::F64) {
            body_os_ << "    movsd qword ptr [rbp - " << rbp_off << "], xmm0\n";
        } else if (dst_type.kind == TypeKind::I8 || dst_type.kind == TypeKind::U8 || dst_type.kind == TypeKind::Bool) {
            body_os_ << "    mov byte ptr [rbp - " << rbp_off << "], al\n";
        } else if (dst_type.kind == TypeKind::I16 || dst_type.kind == TypeKind::U16) {
            body_os_ << "    mov word ptr [rbp - " << rbp_off << "], ax\n";
        } else if (dst_type.kind == TypeKind::I32 || dst_type.kind == TypeKind::U32) {
            body_os_ << "    mov dword ptr [rbp - " << rbp_off << "], eax\n";
        } else {
            body_os_ << "    mov qword ptr [rbp - " << rbp_off << "], rax\n";
        }
        return true;
    }

    bool emit_expr(Expr& e, int64_t agg_dest_off, std::string& err) {
        switch (e.kind) {
            case Expr::Kind::IntLit:
                body_os_ << "    mov rax, " << e.int_val << "\n";
                return true;

            case Expr::Kind::FloatLit: {
                if (e.has_suffix && e.lit_type.kind == TypeKind::F32) {
                    const std::string lbl = intern_f32(static_cast<float>(e.float_val));
                    body_os_ << "    movss xmm0, dword ptr [rip + " << lbl << "]\n";
                } else {
                    const std::string lbl = intern_f64(e.float_val);
                    body_os_ << "    movsd xmm0, qword ptr [rip + " << lbl << "]\n";
                }
                return true;
            }

            case Expr::Kind::BoolLit:
                body_os_ << "    mov eax, " << (e.bool_val ? 1 : 0) << "\n";
                return true;

            case Expr::Kind::StrLit: {
                const std::string lbl = intern_string(e.str_val);
                const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                body_os_ << "    lea rax, [rip + " << lbl << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << dst << "], rax\n";
                body_os_ << "    mov qword ptr [rbp - " << (dst - 8) << "], " << e.str_val.size() << "\n";
                return true;
            }

            case Expr::Kind::Var: {
                auto it = locals_.find(e.str_val);
                if (it == locals_.end()) {
                    auto cit = const_decls_.find(e.str_val);
                    if (cit != const_decls_.end() && cit->second->value) {
                        auto sit = comptime_scalars_.find(e.str_val);
                        if (sit != comptime_scalars_.end()) {
                            if (sit->second.is_float) {
                                if (cit->second->has_explicit_type && cit->second->type.kind == TypeKind::F32) {
                                    const std::string lbl = intern_f32(static_cast<float>(sit->second.fval));
                                    body_os_ << "    movss xmm0, dword ptr [rip + " << lbl << "]\n";
                                } else {
                                    const std::string lbl = intern_f64(sit->second.fval);
                                    body_os_ << "    movsd xmm0, qword ptr [rip + " << lbl << "]\n";
                                }
                            } else {
                                body_os_ << "    mov rax, " << sit->second.ival << "\n";
                            }
                            return true;
                        }
                        if (cit->second->is_mutable) {
                            const std::string sym = cit->second->is_exported ? cit->second->name : mangle_sym(cit->second->name);
                            body_os_ << "    mov rax, qword ptr [rip + " << sym << "]\n";
                            return true;
                        }
                        infer_expr_type(*cit->second->value);
                        if (!emit_expr(*cit->second->value, agg_dest_off, err)) return false;
                        if (cit->second->has_explicit_type) {
                            emit_convert_scalar(cit->second->value->inferred_type, cit->second->type);
                        }
                        return true;
                    }
                    if (fn_sigs_.count(e.str_val) != 0) {
                        auto dit = fn_decls_.find(e.str_val);
                        const std::string sym = (dit != fn_decls_.end() && dit->second->is_exported)
                                              ? e.str_val : mangle_sym(e.str_val);
                        body_os_ << "    lea rax, [rip + " << sym << "]\n";
                        return true;
                    }
                    err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                                   "Undeclared identifier '" + e.str_val + "'");
                    return false;
                }
                const LocalVar& v = it->second;
                if (v.type.is_aggregate()) {
                    if (agg_dest_off != 0 && agg_dest_off != v.rbp_offset) {
                        for (int64_t pos = 0; pos < v.type.size_bytes(); ) {
                            if (v.type.size_bytes() - pos >= 8) {
                                body_os_ << "    mov rax, qword ptr [rbp - " << (v.rbp_offset - pos) << "]\n";
                                body_os_ << "    mov qword ptr [rbp - " << (agg_dest_off - pos) << "], rax\n";
                                pos += 8;
                    } else {
                                body_os_ << "    mov eax, dword ptr [rbp - " << (v.rbp_offset - pos) << "]\n";
                                body_os_ << "    mov dword ptr [rbp - " << (agg_dest_off - pos) << "], eax\n";
                                pos += 4;
                            }
                        }
                    }
                    return true;
                }
                if (v.type.kind == TypeKind::F32) {
                    body_os_ << "    movss xmm0, dword ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::F64) {
                    body_os_ << "    movsd xmm0, qword ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::I8) {
                    body_os_ << "    movsx rax, byte ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::I16) {
                    body_os_ << "    movsx rax, word ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::I32) {
                    body_os_ << "    movsxd rax, dword ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::U8 || v.type.kind == TypeKind::Bool) {
                    body_os_ << "    movzx eax, byte ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::U16) {
                    body_os_ << "    movzx eax, word ptr [rbp - " << v.rbp_offset << "]\n";
                } else if (v.type.kind == TypeKind::U32) {
                    body_os_ << "    mov eax, dword ptr [rbp - " << v.rbp_offset << "]\n";
                } else {
                    body_os_ << "    mov rax, qword ptr [rbp - " << v.rbp_offset << "]\n";
                }
                return true;
            }

            case Expr::Kind::Cast: {
                if (!emit_expr(*e.lhs, agg_dest_off, err)) return false;
                emit_convert_scalar(e.lhs->inferred_type, e.target_type);
                return true;
            }

            case Expr::Kind::VecCtor: {
                const int ncomp   = static_cast<int>(e.inferred_type.size_bytes() / 4);
                const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(e.inferred_type.size_bytes(), 4);
                const int count   = static_cast<int>(e.args.size());
                if (count == 1 && !e.args[0]->inferred_type.is_aggregate()) {
                    if (!emit_expr(*e.args[0], 0, err)) return false;
                    emit_convert_scalar(e.args[0]->inferred_type, F1uxType::make(TypeKind::F32));
                    for (int i = 0; i < ncomp; ++i) {
                        body_os_ << "    movss dword ptr [rbp - " << (dst - i * 4) << "], xmm0\n";
                    }
                } else if (count == 2 && e.args[0]->inferred_type.is_aggregate()) {
                    const int64_t sub_sz = e.args[0]->inferred_type.size_bytes();
                    if (!emit_store_expr_to_slot(*e.args[0], e.args[0]->inferred_type, dst, err)) return false;
                    if (!emit_expr(*e.args[1], 0, err)) return false;
                    emit_convert_scalar(e.args[1]->inferred_type, F1uxType::make(TypeKind::F32));
                    body_os_ << "    movss dword ptr [rbp - " << (dst - sub_sz) << "], xmm0\n";
                } else {
                    for (int i = 0; i < count && i < 4; ++i) {
                        if (!emit_expr(*e.args[i], 0, err)) return false;
                        emit_convert_scalar(e.args[i]->inferred_type, F1uxType::make(TypeKind::F32));
                        body_os_ << "    movss dword ptr [rbp - " << (dst - i * 4) << "], xmm0\n";
                    }
                    for (int i = count; i < ncomp; ++i) {
                        body_os_ << "    mov dword ptr [rbp - " << (dst - i * 4) << "], 0\n";
                    }
                }
                return true;
            }

            case Expr::Kind::SizeOf:
                body_os_ << "    mov rax, " << e.target_type.size_bytes() << "\n";
                return true;

            case Expr::Kind::SliceExpr: {
                const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                const F1uxType base_t = e.lhs->inferred_type;
                const F1uxType elem_t = e.inferred_type.elem_type ? *e.inferred_type.elem_type : F1uxType::make(TypeKind::F32);
                const int64_t esz = elem_t.size_bytes();
                const int64_t base_slot = alloc_stack(8, 8);
                if (base_t.kind == TypeKind::Ptr) {
                    if (!emit_expr(*e.lhs, 0, err)) return false;
                } else if (base_t.kind == TypeKind::Slice) {
                    if (!emit_lvalue_addr(*e.lhs, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rax]\n";
                } else {
                    if (!emit_lvalue_addr(*e.lhs, err)) return false;
                }
                body_os_ << "    mov qword ptr [rbp - " << base_slot << "], rax\n";
                const int64_t start_slot = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make(TypeKind::I64), start_slot, err)) return false;
                if (!emit_expr(*e.args[1], 0, err)) return false;
                emit_convert_scalar(e.args[1]->inferred_type, F1uxType::make(TypeKind::I64));
                body_os_ << "    mov rcx, qword ptr [rbp - " << start_slot << "]\n";
                body_os_ << "    sub rax, rcx\n";
                body_os_ << "    mov qword ptr [rbp - " << (dst - 8) << "], rax\n";
                body_os_ << "    imul rcx, " << esz << "\n";
                body_os_ << "    add rcx, qword ptr [rbp - " << base_slot << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << dst << "], rcx\n";
                return true;
            }

            case Expr::Kind::MethodCall:
                return emit_method_call(e, agg_dest_off, err);

            case Expr::Kind::TensorAlloc: {
                const auto& dims = e.target_type.tensor_dims;
                if (dims.empty()) {
                    err = "tensor[...] requires at least 1 dimension";
                    return false;
                }
                const int64_t shape_off = alloc_stack(static_cast<int64_t>(dims.size()) * 8, 8);
                for (size_t i = 0; i < dims.size(); ++i) {
                    body_os_ << "    mov rax, " << dims[i] << "\n";
                    body_os_ << "    mov qword ptr [rbp - " << (shape_off - static_cast<int64_t>(i) * 8) << "], rax\n";
                }
                std::vector<std::pair<F1uxType, int64_t>> call_args;
                const int64_t ndim_off = alloc_stack(8, 8);
                const int64_t ptr_off  = alloc_stack(8, 8);
                body_os_ << "    mov qword ptr [rbp - " << ndim_off << "], " << dims.size() << "\n";
                body_os_ << "    lea rax, [rbp - " << shape_off << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << ptr_off << "], rax\n";
                call_args.push_back({F1uxType::make(TypeKind::I64), ndim_off});
                call_args.push_back({F1uxType::make_ptr(F1uxType::make(TypeKind::Void)), ptr_off});
                emit_abi_call("f1ux_tensor_create", call_args, false, F1uxType::make_tensor(dims), 0);
                return true;
            }

            case Expr::Kind::ArrayLit: {
                const F1uxType arr_t = (slot_dst_type_ && slot_dst_type_->kind == TypeKind::Array)
                    ? *slot_dst_type_
                    : e.inferred_type;
                const int64_t dst = (agg_dest_off != 0) ? agg_dest_off
                    : alloc_stack(std::max<int64_t>(8, arr_t.size_bytes()), arr_t.align_bytes());
                const F1uxType elem_t = arr_t.elem_type ? *arr_t.elem_type : F1uxType::make(TypeKind::I64);
                const int64_t esz = elem_t.size_bytes();
                for (size_t i = 0; i < e.args.size(); ++i) {
                    if (!emit_store_expr_to_slot(*e.args[i], elem_t, dst - static_cast<int64_t>(i) * esz, err)) {
                        return false;
                    }
                }
                return true;
            }

            case Expr::Kind::Index: {
                const F1uxType tns_t = F1uxType::make_tensor({});
                const F1uxType i64_t = F1uxType::make(TypeKind::I64);
                const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                if (e.lhs->kind == Expr::Kind::Index && e.lhs->lhs->inferred_type.kind == TypeKind::Tensor) {
                    const int64_t st_slot = alloc_stack(8, 8);
                    const int64_t si_slot = alloc_stack(8, 8);
                    const int64_t sj_slot = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.lhs->lhs, tns_t, st_slot, err)) return false;
                    if (!emit_store_expr_to_slot(*e.lhs->rhs, i64_t, si_slot, err)) return false;
                    if (!emit_store_expr_to_slot(*e.rhs,      i64_t, sj_slot, err)) return false;
                    emit_abi_call("f1ux_tensor_get_2d",
                                  {{tns_t, st_slot}, {i64_t, si_slot}, {i64_t, sj_slot}},
                                  false, f32_t, 0);
                    return true;
                }
                if (e.lhs->inferred_type.kind == TypeKind::Tensor) {
                    const int64_t st_slot = alloc_stack(8, 8);
                    const int64_t si_slot = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.lhs, tns_t, st_slot, err)) return false;
                    if (!emit_store_expr_to_slot(*e.rhs, i64_t, si_slot, err)) return false;
                    emit_abi_call("f1ux_tensor_get",
                                  {{tns_t, st_slot}, {i64_t, si_slot}},
                                  false, f32_t, 0);
                    return true;
                }
                if (!emit_lvalue_addr(e, err)) return false;
                emit_load_from_addr_rax(e.inferred_type, agg_dest_off);
                return true;
            }

            case Expr::Kind::Unary:
                return emit_unary(e, agg_dest_off, err);

            case Expr::Kind::Binary:
                return emit_binary(e, agg_dest_off, err);

            case Expr::Kind::Call:
                return emit_call(e, agg_dest_off, err);
        }
        return false;
    }

    bool emit_lvalue_addr(Expr& e, std::string& err) {
        if (e.kind == Expr::Kind::Var) {
            auto it = locals_.find(e.str_val);
            if (it == locals_.end()) {
                auto ait = comptime_arr_labels_.find(e.str_val);
                if (ait != comptime_arr_labels_.end()) {
                    body_os_ << "    lea rax, [rip + " << ait->second << "]\n";
                    return true;
                }
                err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                               "Unknown variable '" + e.str_val + "'");
                return false;
            }
            body_os_ << "    lea rax, [rbp - " << it->second.rbp_offset << "]\n";
            return true;
        }
        if (e.kind == Expr::Kind::Index) {
            const F1uxType base_t = e.lhs->inferred_type;
            const int64_t base_slot = alloc_stack(8, 8);
            if (base_t.kind == TypeKind::Ptr) {
                if (!emit_expr(*e.lhs, 0, err)) return false;
            } else if (base_t.kind == TypeKind::Slice) {
                if (!emit_lvalue_addr(*e.lhs, err)) return false;
                body_os_ << "    mov rax, qword ptr [rax]\n";
            } else if (base_t.kind == TypeKind::List) {
                if (!emit_expr(*e.lhs, 0, err)) return false;
                body_os_ << "    mov rax, qword ptr [rax]\n";
            } else {
                if (!emit_lvalue_addr(*e.lhs, err)) return false;
            }
            body_os_ << "    mov qword ptr [rbp - " << base_slot << "], rax\n";
            if (!emit_expr(*e.rhs, 0, err)) return false;
            emit_convert_scalar(e.rhs->inferred_type, F1uxType::make(TypeKind::I64));
            const int64_t esz = e.inferred_type.size_bytes();
            body_os_ << "    imul rax, " << esz << "\n";
            body_os_ << "    add rax, qword ptr [rbp - " << base_slot << "]\n";
            return true;
        }
        if (e.kind == Expr::Kind::Unary && !e.op.empty() && e.op[0] == '.') {
            const F1uxType sub_t = e.lhs->inferred_type;
            if (sub_t.kind == TypeKind::Ptr) {
                if (!emit_expr(*e.lhs, 0, err)) return false;
            } else {
                if (!emit_lvalue_addr(*e.lhs, err)) return false;
            }
            const F1uxType st_t = (sub_t.kind == TypeKind::Ptr && sub_t.pointee) ? *sub_t.pointee : sub_t;
            const std::string fname = e.op.substr(1);
            if (st_t.kind == TypeKind::Struct) {
                auto sit = struct_decls_.find(st_t.struct_name);
                if (sit != struct_decls_.end()) {
                    for (const auto& f : sit->second->fields) {
                        if (f.name == fname) {
                            if (f.offset != 0) body_os_ << "    add rax, " << f.offset << "\n";
                            return true;
                        }
                    }
                }
            } else if (st_t.kind == TypeKind::Vec2 || st_t.kind == TypeKind::Vec3 || st_t.kind == TypeKind::Vec4) {
                int64_t foff = 0;
                if (fname == "y" || fname == "g") foff = 4;
                else if (fname == "z" || fname == "b") foff = 8;
                else if (fname == "w" || fname == "a") foff = 12;
                if (foff != 0) body_os_ << "    add rax, " << foff << "\n";
                return true;
            }
            err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                           "Unknown field '" + fname + "'");
            return false;
        }
        err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                       "Expression is not an assignable lvalue");
        return false;
    }

    void emit_load_from_addr_rax(const F1uxType& t, int64_t agg_dest_off) {
        if (t.is_aggregate()) {
            if (agg_dest_off != 0) {
                for (int64_t pos = 0; pos < t.size_bytes(); ) {
                    if (t.size_bytes() - pos >= 8) {
                        body_os_ << "    mov rcx, qword ptr [rax + " << pos << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << (agg_dest_off - pos) << "], rcx\n";
                        pos += 8;
                    } else if (t.size_bytes() - pos >= 4) {
                        body_os_ << "    mov ecx, dword ptr [rax + " << pos << "]\n";
                        body_os_ << "    mov dword ptr [rbp - " << (agg_dest_off - pos) << "], ecx\n";
                        pos += 4;
                    } else {
                        body_os_ << "    mov cl, byte ptr [rax + " << pos << "]\n";
                        body_os_ << "    mov byte ptr [rbp - " << (agg_dest_off - pos) << "], cl\n";
                        pos += 1;
                    }
                }
            }
            return;
        }
        if (t.kind == TypeKind::F32)      body_os_ << "    movss xmm0, dword ptr [rax]\n";
        else if (t.kind == TypeKind::F64) body_os_ << "    movsd xmm0, qword ptr [rax]\n";
        else if (t.kind == TypeKind::I8)  body_os_ << "    movsx rax, byte ptr [rax]\n";
        else if (t.kind == TypeKind::I16) body_os_ << "    movsx rax, word ptr [rax]\n";
        else if (t.kind == TypeKind::I32) body_os_ << "    movsxd rax, dword ptr [rax]\n";
        else if (t.kind == TypeKind::U8 || t.kind == TypeKind::Bool)
                                          body_os_ << "    movzx eax, byte ptr [rax]\n";
        else if (t.kind == TypeKind::U16) body_os_ << "    movzx eax, word ptr [rax]\n";
        else if (t.kind == TypeKind::U32) body_os_ << "    mov eax, dword ptr [rax]\n";
        else                              body_os_ << "    mov rax, qword ptr [rax]\n";
    }

    void emit_store_to_addr_rcx(const F1uxType& t) {
        if (t.kind == TypeKind::F32)      body_os_ << "    movss dword ptr [rcx], xmm0\n";
        else if (t.kind == TypeKind::F64) body_os_ << "    movsd qword ptr [rcx], xmm0\n";
        else if (t.kind == TypeKind::I8 || t.kind == TypeKind::U8 || t.kind == TypeKind::Bool)
                                          body_os_ << "    mov byte ptr [rcx], al\n";
        else if (t.kind == TypeKind::I16 || t.kind == TypeKind::U16)
                                          body_os_ << "    mov word ptr [rcx], ax\n";
        else if (t.kind == TypeKind::I32 || t.kind == TypeKind::U32)
                                          body_os_ << "    mov dword ptr [rcx], eax\n";
        else                              body_os_ << "    mov qword ptr [rcx], rax\n";
    }

    bool emit_unary(Expr& e, int64_t agg_dest_off, std::string& err) {
        if (e.op == "&") {
            if (e.lhs->kind == Expr::Kind::Index ||
                (e.lhs->kind == Expr::Kind::Unary && (e.lhs->op == "*" || (!e.lhs->op.empty() && e.lhs->op[0] == '.')))) {
                return emit_lvalue_addr(*e.lhs, err);
            }
            if (e.lhs->kind != Expr::Kind::Var) {
                err = "'&' requires a variable";
                return false;
            }
            auto it = locals_.find(e.lhs->str_val);
            if (it != locals_.end()) {
                body_os_ << "    lea rax, [rbp - " << it->second.rbp_offset << "]\n";
                return true;
            }
            if (fn_sigs_.count(e.lhs->str_val) != 0) {
                body_os_ << "    lea rax, [rip + " << mangle_sym(e.lhs->str_val) << "]\n";
                return true;
            }
            err = "Unknown variable '" + e.lhs->str_val + "' for '&'";
            return false;
        }
        if (e.op == "*") {
            if (!emit_expr(*e.lhs, 0, err)) return false;
            if (e.inferred_type.kind == TypeKind::F32) {
                body_os_ << "    movss xmm0, dword ptr [rax]\n";
            } else if (e.inferred_type.kind == TypeKind::F64) {
                body_os_ << "    movsd xmm0, qword ptr [rax]\n";
            } else if (e.inferred_type.kind == TypeKind::I32) {
                body_os_ << "    movsxd rax, dword ptr [rax]\n";
            } else {
                body_os_ << "    mov rax, qword ptr [rax]\n";
            }
            return true;
        }
        if (!e.op.empty() && e.op[0] == '.') {
            if (e.lhs->kind == Expr::Kind::Var && enum_decls_.count(e.lhs->str_val) != 0) {
                const EnumDecl* ed = enum_decls_[e.lhs->str_val];
                const std::string vn = e.op.substr(1);
                for (const auto& ev : ed->variants) {
                    if (ev.name == vn) {
                        const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(ed->size_bytes, ed->align_bytes);
                        for (int64_t pos = 0; pos < ed->size_bytes; pos += 8) {
                            body_os_ << "    mov qword ptr [rbp - " << (dst - pos) << "], 0\n";
                        }
                        body_os_ << "    mov dword ptr [rbp - " << dst << "], " << ev.tag << "\n";
                        return true;
                    }
                }
                err = diag_err("E003", e.line, e.col, e.len, "Unknown variant '" + vn + "' of enum '" + ed->name + "'");
                return false;
            }
            if (e.lhs->kind == Expr::Kind::Var && e.lhs->str_val == "Key") {
                const std::string k = e.op.substr(1);
                int kc = 0;
                if (k.size() == 1 && k[0] >= 'A' && k[0] <= 'Z') kc = k[0];
                else if (k.size() == 1 && k[0] >= '0' && k[0] <= '9') kc = k[0];
                else if (k == "Space")     kc = 32;
                else if (k == "Escape")    kc = 256;
                else if (k == "Enter")     kc = 257;
                else if (k == "Tab")       kc = 258;
                else if (k == "Backspace") kc = 259;
                else if (k == "Right")     kc = 262;
                else if (k == "Left")      kc = 263;
                else if (k == "Down")      kc = 264;
                else if (k == "Up")        kc = 265;
                else if (k == "LeftShift") kc = 340;
                else if (k == "LeftCtrl")  kc = 341;
                else if (k == "RightShift") kc = 344;
                else if (k == "RightCtrl")  kc = 345;
                else if (k == "Delete")    kc = 261;
                else if (k == "Insert")    kc = 260;
                else if (k == "Home")      kc = 268;
                else if (k == "End")       kc = 269;
                else if (k == "PageUp")    kc = 266;
                else if (k == "PageDown")  kc = 267;
                else if (k == "F1")  kc = 290;
                else if (k == "F2")  kc = 291;
                else if (k == "F3")  kc = 292;
                else if (k == "F4")  kc = 293;
                else if (k == "F5")  kc = 294;
                else if (k == "F6")  kc = 295;
                else if (k == "F7")  kc = 296;
                else if (k == "F8")  kc = 297;
                else if (k == "F9")  kc = 298;
                else if (k == "F10") kc = 299;
                else if (k == "F11") kc = 300;
                else if (k == "F12") kc = 301;
                body_os_ << "    mov eax, " << kc << "\n";
                return true;
            }
            if (e.lhs->kind == Expr::Kind::Var && e.lhs->str_val == "Mouse") {
                const std::string m = e.op.substr(1);
                int mc = (m == "Right") ? 1 : ((m == "Middle") ? 2 : 0);
                body_os_ << "    mov eax, " << mc << "\n";
                return true;
            }
            if (e.lhs->kind == Expr::Kind::Unary && e.lhs->op == ".Color" &&
                e.lhs->lhs && e.lhs->lhs->kind == Expr::Kind::Var && e.lhs->lhs->str_val == "gfx") {
                const std::string cn = e.op.substr(1);
                float r = 1.0f, g = 1.0f, b = 1.0f, a = 1.0f;
                if (cn == "Black")       { r = 0.0f; g = 0.0f; b = 0.0f; }
                else if (cn == "Red")    { r = 1.0f; g = 0.2f; b = 0.2f; }
                else if (cn == "Green")  { r = 0.2f; g = 0.9f; b = 0.3f; }
                else if (cn == "Blue")   { r = 0.2f; g = 0.5f; b = 1.0f; }
                else if (cn == "Orange") { r = 1.0f; g = 0.55f; b = 0.0f; }
                else if (cn == "Cyan")   { r = 0.2f; g = 0.85f; b = 0.95f; }
                else if (cn == "Yellow") { r = 1.0f; g = 0.9f; b = 0.2f; }
                else if (cn == "Gray")   { r = 0.5f; g = 0.5f; b = 0.5f; }
                const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 4);
                const float rgba[4] = {r, g, b, a};
                for (int i = 0; i < 4; ++i) {
                    const std::string lbl = intern_f32(rgba[i]);
                    body_os_ << "    mov eax, dword ptr [rip + " << lbl << "]\n";
                    body_os_ << "    mov dword ptr [rbp - " << (dst - i * 4) << "], eax\n";
                }
                return true;
            }
            const F1uxType sub_t = e.lhs->inferred_type;
            const F1uxType st_t = (sub_t.kind == TypeKind::Ptr && sub_t.pointee) ? *sub_t.pointee : sub_t;
            if (sub_t.kind == TypeKind::List && (e.op == ".len" || e.op == ".data")) {
                if (!emit_expr(*e.lhs, 0, err)) return false;
                if (e.op == ".len") body_os_ << "    mov rax, qword ptr [rax + 8]\n";
                else                body_os_ << "    mov rax, qword ptr [rax]\n";
                return true;
            }
            if (e.op == ".len" && st_t.kind == TypeKind::Array) {
                body_os_ << "    mov rax, " << st_t.array_len << "\n";
                return true;
            }
            if (st_t.kind == TypeKind::Struct ||
                ((st_t.kind == TypeKind::Vec2 || st_t.kind == TypeKind::Vec3 || st_t.kind == TypeKind::Vec4) &&
                 e.op != ".data" && e.op != ".len")) {
                if (!emit_lvalue_addr(e, err)) return false;
                emit_load_from_addr_rax(e.inferred_type, agg_dest_off);
                return true;
            }
            if (e.lhs->kind != Expr::Kind::Var) {
                err = "Field access requires a variable";
                return false;
            }
            auto it = locals_.find(e.lhs->str_val);
            if (it == locals_.end()) {
                err = "Unknown variable '" + e.lhs->str_val + "'";
                return false;
            }
            const int64_t base = it->second.rbp_offset;
            if (e.op == ".x" || e.op == ".r")      body_os_ << "    movss xmm0, dword ptr [rbp - " << base << "]\n";
            else if (e.op == ".y" || e.op == ".g") body_os_ << "    movss xmm0, dword ptr [rbp - " << (base - 4) << "]\n";
            else if (e.op == ".z" || e.op == ".b") body_os_ << "    movss xmm0, dword ptr [rbp - " << (base - 8) << "]\n";
            else if (e.op == ".w" || e.op == ".a") body_os_ << "    movss xmm0, dword ptr [rbp - " << (base - 12) << "]\n";
            else if (e.op == ".data")              body_os_ << "    mov rax, qword ptr [rbp - " << base << "]\n";
            else if (e.op == ".len")               body_os_ << "    mov rax, qword ptr [rbp - " << (base - 8) << "]\n";
            else {
                err = "Unknown field '" + e.op + "'";
                return false;
            }
            return true;
        }
        if (e.op == "-" && (e.inferred_type.kind == TypeKind::Vec2 ||
                            e.inferred_type.kind == TypeKind::Vec3 ||
                            e.inferred_type.kind == TypeKind::Vec4)) {
            const int ncomp = static_cast<int>(e.inferred_type.size_bytes() / 4);
            const int64_t src_slot = alloc_stack(e.inferred_type.size_bytes(), 4);
            const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(e.inferred_type.size_bytes(), 4);
            if (!emit_store_expr_to_slot(*e.lhs, e.inferred_type, src_slot, err)) return false;
            const std::string mask = intern_f32(-0.0f);
            for (int i = 0; i < ncomp; ++i) {
                body_os_ << "    movss xmm0, dword ptr [rbp - " << (src_slot - i * 4) << "]\n";
                body_os_ << "    xorps xmm0, xmmword ptr [rip + " << mask << "]\n";
                body_os_ << "    movss dword ptr [rbp - " << (dst - i * 4) << "], xmm0\n";
            }
            return true;
        }
        if (!emit_expr(*e.lhs, 0, err)) return false;
        if (e.op == "-") {
            if (e.inferred_type.kind == TypeKind::F64) {
                const std::string mask = intern_f64(-0.0);
                body_os_ << "    xorpd xmm0, xmmword ptr [rip + " << mask << "]\n";
            } else if (e.inferred_type.kind == TypeKind::F32) {
                const std::string mask = intern_f32(-0.0f);
                body_os_ << "    xorps xmm0, xmmword ptr [rip + " << mask << "]\n";
            } else {
                body_os_ << "    neg rax\n";
            }
        } else if (e.op == "!" || e.op == "not") {
            body_os_ << "    test al, al\n";
            body_os_ << "    sete al\n";
            body_os_ << "    movzx eax, al\n";
        } else if (e.op == "~") {
            body_os_ << "    not rax\n";
            emit_convert_scalar(F1uxType::make(TypeKind::U64), e.inferred_type);
        }
        return true;
    }

    bool emit_binary(Expr& e, int64_t agg_dest_off, std::string& err) {
        if (e.op == "and" || e.op == "or") {
            const std::string sc_lbl  = new_label("logic_sc");
            const std::string end_lbl = new_label("logic_end");
            if (!emit_expr(*e.lhs, 0, err)) return false;
            body_os_ << "    test al, al\n";
            body_os_ << (e.op == "and" ? "    jz " : "    jnz ") << sc_lbl << "\n";
            if (!emit_expr(*e.rhs, 0, err)) return false;
            body_os_ << "    test al, al\n";
            body_os_ << "    setne al\n";
            body_os_ << "    movzx eax, al\n";
            body_os_ << "    jmp " << end_lbl << "\n";
            body_os_ << sc_lbl << ":\n";
            body_os_ << "    mov eax, " << (e.op == "and" ? 0 : 1) << "\n";
            body_os_ << end_lbl << ":\n";
            return true;
        }

        if (e.op == "@") {
            const F1uxType& lt = e.lhs->inferred_type;
            const F1uxType& rt = e.rhs->inferred_type;
            if (lt.tensor_dims.size() == 2 && rt.tensor_dims.size() == 2 &&
                lt.tensor_dims[1] != rt.tensor_dims[0]) {
                err = diag_err("E002", e.line, e.col, e.len,
                    "Shape mismatch in '@': left is [" +
                    std::to_string(lt.tensor_dims[0]) + ", " + std::to_string(lt.tensor_dims[1]) +
                    "], right is [" +
                    std::to_string(rt.tensor_dims[0]) + ", " + std::to_string(rt.tensor_dims[1]) +
                    "] (" + std::to_string(lt.tensor_dims[1]) + " != " +
                    std::to_string(rt.tensor_dims[0]) + ")");
                return false;
            }
            const F1uxType tns = F1uxType::make_tensor({});
            const int64_t lhs_slot = alloc_stack(8, 8);
            const int64_t rhs_slot = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, tns, lhs_slot, err)) return false;
            if (!emit_store_expr_to_slot(*e.rhs, tns, rhs_slot, err)) return false;
            emit_abi_call("f1ux_matmul_new", {{tns, lhs_slot}, {tns, rhs_slot}}, false, tns, 0);
            return true;
        }

        const F1uxType lt = e.lhs->inferred_type;
        const F1uxType rt = e.rhs->inferred_type;
        if (lt.kind == TypeKind::Vec2 || lt.kind == TypeKind::Vec3 || lt.kind == TypeKind::Vec4 ||
            rt.kind == TypeKind::Vec2 || rt.kind == TypeKind::Vec3 || rt.kind == TypeKind::Vec4) {
            const F1uxType vt = (lt.kind == TypeKind::Vec2 || lt.kind == TypeKind::Vec3 || lt.kind == TypeKind::Vec4) ? lt : rt;
            const int ncomp = static_cast<int>(vt.size_bytes() / 4);
            const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(vt.size_bytes(), 4);
            const int64_t lslot = alloc_stack(std::max<int64_t>(8, lt.size_bytes()), 4);
            const int64_t rslot = alloc_stack(std::max<int64_t>(8, rt.size_bytes()), 4);
            if (lt.is_aggregate()) {
                if (!emit_store_expr_to_slot(*e.lhs, vt, lslot, err)) return false;
            } else {
                if (!emit_store_expr_to_slot(*e.lhs, F1uxType::make(TypeKind::F32), lslot, err)) return false;
            }
            if (rt.is_aggregate()) {
                if (!emit_store_expr_to_slot(*e.rhs, vt, rslot, err)) return false;
            } else {
                if (!emit_store_expr_to_slot(*e.rhs, F1uxType::make(TypeKind::F32), rslot, err)) return false;
            }
            for (int i = 0; i < ncomp; ++i) {
                const int64_t loff = lt.is_aggregate() ? (lslot - i * 4) : lslot;
                const int64_t roff = rt.is_aggregate() ? (rslot - i * 4) : rslot;
                body_os_ << "    movss xmm0, dword ptr [rbp - " << loff << "]\n";
                body_os_ << "    movss xmm1, dword ptr [rbp - " << roff << "]\n";
                if (e.op == "+")      body_os_ << "    addss xmm0, xmm1\n";
                else if (e.op == "-") body_os_ << "    subss xmm0, xmm1\n";
                else if (e.op == "*") body_os_ << "    mulss xmm0, xmm1\n";
                else if (e.op == "/") body_os_ << "    divss xmm0, xmm1\n";
                body_os_ << "    movss dword ptr [rbp - " << (dst - i * 4) << "], xmm0\n";
            }
            return true;
        }
        const bool is_flt = lt.is_float() || rt.is_float();
        const bool is_f32 = (lt.kind == TypeKind::F32 && rt.kind == TypeKind::F32);
        const bool is_uns = !is_flt && (lt.is_unsigned_int() || rt.is_unsigned_int());
        const F1uxType op_type = is_flt
            ? F1uxType::make(is_f32 ? TypeKind::F32 : TypeKind::F64)
            : F1uxType::make(is_uns ? TypeKind::U64 : TypeKind::I64);

        if (e.op == "**" && is_flt) {
            const F1uxType f64_t = F1uxType::make(TypeKind::F64);
            const int64_t lhs_slot = alloc_stack(8, 8);
            const int64_t rhs_slot = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, f64_t, lhs_slot, err)) return false;
            if (!emit_store_expr_to_slot(*e.rhs, f64_t, rhs_slot, err)) return false;
            emit_abi_call("pow", {{f64_t, lhs_slot}, {f64_t, rhs_slot}}, false, f64_t, 0);
            if (is_f32) {
                body_os_ << "    cvtsd2ss xmm0, xmm0\n";
            }
            return true;
        }

        const int64_t lhs_slot = alloc_stack(8, 8);
        if (!emit_store_expr_to_slot(*e.lhs, op_type, lhs_slot, err)) return false;
        if (!emit_expr(*e.rhs, 0, err)) return false;
        emit_convert_scalar(rt, op_type);

        if (is_flt) {
            if (is_f32) {
                body_os_ << "    movss xmm1, xmm0\n";
                body_os_ << "    movss xmm0, dword ptr [rbp - " << lhs_slot << "]\n";
                if (e.op == "+")      body_os_ << "    addss xmm0, xmm1\n";
                else if (e.op == "-") body_os_ << "    subss xmm0, xmm1\n";
                else if (e.op == "*") body_os_ << "    mulss xmm0, xmm1\n";
                else if (e.op == "/") body_os_ << "    divss xmm0, xmm1\n";
                else {
                    body_os_ << "    ucomiss xmm0, xmm1\n";
                    emit_float_cc(e.op);
                }
            } else {
                body_os_ << "    movsd xmm1, xmm0\n";
                body_os_ << "    movsd xmm0, qword ptr [rbp - " << lhs_slot << "]\n";
                if (e.op == "+")      body_os_ << "    addsd xmm0, xmm1\n";
                else if (e.op == "-") body_os_ << "    subsd xmm0, xmm1\n";
                else if (e.op == "*") body_os_ << "    mulsd xmm0, xmm1\n";
                else if (e.op == "/") body_os_ << "    divsd xmm0, xmm1\n";
                else {
                    body_os_ << "    ucomisd xmm0, xmm1\n";
                    emit_float_cc(e.op);
                }
            }
            return true;
        }

        body_os_ << "    mov rcx, rax\n";
        body_os_ << "    mov rax, qword ptr [rbp - " << lhs_slot << "]\n";
        if (e.op == "+")       body_os_ << "    add rax, rcx\n";
        else if (e.op == "-")  body_os_ << "    sub rax, rcx\n";
        else if (e.op == "*")  body_os_ << "    imul rax, rcx\n";
        else if (e.op == "<<") body_os_ << "    shl rax, cl\n";
        else if (e.op == ">>") body_os_ << (is_uns ? "    shr rax, cl\n" : "    sar rax, cl\n");
        else if (e.op == "&")  body_os_ << "    and rax, rcx\n";
        else if (e.op == "|")  body_os_ << "    or rax, rcx\n";
        else if (e.op == "^")  body_os_ << "    xor rax, rcx\n";
        else if (e.op == "**") {
            const std::string loop_lbl = new_label("pow_loop");
            const std::string even_lbl = new_label("pow_even");
            const std::string zero_lbl = new_label("pow_zero");
            const std::string done_lbl = new_label("pow_done");
            body_os_ << "    mov rdx, 1\n";
            body_os_ << "    test rcx, rcx\n";
            body_os_ << "    js " << zero_lbl << "\n";
            body_os_ << loop_lbl << ":\n";
            body_os_ << "    test rcx, rcx\n";
            body_os_ << "    jz " << done_lbl << "\n";
            body_os_ << "    test rcx, 1\n";
            body_os_ << "    jz " << even_lbl << "\n";
            body_os_ << "    imul rdx, rax\n";
            body_os_ << even_lbl << ":\n";
            body_os_ << "    imul rax, rax\n";
            body_os_ << "    shr rcx, 1\n";
            body_os_ << "    jmp " << loop_lbl << "\n";
            body_os_ << zero_lbl << ":\n";
            body_os_ << "    xor edx, edx\n";
            body_os_ << done_lbl << ":\n";
            body_os_ << "    mov rax, rdx\n";
        } else if (e.op == "/") {
            if (is_uns) body_os_ << "    xor edx, edx\n    div rcx\n";
            else        body_os_ << "    cqo\n    idiv rcx\n";
        } else if (e.op == "%") {
            if (is_uns) body_os_ << "    xor edx, edx\n    div rcx\n    mov rax, rdx\n";
            else        body_os_ << "    cqo\n    idiv rcx\n    mov rax, rdx\n";
        } else {
            body_os_ << "    cmp rax, rcx\n";
            if (e.op == "==")      body_os_ << "    sete al\n";
            else if (e.op == "!=") body_os_ << "    setne al\n";
            else if (e.op == "<")  body_os_ << (is_uns ? "    setb al\n"  : "    setl al\n");
            else if (e.op == "<=") body_os_ << (is_uns ? "    setbe al\n" : "    setle al\n");
            else if (e.op == ">")  body_os_ << (is_uns ? "    seta al\n"  : "    setg al\n");
            else if (e.op == ">=") body_os_ << (is_uns ? "    setae al\n" : "    setge al\n");
            body_os_ << "    movzx eax, al\n";
        }
        return true;
    }

    void emit_float_cc(const std::string& op) {
        if (op == "==")      body_os_ << "    sete al\n";
        else if (op == "!=") body_os_ << "    setne al\n";
        else if (op == "<")  body_os_ << "    setb al\n";
        else if (op == "<=") body_os_ << "    setbe al\n";
        else if (op == ">")  body_os_ << "    seta al\n";
        else if (op == ">=") body_os_ << "    setae al\n";
        body_os_ << "    movzx eax, al\n";
    }

    bool emit_method_call(Expr& e, int64_t agg_dest_off, std::string& err) {
        const F1uxType i64_t = F1uxType::make(TypeKind::I64);
        const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));

        {
            const F1uxType lhs_t = e.lhs->inferred_type;
            std::string sname;
            if (lhs_t.kind == TypeKind::Struct) sname = lhs_t.struct_name;
            else if (lhs_t.kind == TypeKind::Ptr && lhs_t.pointee && lhs_t.pointee->kind == TypeKind::Struct)
                sname = lhs_t.pointee->struct_name;
            if (!sname.empty()) {
                const std::string mangled = sname + "_" + e.op;
                if (fn_decls_.count(mangled) != 0) {
                    Expr call_e;
                    call_e.kind = Expr::Kind::Call;
                    call_e.str_val = mangled;
                    call_e.line = e.line;
                    call_e.inferred_type = e.inferred_type;
                    if (lhs_t.kind == TypeKind::Ptr) {
                        call_e.args.push_back(std::move(e.lhs));
                    } else {
                        auto addr_e = std::make_unique<Expr>();
                        addr_e->kind = Expr::Kind::Unary;
                        addr_e->op = "&";
                        addr_e->line = e.line;
                        addr_e->lhs = std::move(e.lhs);
                        addr_e->inferred_type = F1uxType::make_ptr(lhs_t);
                        call_e.args.push_back(std::move(addr_e));
                    }
                    call_e.arg_names.push_back("");
                    for (size_t i = 0; i < e.args.size(); ++i) {
                        call_e.args.push_back(std::move(e.args[i]));
                        call_e.arg_names.push_back(i < e.arg_names.size() ? e.arg_names[i] : "");
                    }
                    return emit_call(call_e, agg_dest_off, err);
                }
                auto sit = struct_decls_.find(sname);
                if (sit != struct_decls_.end()) {
                    for (const auto& f : sit->second->fields) {
                        if (f.name == e.op && f.type.kind == TypeKind::FnPtr) {
                            const int64_t fn_slot = alloc_stack(8, 8);
                            if (lhs_t.kind == TypeKind::Ptr) {
                                if (!emit_expr(*e.lhs, 0, err)) return false;
                            } else {
                                if (!emit_lvalue_addr(*e.lhs, err)) return false;
                            }
                            if (f.offset != 0) body_os_ << "    add rax, " << f.offset << "\n";
                            body_os_ << "    mov rax, qword ptr [rax]\n";
                            body_os_ << "    mov qword ptr [rbp - " << fn_slot << "], rax\n";
                            return emit_indirect_fn_call(f.type, fn_slot, e.args, e.line, e.col, e.len, agg_dest_off, err);
                        }
                    }
                }
            }
        }

        if (e.lhs->kind == Expr::Kind::Var && enum_decls_.count(e.lhs->str_val) != 0) {
            const EnumDecl* ed = enum_decls_[e.lhs->str_val];
            for (const auto& ev : ed->variants) {
                if (ev.name == e.op) {
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(ed->size_bytes, ed->align_bytes);
                    for (int64_t pos = 0; pos < ed->size_bytes; pos += 8) {
                        body_os_ << "    mov qword ptr [rbp - " << (dst - pos) << "], 0\n";
                    }
                    body_os_ << "    mov dword ptr [rbp - " << dst << "], " << ev.tag << "\n";
                    for (size_t k = 0; k < ev.fields.size() && k < e.args.size(); ++k) {
                        if (!emit_store_expr_to_slot(*e.args[k], ev.fields[k].type,
                                                     dst - (ed->payload_offset + ev.fields[k].offset), err)) {
                            return false;
                        }
                    }
                    return true;
                }
            }
            err = diag_err("E003", e.line, e.col, e.len, "Unknown variant '" + e.op + "' of enum '" + ed->name + "'");
            return false;
        }
        if (e.lhs->kind == Expr::Kind::Var) {
            const std::string& ns = e.lhs->str_val;
            if (ns == "math") {
                if (e.op == "abs" || e.op == "min" || e.op == "max" || e.op == "clamp" ||
                    e.op == "sqrt" || e.op == "sin" || e.op == "cos" ||
                    e.op == "tan" || e.op == "floor" || e.op == "ceil") {
                    e.str_val = e.op;
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "dot" && e.args.size() == 2) {
                    const F1uxType vt = e.args[0]->inferred_type;
                    const int ncomp = static_cast<int>(vt.size_bytes() / 4);
                    const int64_t sa = alloc_stack(vt.size_bytes(), 4);
                    const int64_t sb = alloc_stack(vt.size_bytes(), 4);
                    if (!emit_store_expr_to_slot(*e.args[0], vt, sa, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], vt, sb, err)) return false;
                    body_os_ << "    xorps xmm0, xmm0\n";
                    for (int i = 0; i < ncomp; ++i) {
                        body_os_ << "    movss xmm1, dword ptr [rbp - " << (sa - i * 4) << "]\n";
                        body_os_ << "    mulss xmm1, dword ptr [rbp - " << (sb - i * 4) << "]\n";
                        body_os_ << "    addss xmm0, xmm1\n";
                    }
                    return true;
                }
                if ((e.op == "length_sq" || e.op == "length") && e.args.size() == 1) {
                    const F1uxType vt = e.args[0]->inferred_type;
                    const int ncomp = static_cast<int>(vt.size_bytes() / 4);
                    const int64_t sv = alloc_stack(vt.size_bytes(), 4);
                    if (!emit_store_expr_to_slot(*e.args[0], vt, sv, err)) return false;
                    body_os_ << "    xorps xmm0, xmm0\n";
                    for (int i = 0; i < ncomp; ++i) {
                        body_os_ << "    movss xmm1, dword ptr [rbp - " << (sv - i * 4) << "]\n";
                        body_os_ << "    mulss xmm1, xmm1\n";
                        body_os_ << "    addss xmm0, xmm1\n";
                    }
                    if (e.op == "length") body_os_ << "    sqrtss xmm0, xmm0\n";
                    return true;
                }
                if (e.op == "normalize" && e.args.size() == 1) {
                    const F1uxType vt = e.args[0]->inferred_type;
                    const int ncomp = static_cast<int>(vt.size_bytes() / 4);
                    const int64_t sv  = alloc_stack(vt.size_bytes(), 4);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(vt.size_bytes(), 4);
                    if (!emit_store_expr_to_slot(*e.args[0], vt, sv, err)) return false;
                    body_os_ << "    xorps xmm2, xmm2\n";
                    for (int i = 0; i < ncomp; ++i) {
                        body_os_ << "    movss xmm1, dword ptr [rbp - " << (sv - i * 4) << "]\n";
                        body_os_ << "    mulss xmm1, xmm1\n";
                        body_os_ << "    addss xmm2, xmm1\n";
                    }
                    body_os_ << "    sqrtss xmm2, xmm2\n";
                    for (int i = 0; i < ncomp; ++i) {
                        body_os_ << "    movss xmm0, dword ptr [rbp - " << (sv - i * 4) << "]\n";
                        body_os_ << "    divss xmm0, xmm2\n";
                        body_os_ << "    movss dword ptr [rbp - " << (dst - i * 4) << "], xmm0\n";
                    }
                    return true;
                }
                if (e.op == "cross" && e.args.size() == 2) {
                    const F1uxType v3 = F1uxType::make(TypeKind::Vec3);
                    const int64_t sa  = alloc_stack(12, 4);
                    const int64_t sb  = alloc_stack(12, 4);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(12, 4);
                    if (!emit_store_expr_to_slot(*e.args[0], v3, sa, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], v3, sb, err)) return false;
                    auto comp = [&](int dst_i, int a1, int b1, int a2, int b2) {
                        body_os_ << "    movss xmm0, dword ptr [rbp - " << (sa - a1 * 4) << "]\n";
                        body_os_ << "    mulss xmm0, dword ptr [rbp - " << (sb - b1 * 4) << "]\n";
                        body_os_ << "    movss xmm1, dword ptr [rbp - " << (sa - a2 * 4) << "]\n";
                        body_os_ << "    mulss xmm1, dword ptr [rbp - " << (sb - b2 * 4) << "]\n";
                        body_os_ << "    subss xmm0, xmm1\n";
                        body_os_ << "    movss dword ptr [rbp - " << (dst - dst_i * 4) << "], xmm0\n";
                    };
                    comp(0, 1, 2, 2, 1);
                    comp(1, 2, 0, 0, 2);
                    comp(2, 0, 1, 1, 0);
                    return true;
                }
                if (e.op == "AABB" || e.op == "Sphere" || e.op == "Ray" || e.op == "RayHit") {
                    e.str_val = e.op;
                    return emit_call(e, agg_dest_off, err);
                }
                if ((e.op == "check_aabb" || e.op == "check_sphere" || e.op == "check_aabb_sphere") && e.args.size() == 2) {
                    const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                    const F1uxType bl_t  = F1uxType::make(TypeKind::Bool);
                    auto store_p = [&](Expr& ex, int64_t pslot) -> bool {
                        const int64_t sz = std::max<int64_t>(16, ex.inferred_type.size_bytes());
                        const int64_t tmp = alloc_stack(sz, 8);
                        if (!emit_store_expr_to_slot(ex, ex.inferred_type, tmp, err)) return false;
                        body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << pslot << "], rax\n";
                        return true;
                    };
                    const int64_t sa = alloc_stack(8, 8), sb = alloc_stack(8, 8);
                    if (!store_p(*e.args[0], sa)) return false;
                    if (!store_p(*e.args[1], sb)) return false;
                    const char* fn = (e.op == "check_aabb") ? "f1ux_math_check_aabb"
                                   : (e.op == "check_sphere") ? "f1ux_math_check_sphere"
                                   : "f1ux_math_check_aabb_sphere";
                    emit_abi_call(fn, {{ptr_t, sa}, {ptr_t, sb}}, false, bl_t, 0);
                    return true;
                }
                if ((e.op == "raycast_aabb" || e.op == "raycast_sphere") && e.args.size() == 2) {
                    const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                    const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
                    auto store_p = [&](Expr& ex, int64_t pslot) -> bool {
                        const int64_t sz = std::max<int64_t>(16, ex.inferred_type.size_bytes());
                        const int64_t tmp = alloc_stack(sz, 8);
                        if (!emit_store_expr_to_slot(ex, ex.inferred_type, tmp, err)) return false;
                        body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << pslot << "], rax\n";
                        return true;
                    };
                    const int64_t sr = alloc_stack(8, 8), sb = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    if (!store_p(*e.args[0], sr)) return false;
                    if (!store_p(*e.args[1], sb)) return false;
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(32, 8);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n    mov qword ptr [rbp - " << so << "], rax\n";
                    const char* fn = (e.op == "raycast_aabb") ? "f1ux_math_raycast_aabb_out" : "f1ux_math_raycast_sphere_out";
                    emit_abi_call(fn, {{ptr_t, sr}, {ptr_t, sb}, {ptr_t, so}}, false, vd_t, 0);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n";
                    return true;
                }
                if (e.op == "seed" && e.args.size() == 1) {
                    const F1uxType i64_t = F1uxType::make(TypeKind::I64);
                    const int64_t ss = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i64_t, ss, err)) return false;
                    emit_abi_call("f1ux_math_seed", {{i64_t, ss}}, false, F1uxType::make(TypeKind::Void), 0);
                    return true;
                }
                if (e.op == "rand_i32" && e.args.size() == 2) {
                    const F1uxType i32_t = F1uxType::make(TypeKind::I32);
                    const int64_t s0 = alloc_stack(8, 8), s1 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i32_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i32_t, s1, err)) return false;
                    emit_abi_call("f1ux_math_rand_i32", {{i32_t, s0}, {i32_t, s1}}, false, i32_t, 0);
                    return true;
                }
                if (e.op == "rand_f32" && e.args.empty()) {
                    const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                    emit_abi_call("f1ux_math_rand_f32", {}, false, f32_t, 0);
                    return true;
                }
                if (e.op == "rand_range" && e.args.size() == 2) {
                    const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                    const int64_t s0 = alloc_stack(8, 8), s1 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], f32_t, s1, err)) return false;
                    emit_abi_call("f1ux_math_rand_range", {{f32_t, s0}, {f32_t, s1}}, false, f32_t, 0);
                    return true;
                }
            }
            if (ns == "gfx") {
                const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                const F1uxType i32_t = F1uxType::make(TypeKind::I32);
                const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
                if (e.op == "begin_row" || e.op == "end_row" || e.op == "begin_col" || e.op == "end_col" ||
                    e.op == "label" || e.op == "button" || e.op == "slider_float" ||
                    e.op == "slider_int" || e.op == "checkbox" || e.op == "progressbar") {
                    e.str_val = "gfx_" + e.op;
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "set_vsync" && e.args.size() == 1) {
                    const int64_t sb = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make(TypeKind::Bool), sb, err)) return false;
                    emit_abi_call("f1ux_gfx_set_vsync", {{F1uxType::make(TypeKind::Bool), sb}}, false, F1uxType::make(TypeKind::Void), 0);
                    return true;
                }
                if (e.op == "Camera2D") {
                    e.str_val = "Camera2D";
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "load_texture" && e.args.size() == 1) {
                    const int64_t sp = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n    mov qword ptr [rbp - " << so << "], rax\n";
                    emit_abi_call("f1ux_gfx_load_texture_out", {{ptr_t, sp}, {ptr_t, so}}, false, F1uxType::make(TypeKind::Void), 0);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n";
                    return true;
                }
                if (e.op == "begin_2d" && e.args.size() == 1) {
                    const int64_t tmp = alloc_stack(24, 8), sc = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], e.args[0]->inferred_type, tmp, err)) return false;
                    body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << sc << "], rax\n";
                    emit_abi_call("f1ux_gfx_begin_2d", {{ptr_t, sc}}, false, F1uxType::make(TypeKind::Void), 0);
                    return true;
                }
                if (e.op == "end_2d" && e.args.empty()) {
                    emit_abi_call("f1ux_gfx_end_2d", {}, false, F1uxType::make(TypeKind::Void), 0);
                    return true;
                }
                if (e.op == "Window" && e.args.size() >= 3) {
                    const int64_t s0 = alloc_stack(8, 8);
                    const int64_t s1 = alloc_stack(8, 8);
                    const int64_t s2 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i32_t, s1, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], i32_t, s2, err)) return false;
                    emit_abi_call("f1ux_window_open", {{ptr_t, s0}, {i32_t, s1}, {i32_t, s2}}, false, ptr_t, 0);
                    return true;
                }
                if ((e.op == "rgb" || e.op == "rgba") && e.args.size() >= 3) {
                    const int64_t s0 = alloc_stack(8, 8);
                    const int64_t s1 = alloc_stack(8, 8);
                    const int64_t s2 = alloc_stack(8, 8);
                    const int64_t s3 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i32_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i32_t, s1, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], i32_t, s2, err)) return false;
                    if (e.args.size() >= 4) {
                        if (!emit_store_expr_to_slot(*e.args[3], i32_t, s3, err)) return false;
                    } else {
                        body_os_ << "    mov dword ptr [rbp - " << s3 << "], 255\n";
                    }
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 4);
                    emit_abi_call("f1ux_color_rgb8", {{i32_t, s0}, {i32_t, s1}, {i32_t, s2}, {i32_t, s3}}, false, v4_t, dst);
                    return true;
                }
                if (e.op == "color" && e.args.size() == 4) {
                    const int64_t s0 = alloc_stack(8, 8), s1 = alloc_stack(8, 8), s2 = alloc_stack(8, 8), s3 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], f32_t, s1, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], f32_t, s2, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[3], f32_t, s3, err)) return false;
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 4);
                    emit_abi_call("f1ux_color", {{f32_t, s0}, {f32_t, s1}, {f32_t, s2}, {f32_t, s3}}, false, v4_t, dst);
                    return true;
                }
            }
            if (ns == "gfx3d") {
                const F1uxType ptr_t = F1uxType::make_ptr(F1uxType::make(TypeKind::Void));
                const F1uxType i32_t = F1uxType::make(TypeKind::I32);
                const F1uxType i64_t = F1uxType::make(TypeKind::I64);
                const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                const F1uxType bl_t  = F1uxType::make(TypeKind::Bool);
                const F1uxType v3_t  = F1uxType::make(TypeKind::Vec3);
                const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
                const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
                auto find_arg = [&](size_t pos, const char* nm) -> Expr* {
                    for (size_t i = 0; i < e.args.size(); ++i) {
                        if (i < e.arg_names.size() && e.arg_names[i] == nm) return e.args[i].get();
                    }
                    if (pos < e.args.size() && (pos >= e.arg_names.size() || e.arg_names[pos].empty())) {
                        return e.args[pos].get();
                    }
                    return nullptr;
                };
                auto store_f32_def = [&](Expr* a, float def, int64_t slot) -> bool {
                    if (a) return emit_store_expr_to_slot(*a, f32_t, slot, err);
                    const std::string l = intern_f32(def);
                    body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n"
                             << "    mov dword ptr [rbp - " << slot << "], eax\n";
                    return true;
                };
                auto store_v3_def = [&](Expr* a, float x, float y, float z, int64_t slot) -> bool {
                    if (a) return emit_store_expr_to_slot(*a, v3_t, slot, err);
                    const std::string lx = intern_f32(x), ly = intern_f32(y), lz = intern_f32(z);
                    body_os_ << "    mov eax, dword ptr [rip + " << lx << "]\n    mov dword ptr [rbp - " << slot << "], eax\n"
                             << "    mov eax, dword ptr [rip + " << ly << "]\n    mov dword ptr [rbp - " << (slot - 4) << "], eax\n"
                             << "    mov eax, dword ptr [rip + " << lz << "]\n    mov dword ptr [rbp - " << (slot - 8) << "], eax\n";
                    return true;
                };
                auto store_v4_white = [&](Expr* a, int64_t slot) -> bool {
                    if (a) return emit_store_expr_to_slot(*a, v4_t, slot, err);
                    const std::string l1 = intern_f32(1.0f);
                    for (int i = 0; i < 4; ++i) {
                        body_os_ << "    mov eax, dword ptr [rip + " << l1 << "]\n    mov dword ptr [rbp - " << (slot - i * 4) << "], eax\n";
                    }
                    return true;
                };
                auto store_out_ptr = [&](int64_t dst, int64_t ptr_slot) {
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n    mov qword ptr [rbp - " << ptr_slot << "], rax\n";
                };
                auto store_obj_ptr = [&](Expr& obj, const F1uxType& obj_t, int64_t ptr_slot) -> bool {
                    const int64_t tmp = alloc_stack(std::max<int64_t>(8, obj_t.size_bytes()), 8);
                    if (!emit_store_expr_to_slot(obj, obj_t, tmp, err)) return false;
                    body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << ptr_slot << "], rax\n";
                    return true;
                };

                if (e.op == "Camera") {
                    e.str_val = "Camera";
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "begin" && e.args.size() >= 2) {
                    const int64_t sw = alloc_stack(8, 8), sc = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sw, err)) return false;
                    if (!store_obj_ptr(*e.args[1], e.args[1]->inferred_type, sc)) return false;
                    emit_abi_call("f1ux_gfx3d_begin", {{ptr_t, sw}, {ptr_t, sc}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "end" && e.args.empty()) {
                    emit_abi_call("f1ux_gfx3d_end", {}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "wireframe" && e.args.size() == 1) {
                    const int64_t sb = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], bl_t, sb, err)) return false;
                    emit_abi_call("f1ux_gfx3d_wireframe", {{bl_t, sb}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "use_shader_default" && e.args.empty()) {
                    emit_abi_call("f1ux_gfx3d_use_shader_default", {}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "use_shader" && e.args.size() == 1) {
                    const int64_t ss = alloc_stack(8, 8);
                    if (!store_obj_ptr(*e.args[0], e.args[0]->inferred_type, ss)) return false;
                    emit_abi_call("f1ux_gfx3d_use_shader_ptr", {{ptr_t, ss}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "ambient" && e.args.size() >= 1) {
                    const int64_t sc = alloc_stack(16, 4), si = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*find_arg(0, "color"), v4_t, sc, err)) return false;
                    if (!store_f32_def(find_arg(1, "intensity"), 0.2f, si)) return false;
                    emit_abi_call("f1ux_gfx3d_ambient", {{v4_t, sc}, {f32_t, si}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "light_dir" && e.args.size() >= 2) {
                    const int64_t sd = alloc_stack(16, 4), sc = alloc_stack(16, 4), si = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*find_arg(0, "dir"), v3_t, sd, err)) return false;
                    if (!emit_store_expr_to_slot(*find_arg(1, "color"), v4_t, sc, err)) return false;
                    if (!store_f32_def(find_arg(2, "intensity"), 1.0f, si)) return false;
                    emit_abi_call("f1ux_gfx3d_light_dir", {{v3_t, sd}, {v4_t, sc}, {f32_t, si}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "light_point" && e.args.size() >= 2) {
                    const int64_t sp = alloc_stack(16, 4), sc = alloc_stack(16, 4), sr = alloc_stack(8, 8), si = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*find_arg(0, "pos"), v3_t, sp, err)) return false;
                    if (!emit_store_expr_to_slot(*find_arg(1, "color"), v4_t, sc, err)) return false;
                    if (!store_f32_def(find_arg(2, "radius"), 10.0f, sr)) return false;
                    if (!store_f32_def(find_arg(3, "intensity"), 1.0f, si)) return false;
                    emit_abi_call("f1ux_gfx3d_light_point", {{v3_t, sp}, {v4_t, sc}, {f32_t, sr}, {f32_t, si}}, false, vd_t, 0);
                    return true;
                }
                if ((e.op == "shader_load" || e.op == "shader_from_source") && e.args.size() == 2) {
                    const int64_t s0 = alloc_stack(8, 8), s1 = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], ptr_t, s1, err)) return false;
                    store_out_ptr(dst, so);
                    const std::string cname = (e.op == "shader_load") ? "f1ux_gfx3d_shader_load_out" : "f1ux_gfx3d_shader_from_source_out";
                    emit_abi_call(cname, {{ptr_t, s0}, {ptr_t, s1}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "mesh_cube") {
                    const int64_t ss = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    if (!store_f32_def(find_arg(0, "size"), 1.0f, ss)) return false;
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_mesh_cube_out", {{f32_t, ss}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "mesh_sphere") {
                    const int64_t sr = alloc_stack(8, 8), sn = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    if (!store_f32_def(find_arg(0, "radius"), 1.0f, sr)) return false;
                    if (Expr* a_r = find_arg(1, "rings")) {
                        if (!emit_store_expr_to_slot(*a_r, i32_t, sn, err)) return false;
                    } else {
                        body_os_ << "    mov dword ptr [rbp - " << sn << "], 24\n";
                    }
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_mesh_sphere_out", {{f32_t, sr}, {i32_t, sn}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "mesh_plane") {
                    const int64_t sw = alloc_stack(8, 8), sd = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    if (!store_f32_def(find_arg(0, "width"), 10.0f, sw)) return false;
                    if (!store_f32_def(find_arg(1, "depth"), 10.0f, sd)) return false;
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_mesh_plane_out", {{f32_t, sw}, {f32_t, sd}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if ((e.op == "load_obj" || e.op == "load_fbx" || e.op == "load_skinned_fbx") && e.args.size() >= 1) {
                    const int64_t sp = alloc_stack(8, 8), sa = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(24, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    if (e.args.size() >= 2) {
                        if (!emit_store_expr_to_slot(*e.args[1], ptr_t, sa, err)) return false;
                    } else {
                        body_os_ << "    mov qword ptr [rbp - " << sa << "], 0\n";
                    }
                    store_out_ptr(dst, so);
                    const std::string cname = (e.op == "load_obj") ? "f1ux_gfx3d_load_obj_out"
                                            : (e.op == "load_fbx") ? "f1ux_gfx3d_load_fbx_out"
                                            : "f1ux_gfx3d_load_skinned_fbx_out";
                    emit_abi_call(cname, {{ptr_t, sp}, {ptr_t, sa}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "mesh_create" && e.args.size() == 4) {
                    const F1uxType sl_t = F1uxType::make_slice(F1uxType::make(TypeKind::Void));
                    const int64_t s0 = alloc_stack(16, 8), s1 = alloc_stack(16, 8), s2 = alloc_stack(16, 8), s3 = alloc_stack(16, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], sl_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], sl_t, s1, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], sl_t, s2, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[3], sl_t, s3, err)) return false;
                    const int64_t so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_mesh_create_out",
                                  {{ptr_t, s0}, {i64_t, s0 - 8}, {ptr_t, s1}, {i64_t, s1 - 8},
                                   {ptr_t, s2}, {i64_t, s2 - 8}, {ptr_t, s3}, {i64_t, s3 - 8}, {ptr_t, so}},
                                  false, vd_t, 0);
                    return true;
                }
                if (e.op == "load_texture" && e.args.size() == 1) {
                    const int64_t sp = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_load_texture_out", {{ptr_t, sp}, {ptr_t, so}}, false, vd_t, 0);
                    return true;
                }
                if ((e.op == "draw_mesh" || e.op == "draw_skinned_mesh") && e.args.size() >= 1) {
                    const int64_t sm = alloc_stack(8, 8), sp = alloc_stack(16, 4), sr = alloc_stack(16, 4), ss = alloc_stack(16, 4), sc = alloc_stack(16, 4);
                    if (!store_obj_ptr(*e.args[0], e.args[0]->inferred_type, sm)) return false;
                    if (!store_v3_def(find_arg(1, "pos"),   0, 0, 0, sp)) return false;
                    if (!store_v3_def(find_arg(2, "rot"),   0, 0, 0, sr)) return false;
                    if (!store_v3_def(find_arg(3, "scale"), 1, 1, 1, ss)) return false;
                    if (!store_v4_white(find_arg(4, "color"), sc)) return false;
                    const char* cname = (e.op == "draw_skinned_mesh") ? "f1ux_gfx3d_draw_skinned_mesh_ptr" : "f1ux_gfx3d_draw_mesh_ptr";
                    emit_abi_call(cname, {{ptr_t, sm}, {v3_t, sp}, {v3_t, sr}, {v3_t, ss}, {v4_t, sc}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "draw_mesh_tex" && e.args.size() >= 2) {
                    const int64_t sm = alloc_stack(8, 8), st = alloc_stack(8, 8), sp = alloc_stack(16, 4), sr = alloc_stack(16, 4), ss = alloc_stack(16, 4), sc = alloc_stack(16, 4);
                    if (!store_obj_ptr(*e.args[0], e.args[0]->inferred_type, sm)) return false;
                    if (!store_obj_ptr(*e.args[1], e.args[1]->inferred_type, st)) return false;
                    if (!store_v3_def(find_arg(2, "pos"),   0, 0, 0, sp)) return false;
                    if (!store_v3_def(find_arg(3, "rot"),   0, 0, 0, sr)) return false;
                    if (!store_v3_def(find_arg(4, "scale"), 1, 1, 1, ss)) return false;
                    if (!store_v4_white(find_arg(5, "tint"), sc)) return false;
                    emit_abi_call("f1ux_gfx3d_draw_mesh_tex_ptr", {{ptr_t, sm}, {ptr_t, st}, {v3_t, sp}, {v3_t, sr}, {v3_t, ss}, {v4_t, sc}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "draw_mesh_mat" && e.args.size() >= 2) {
                    const int64_t sm = alloc_stack(8, 8), sf = alloc_stack(8, 8), sc = alloc_stack(16, 4);
                    if (!store_obj_ptr(*e.args[0], e.args[0]->inferred_type, sm)) return false;
                    if (!store_obj_ptr(*e.args[1], F1uxType::make(TypeKind::Mat4), sf)) return false;
                    if (!store_v4_white(find_arg(2, "color"), sc)) return false;
                    emit_abi_call("f1ux_gfx3d_draw_mesh_mat_ptr", {{ptr_t, sm}, {ptr_t, sf}, {v4_t, sc}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "draw_line_3d" && e.args.size() >= 2) {
                    const int64_t s1 = alloc_stack(16, 4), s2 = alloc_stack(16, 4), sc = alloc_stack(16, 4);
                    if (!emit_store_expr_to_slot(*find_arg(0, "p1"), v3_t, s1, err)) return false;
                    if (!emit_store_expr_to_slot(*find_arg(1, "p2"), v3_t, s2, err)) return false;
                    if (!store_v4_white(find_arg(2, "color"), sc)) return false;
                    emit_abi_call("f1ux_gfx3d_draw_line_3d", {{v3_t, s1}, {v3_t, s2}, {v4_t, sc}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "draw_grid") {
                    const int64_t sn = alloc_stack(8, 8), ss = alloc_stack(8, 8);
                    if (Expr* a_n = find_arg(0, "slices")) {
                        if (!emit_store_expr_to_slot(*a_n, i32_t, sn, err)) return false;
                    } else {
                        body_os_ << "    mov dword ptr [rbp - " << sn << "], 10\n";
                    }
                    if (!store_f32_def(find_arg(1, "spacing"), 1.0f, ss)) return false;
                    emit_abi_call("f1ux_gfx3d_draw_grid", {{i32_t, sn}, {f32_t, ss}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "screen_to_ray" && e.args.size() == 3) {
                    const F1uxType v2_t = F1uxType::make(TypeKind::Vec2);
                    const int64_t sw = alloc_stack(8, 8), sc = alloc_stack(8, 8),
                                  sp = alloc_stack(8, 4), so = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sw, err)) return false;
                    if (!store_obj_ptr(*e.args[1], e.args[1]->inferred_type, sc)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], v2_t, sp, err)) return false;
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(24, 8);
                    store_out_ptr(dst, so);
                    emit_abi_call("f1ux_gfx3d_screen_to_ray_out", {{ptr_t, sw}, {ptr_t, sc}, {v2_t, sp}, {ptr_t, so}}, false, vd_t, 0);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n";
                    return true;
                }
            }
            if (ns == "audio") {
                const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                const F1uxType bl_t  = F1uxType::make(TypeKind::Bool);
                const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
                if (e.op == "init" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_init", {}, false, bl_t, 0);
                    return true;
                }
                if (e.op == "shutdown" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_shutdown", {}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "set_master_volume" && e.args.size() == 1) {
                    const int64_t sv = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, sv, err)) return false;
                    emit_abi_call("f1ux_audio_set_master_volume", {{f32_t, sv}}, false, vd_t, 0);
                    return true;
                }
                if ((e.op == "load_sound" || e.op == "load_music") && e.args.size() == 1) {
                    const int64_t sp = alloc_stack(8, 8), so = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(8, 8);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n    mov qword ptr [rbp - " << so << "], rax\n";
                    const char* fn = (e.op == "load_sound") ? "f1ux_audio_load_sound_out" : "f1ux_audio_load_music_out";
                    emit_abi_call(fn, {{ptr_t, sp}, {ptr_t, so}}, false, vd_t, 0);
                    body_os_ << "    lea rax, [rbp - " << dst << "]\n";
                    return true;
                }
            }
            if (ns == "input") {
                const F1uxType i32_t = F1uxType::make(TypeKind::I32);
                const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                const F1uxType bl_t  = F1uxType::make(TypeKind::Bool);
                const F1uxType v2_t  = F1uxType::make(TypeKind::Vec2);
                if (e.op == "gamepad_connected" && e.args.size() <= 1) {
                    const int64_t sp = alloc_stack(8, 8);
                    if (!e.args.empty()) {
                        if (!emit_store_expr_to_slot(*e.args[0], i32_t, sp, err)) return false;
                    } else {
                        body_os_ << "    mov dword ptr [rbp - " << sp << "], 0\n";
                    }
                    emit_abi_call("f1ux_gamepad_connected", {{i32_t, sp}}, false, bl_t, 0);
                    return true;
                }
                if ((e.op == "gamepad_button" || e.op == "gamepad_axis") && e.args.size() == 2) {
                    const int64_t sp = alloc_stack(8, 8), sb = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i32_t, sp, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i32_t, sb, err)) return false;
                    const char* cname = (e.op == "gamepad_button") ? "f1ux_gamepad_button" : "f1ux_gamepad_axis";
                    emit_abi_call(cname, {{i32_t, sp}, {i32_t, sb}}, false, (e.op == "gamepad_button") ? bl_t : f32_t, 0);
                    return true;
                }
                if ((e.op == "key_down" || e.op == "key_pressed" || e.op == "mouse_down" || e.op == "mouse_pressed") &&
                    e.args.size() == 1) {
                    const int64_t s = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i32_t, s, err)) return false;
                    const std::string cname = (e.op == "key_down") ? "f1ux_key_down"
                                            : (e.op == "key_pressed") ? "f1ux_key_pressed"
                                            : (e.op == "mouse_down") ? "f1ux_mouse_button_down"
                                            : "f1ux_mouse_button_pressed";
                    emit_abi_call(cname, {{i32_t, s}}, false, bl_t, 0);
                    return true;
                }
                if (e.op == "mouse_pos" || e.op == "mouse_delta") {
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(8, 4);
                    emit_abi_call(e.op == "mouse_pos" ? "f1ux_mouse_pos" : "f1ux_mouse_delta", {}, false, v2_t, dst);
                    return true;
                }
                if (e.op == "mouse_wheel") {
                    emit_abi_call("f1ux_mouse_wheel", {}, false, F1uxType::make(TypeKind::F32), 0);
                    return true;
                }
            }
            if (ns == "thread") {
                e.str_val = (e.op.rfind("mutex_", 0) == 0) ? ("f1ux_" + e.op) : ("f1ux_thread_" + e.op);
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "io") {
                if (e.op == "read_file") {
                    e.str_val = "f1ux_read_entire_file";
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "file_exists") {
                    e.str_val = "f1ux_file_exists";
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "mmap_open" || e.op == "mmap_close" || e.op == "mmap_data" || e.op == "mmap_size") {
                    e.str_val = "f1ux_" + e.op;
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "mkdir" || e.op == "is_dir" || e.op == "remove" ||
                    e.op == "remove_tree" || e.op == "remove_tree_in" ||
                    e.op == "copy_file" || e.op == "list_dir" || e.op == "sha256" || e.op == "sha256_str") {
                    e.str_val = "f1ux_io_" + e.op;
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "last_error") {
                    e.str_val = "f1ux_last_error";
                    return emit_call(e, agg_dest_off, err);
                }
                if (e.op == "has_next" && e.args.empty()) {
                    emit_abi_call("f1ux_io_has_next", {}, false, F1uxType::make(TypeKind::Bool), 0);
                    return true;
                }
                if ((e.op == "input" || e.op == "input_word" || e.op == "input_i32" ||
                     e.op == "input_i64" || e.op == "input_f32" || e.op == "input_f64") &&
                    e.args.size() <= 1) {
                    const int64_t sp = alloc_stack(8, 8);
                    if (e.args.empty()) {
                        body_os_ << "    mov qword ptr [rbp - " << sp << "], 0\n";
                    } else {
                        if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    }
                    const std::string cname = "f1ux_io_" + e.op;
                    if (e.op == "input" || e.op == "input_word") {
                        const F1uxType str_t = F1uxType::make(TypeKind::Str);
                        const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                        emit_abi_call(cname, {{ptr_t, sp}}, false, str_t, dst);
                    } else if (e.op == "input_i32") {
                        emit_abi_call(cname, {{ptr_t, sp}}, false, F1uxType::make(TypeKind::I32), 0);
                    } else if (e.op == "input_i64") {
                        emit_abi_call(cname, {{ptr_t, sp}}, false, F1uxType::make(TypeKind::I64), 0);
                    } else if (e.op == "input_f32") {
                        emit_abi_call(cname, {{ptr_t, sp}}, false, F1uxType::make(TypeKind::F32), 0);
                    } else {
                        emit_abi_call(cname, {{ptr_t, sp}}, false, F1uxType::make(TypeKind::F64), 0);
                    }
                    return true;
                }
                if (e.op == "write_file" && e.args.size() == 2) {
                    const F1uxType sl_t = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                    const int64_t sp = alloc_stack(8, 8);
                    const int64_t ss = alloc_stack(16, 8);
                    const int64_t sd = alloc_stack(8, 8);
                    const int64_t sl = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], sl_t, ss, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << sd << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << sl << "], rax\n";
                    emit_abi_call("f1ux_write_entire_file",
                                  {{ptr_t, sp}, {ptr_t, sd}, {i64_t, sl}},
                                  false, F1uxType::make(TypeKind::Bool), 0);
                    return true;
                }
            }
            if (ns == "net") {
                if ((e.op == "send" || e.op == "recv") && e.args.size() == 2) {
                    const F1uxType sl_t = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                    const int64_t s0 = alloc_stack(8, 8);
                    const int64_t ss = alloc_stack(16, 8);
                    const int64_t sd = alloc_stack(8, 8);
                    const int64_t sl = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], i64_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], sl_t, ss, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << sd << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << sl << "], rax\n";
                    emit_abi_call(e.op == "send" ? "f1ux_net_send" : "f1ux_net_recv",
                                  {{i64_t, s0}, {ptr_t, sd}, {i64_t, sl}},
                                  false, F1uxType::make(TypeKind::I32), 0);
                    return true;
                }
                if (e.op == "last_error") {
                    e.str_val = "f1ux_last_error";
                    return emit_call(e, agg_dest_off, err);
                }
                e.str_val = "f1ux_net_" + e.op;
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "archive") {
                e.str_val = (e.op == "last_error") ? "f1ux_last_error" : ("f1ux_archive_" + e.op);
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "json") {
                e.str_val = (e.op == "last_error") ? "f1ux_last_error" : ("f1ux_json_" + e.op);
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "mem" && e.op == "list" && !e.args.empty()) {
                const int64_t sa   = alloc_stack(8, 8);
                const int64_t ssz  = alloc_stack(8, 8);
                const int64_t sal  = alloc_stack(8, 8);
                const int64_t scap = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sa, err)) return false;
                const int64_t esz = std::max<int64_t>(1, e.target_type.size_bytes());
                const int64_t eal = std::max<int64_t>(1, e.target_type.align_bytes());
                body_os_ << "    mov qword ptr [rbp - " << ssz << "], " << esz << "\n";
                body_os_ << "    mov qword ptr [rbp - " << sal << "], " << eal << "\n";
                if (e.args.size() >= 2) {
                    if (!emit_store_expr_to_slot(*e.args[1], i64_t, scap, err)) return false;
                } else {
                    body_os_ << "    mov qword ptr [rbp - " << scap << "], 16\n";
                }
                emit_abi_call("f1ux_list_create",
                              {{ptr_t, sa}, {i64_t, ssz}, {i64_t, sal}, {i64_t, scap}},
                              false, ptr_t, 0);
                return true;
            }
            if (ns == "strings") {
                e.str_val = (e.op == "concat") ? "f1ux_strings_concat" : ("f1ux_str_" + e.op);
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "os") {
                e.str_val = "f1ux_os_" + e.op;
                return emit_call(e, agg_dest_off, err);
            }
            if (ns == "mem" && e.op == "arena_create" && e.args.size() == 1) {
                const int64_t s = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[0], i64_t, s, err)) return false;
                emit_abi_call("f1ux_arena_create", {{i64_t, s}}, false, ptr_t, 0);
                return true;
            }
            if (ns == "ml") {
                if (e.op == "null_tensor" && e.args.empty()) {
                    body_os_ << "    xor eax, eax\n";
                    return true;
                }
                if (e.op == "has_cuda" && e.args.empty()) {
                    emit_abi_call("f1ux_ml_has_cuda", {}, false, F1uxType::make(TypeKind::Bool), 0);
                    return true;
                }
                if (e.op == "has_rocm" && e.args.empty()) {
                    emit_abi_call("f1ux_ml_has_rocm", {}, false, F1uxType::make(TypeKind::Bool), 0);
                    return true;
                }
                if (e.op == "set_device" && e.args.size() == 1) {
                    const int64_t sp = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sp, err)) return false;
                    emit_abi_call("f1ux_ml_set_device", {{ptr_t, sp}}, false, F1uxType::make(TypeKind::Bool), 0);
                    return true;
                }
                if (e.op == "device" && e.args.empty()) {
                    const F1uxType str_t = F1uxType::make(TypeKind::Str);
                    const int64_t dst = (agg_dest_off != 0) ? agg_dest_off : alloc_stack(16, 8);
                    emit_abi_call("f1ux_ml_device", {}, false, str_t, dst);
                    return true;
                }
                if ((e.op == "dequant_q8_0" || e.op == "dequant_q4_k" || e.op == "dequant_q6_k") && e.args.size() == 3) {
                    const F1uxType sl_t  = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                    const F1uxType tns_t = F1uxType::make_tensor({});
                    const int64_t ss = alloc_stack(16, 8);
                    const int64_t sd = alloc_stack(8, 8);
                    const int64_t sl = alloc_stack(8, 8);
                    const int64_t sr = alloc_stack(8, 8);
                    const int64_t sc = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], sl_t, ss, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i64_t, sr, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], i64_t, sc, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << sd << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << sl << "], rax\n";
                    const char* fn_name = (e.op == "dequant_q8_0") ? "f1ux_dequant_q8_0"
                                        : (e.op == "dequant_q4_k") ? "f1ux_dequant_q4_k"
                                        : "f1ux_dequant_q6_k";
                    emit_abi_call(fn_name,
                                  {{ptr_t, sd}, {i64_t, sl}, {i64_t, sr}, {i64_t, sc}},
                                  false, tns_t, 0);
                    return true;
                }
                if ((e.op == "matmul_q8_0" || e.op == "matmul_q4_k" || e.op == "matmul_q6_k") && e.args.size() == 3) {
                    const F1uxType sl_t  = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                    const F1uxType tns_t = F1uxType::make_tensor({});
                    const int64_t sa = alloc_stack(8, 8);
                    const int64_t ss = alloc_stack(16, 8);
                    const int64_t sd = alloc_stack(8, 8);
                    const int64_t sl = alloc_stack(8, 8);
                    const int64_t so = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], tns_t, sa, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], sl_t, ss, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], i64_t, so, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << sd << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << sl << "], rax\n";
                    const char* fn_name = (e.op == "matmul_q8_0") ? "f1ux_matmul_q8_0"
                                        : (e.op == "matmul_q4_k") ? "f1ux_matmul_q4_k"
                                        : "f1ux_matmul_q6_k";
                    emit_abi_call(fn_name,
                                  {{tns_t, sa}, {ptr_t, sd}, {i64_t, sl}, {i64_t, so}},
                                  false, tns_t, 0);
                    return true;
                }
                if ((e.op == "matmul_q8_0_into" || e.op == "matmul_q4_k_into" || e.op == "matmul_q6_k_into") && e.args.size() == 4) {
                    const F1uxType sl_t  = F1uxType::make_slice(F1uxType::make(TypeKind::U8));
                    const F1uxType tns_t = F1uxType::make_tensor({});
                    const int64_t sa = alloc_stack(8, 8);
                    const int64_t ss = alloc_stack(16, 8);
                    const int64_t sd = alloc_stack(8, 8);
                    const int64_t sl = alloc_stack(8, 8);
                    const int64_t so = alloc_stack(8, 8);
                    const int64_t sout = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], tns_t, sa, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], sl_t, ss, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], i64_t, so, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[3], tns_t, sout, err)) return false;
                    body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << sd << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << sl << "], rax\n";
                    const char* fn_name = (e.op == "matmul_q8_0_into") ? "f1ux_matmul_q8_0_into"
                                        : (e.op == "matmul_q4_k_into") ? "f1ux_matmul_q4_k_into"
                                        : "f1ux_matmul_q6_k_into";
                    emit_abi_call(fn_name,
                                  {{tns_t, sa}, {ptr_t, sd}, {i64_t, sl}, {i64_t, so}, {tns_t, sout}},
                                  false, F1uxType::make(TypeKind::Void), 0);
                    return true;
                }
                if ((e.op == "embedding_backward_batch" || e.op == "cross_entropy_loss" ||
                     e.op == "cross_entropy_loss_backward" || e.op == "sgd_step" ||
                     e.op == "adamw_step" || e.op == "clip_grad_norm" ||
                     e.op == "save_safetensors")) {
                    auto unpack_seq = [&](Expr& arg, const F1uxType& elem_t, int64_t p_slot, int64_t l_slot) -> bool {
                        const F1uxType at = arg.inferred_type;
                        if (at.kind == TypeKind::Array) {
                            const int64_t n = (arg.kind == Expr::Kind::ArrayLit)
                                ? static_cast<int64_t>(arg.args.size())
                                : at.array_len;
                            if (n <= 0) {
                                body_os_ << "    mov qword ptr [rbp - " << p_slot << "], 0\n";
                                body_os_ << "    mov qword ptr [rbp - " << l_slot << "], 0\n";
                                return true;
                            }
                            if (arg.kind == Expr::Kind::ArrayLit) {
                                const int64_t esz = elem_t.size_bytes();
                                const int64_t buf = alloc_stack(std::max<int64_t>(8, n * esz), 16);
                                for (int64_t i = 0; i < n; ++i) {
                                    if (!emit_store_expr_to_slot(*arg.args[static_cast<size_t>(i)], elem_t, buf - i * esz, err)) {
                                        return false;
                                    }
                                }
                                body_os_ << "    lea rax, [rbp - " << buf << "]\n";
                            } else {
                                if (!emit_lvalue_addr(arg, err)) return false;
                            }
                            body_os_ << "    mov qword ptr [rbp - " << p_slot << "], rax\n";
                            body_os_ << "    mov qword ptr [rbp - " << l_slot << "], " << n << "\n";
                            return true;
                        }
                        if (at.kind == TypeKind::Slice) {
                            const int64_t ss = alloc_stack(16, 8);
                            if (!emit_store_expr_to_slot(arg, at, ss, err)) return false;
                            body_os_ << "    mov rax, qword ptr [rbp - " << ss << "]\n    mov qword ptr [rbp - " << p_slot << "], rax\n";
                            body_os_ << "    mov rax, qword ptr [rbp - " << (ss - 8) << "]\n    mov qword ptr [rbp - " << l_slot << "], rax\n";
                            return true;
                        }
                        if (at.kind == TypeKind::List) {
                            if (!emit_expr(arg, 0, err)) return false;
                            body_os_ << "    mov rcx, qword ptr [rax]\n    mov qword ptr [rbp - " << p_slot << "], rcx\n";
                            body_os_ << "    mov rcx, qword ptr [rax + 8]\n    mov qword ptr [rbp - " << l_slot << "], rcx\n";
                            return true;
                        }
                        err = "Expected array, slice, or list in ml." + e.op;
                        return false;
                    };

                    const F1uxType tns_t = F1uxType::make_tensor({});
                    const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                    const F1uxType str_t = F1uxType::make(TypeKind::Str);

                    if (e.op == "cross_entropy_loss" && e.args.size() == 2) {
                        const int64_t sl = alloc_stack(8, 8);
                        const int64_t sp = alloc_stack(8, 8);
                        const int64_t sn = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[0], tns_t, sl, err)) return false;
                        if (!unpack_seq(*e.args[1], i64_t, sp, sn)) return false;
                        emit_abi_call("f1ux_cross_entropy_loss", {{tns_t, sl}, {ptr_t, sp}, {i64_t, sn}}, false, f32_t, 0);
                        return true;
                    }
                    if (e.op == "cross_entropy_loss_backward" && e.args.size() == 3) {
                        const int64_t sl = alloc_stack(8, 8);
                        const int64_t sp = alloc_stack(8, 8);
                        const int64_t sn = alloc_stack(8, 8);
                        const int64_t sd = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[0], tns_t, sl, err)) return false;
                        if (!unpack_seq(*e.args[1], i64_t, sp, sn)) return false;
                        if (!emit_store_expr_to_slot(*e.args[2], tns_t, sd, err)) return false;
                        emit_abi_call("f1ux_cross_entropy_loss_backward", {{tns_t, sl}, {ptr_t, sp}, {i64_t, sn}, {tns_t, sd}}, false, F1uxType::make(TypeKind::Void), 0);
                        return true;
                    }
                    if (e.op == "embedding_backward_batch" && e.args.size() == 3) {
                        const int64_t sd = alloc_stack(8, 8);
                        const int64_t sp = alloc_stack(8, 8);
                        const int64_t sn = alloc_stack(8, 8);
                        const int64_t st = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[0], tns_t, sd, err)) return false;
                        if (!unpack_seq(*e.args[1], i64_t, sp, sn)) return false;
                        if (!emit_store_expr_to_slot(*e.args[2], tns_t, st, err)) return false;
                        emit_abi_call("f1ux_embedding_backward_batch", {{tns_t, sd}, {ptr_t, sp}, {i64_t, sn}, {tns_t, st}}, false, F1uxType::make(TypeKind::Void), 0);
                        return true;
                    }
                    if ((e.op == "sgd_step" || e.op == "adamw_step") && e.args.size() == 2) {
                        const int64_t so = alloc_stack(8, 8);
                        const int64_t sp = alloc_stack(8, 8);
                        const int64_t sn = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[0], ptr_t, so, err)) return false;
                        if (!unpack_seq(*e.args[1], tns_t, sp, sn)) return false;
                        emit_abi_call(e.op == "sgd_step" ? "f1ux_sgd_step" : "f1ux_adamw_step",
                                      {{ptr_t, so}, {ptr_t, sp}, {i64_t, sn}}, false, F1uxType::make(TypeKind::Void), 0);
                        return true;
                    }
                    if (e.op == "clip_grad_norm" && e.args.size() == 2) {
                        const int64_t sp = alloc_stack(8, 8);
                        const int64_t sn = alloc_stack(8, 8);
                        const int64_t sm = alloc_stack(8, 8);
                        if (!unpack_seq(*e.args[0], tns_t, sp, sn)) return false;
                        if (!emit_store_expr_to_slot(*e.args[1], f32_t, sm, err)) return false;
                        emit_abi_call("f1ux_clip_grad_norm", {{ptr_t, sp}, {i64_t, sn}, {f32_t, sm}}, false, f32_t, 0);
                        return true;
                    }
                    if (e.op == "save_safetensors" && e.args.size() == 3) {
                        const int64_t spath = alloc_stack(8, 8);
                        const int64_t snames = alloc_stack(8, 8);
                        const int64_t sn1 = alloc_stack(8, 8);
                        const int64_t stns = alloc_stack(8, 8);
                        const int64_t sn2 = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[0], ptr_t, spath, err)) return false;
                        if (!unpack_seq(*e.args[1], str_t, snames, sn1)) return false;
                        if (!unpack_seq(*e.args[2], tns_t, stns, sn2)) return false;
                        emit_abi_call("f1ux_save_safetensors",
                                      {{ptr_t, spath}, {ptr_t, snames}, {ptr_t, stns}, {i64_t, sn2}},
                                      false, F1uxType::make(TypeKind::Bool), 0);
                        return true;
                    }
                }
                if (e.op == "add" || e.op == "mul" || e.op == "scale" || e.op == "transpose" ||
                    e.op == "silu" || e.op == "gelu" || e.op == "rms_norm" || e.op == "softmax" ||
                    e.op == "rope" || e.op == "rope_neox" || e.op == "embedding" || e.op == "argmax" ||
                    e.op == "load_safetensors" || e.op == "kv_cache_update" ||
                    e.op == "attention_step" || e.op == "tokenizer_load" ||
                    e.op == "tokenizer_encode" || e.op == "tokenizer_decode" ||
                    e.op == "reshape_2d" || e.op == "seed" || e.op == "grad" || e.op == "zero_grad" ||
                    e.op == "matmul_backward" || e.op == "add_backward" || e.op == "bias_add_backward" ||
                    e.op == "relu_backward" || e.op == "gelu_backward" || e.op == "silu_backward" ||
                    e.op == "softmax_backward" || e.op == "rmsnorm_backward" || e.op == "embedding_backward" ||
                    e.op == "mse_loss" || e.op == "mse_loss_backward" ||
                    e.op == "sgd_create" || e.op == "sgd_set_lr" || e.op == "sgd_destroy" ||
                    e.op == "adamw_create" || e.op == "adamw_set_lr" || e.op == "adamw_destroy" ||
                    e.op == "cosine_annealing_lr" || e.op == "xavier_uniform" || e.op == "kaiming_normal" ||
                    e.op == "load_safetensors_into" ||
                    e.op == "rms_norm_into" || e.op == "silu_inplace" || e.op == "silu_mul_into" ||
                    e.op == "add_inplace" || e.op == "mul_inplace" ||
                    e.op == "rope_inplace" || e.op == "rope_neox_inplace" ||
                    e.op == "softmax_inplace" || e.op == "attention_step_into" ||
                    e.op == "gpu_sync" || e.op == "to_cpu" ||
                    e.op == "is_contiguous" || e.op == "tensor_slice" ||
                    e.op == "tensor_transpose" || e.op == "tensor_reshape") {
                    if (e.op == "add") e.str_val = "f1ux_tensor_add_new";
                    else if (e.op == "mul") e.str_val = "f1ux_tensor_mul_new";
                    else if (e.op == "scale") e.str_val = "f1ux_tensor_scale_new";
                    else if (e.op == "transpose") e.str_val = "f1ux_tensor_transpose_new";
                    else if (e.op == "silu") e.str_val = "f1ux_silu_new";
                    else if (e.op == "gelu") e.str_val = "f1ux_gelu_new";
                    else if (e.op == "rms_norm") e.str_val = "f1ux_rms_norm_new";
                    else if (e.op == "softmax") e.str_val = "f1ux_softmax_rows_new";
                    else if (e.op == "rope") e.str_val = "f1ux_rope_new";
                    else if (e.op == "rope_neox") e.str_val = "f1ux_rope_neox_new";
                    else if (e.op == "embedding") e.str_val = "f1ux_embedding_new";
                    else if (e.op == "argmax") e.str_val = "f1ux_tensor_argmax";
                    else if (e.op == "reshape_2d") e.str_val = "f1ux_tensor_reshape_2d";
                    else if (e.op == "load_safetensors") e.str_val = "f1ux_load_safetensors";
                    else if (e.op == "kv_cache_update") e.str_val = "f1ux_kv_cache_update";
                    else if (e.op == "attention_step") e.str_val = "f1ux_attention_step";
                    else if (e.op == "tokenizer_load") e.str_val = "f1ux_tokenizer_load";
                    else if (e.op == "tokenizer_encode") e.str_val = "f1ux_tokenizer_encode";
                    else if (e.op == "tokenizer_decode") e.str_val = "f1ux_tokenizer_decode";
                    else if (e.op == "seed") e.str_val = "f1ux_ml_seed";
                    else if (e.op == "grad") e.str_val = "f1ux_tensor_grad";
                    else if (e.op == "zero_grad") e.str_val = "f1ux_tensor_zero_grad";
                    else if (e.op == "matmul_backward") e.str_val = "f1ux_matmul_backward";
                    else if (e.op == "add_backward") e.str_val = "f1ux_add_backward";
                    else if (e.op == "bias_add_backward") e.str_val = "f1ux_bias_add_backward";
                    else if (e.op == "relu_backward") e.str_val = "f1ux_relu_backward";
                    else if (e.op == "gelu_backward") e.str_val = "f1ux_gelu_backward";
                    else if (e.op == "silu_backward") e.str_val = "f1ux_silu_backward";
                    else if (e.op == "softmax_backward") e.str_val = "f1ux_softmax_backward";
                    else if (e.op == "rmsnorm_backward") e.str_val = "f1ux_rmsnorm_backward";
                    else if (e.op == "embedding_backward") e.str_val = "f1ux_embedding_backward";
                    else if (e.op == "mse_loss") e.str_val = "f1ux_mse_loss";
                    else if (e.op == "mse_loss_backward") e.str_val = "f1ux_mse_loss_backward";
                    else if (e.op == "sgd_create") e.str_val = "f1ux_sgd_create";
                    else if (e.op == "sgd_set_lr") e.str_val = "f1ux_sgd_set_lr";
                    else if (e.op == "sgd_destroy") e.str_val = "f1ux_sgd_destroy";
                    else if (e.op == "adamw_create") e.str_val = "f1ux_adamw_create";
                    else if (e.op == "adamw_set_lr") e.str_val = "f1ux_adamw_set_lr";
                    else if (e.op == "adamw_destroy") e.str_val = "f1ux_adamw_destroy";
                    else if (e.op == "cosine_annealing_lr") e.str_val = "f1ux_cosine_annealing_lr";
                    else if (e.op == "xavier_uniform") e.str_val = "f1ux_xavier_uniform";
                    else if (e.op == "kaiming_normal") e.str_val = "f1ux_kaiming_normal";
                    else if (e.op == "rms_norm_into") e.str_val = "f1ux_rms_norm_into";
                    else if (e.op == "silu_inplace") e.str_val = "f1ux_silu_inplace";
                    else if (e.op == "silu_mul_into") e.str_val = "f1ux_silu_mul_into";
                    else if (e.op == "add_inplace") e.str_val = "f1ux_tensor_add_inplace";
                    else if (e.op == "mul_inplace") e.str_val = "f1ux_tensor_mul_inplace";
                    else if (e.op == "rope_inplace") e.str_val = "f1ux_rope_inplace";
                    else if (e.op == "rope_neox_inplace") e.str_val = "f1ux_rope_neox_inplace";
                    else if (e.op == "softmax_inplace") e.str_val = "f1ux_softmax_rows_inplace";
                    else if (e.op == "attention_step_into") e.str_val = "f1ux_attention_step_into";
                    else if (e.op == "gpu_sync") e.str_val = "f1ux_ml_gpu_sync";
                    else if (e.op == "to_cpu") e.str_val = "f1ux_ml_to_cpu";
                    else if (e.op == "is_contiguous") e.str_val = "f1ux_tensor_is_contiguous";
                    else if (e.op == "tensor_slice") e.str_val = "f1ux_tensor_slice";
                    else if (e.op == "tensor_transpose") e.str_val = "f1ux_tensor_transpose_view";
                    else if (e.op == "tensor_reshape") e.str_val = "f1ux_tensor_reshape_view";
                    else e.str_val = "f1ux_load_safetensors_into";
                    return emit_call(e, agg_dest_off, err);
                }
            }
            if (ns == "ml" && (e.op == "zeros" || e.op == "randn") && !e.args.empty() &&
                e.args[0]->kind == Expr::Kind::ArrayLit) {
                auto& dims = e.args[0]->args;
                const F1uxType tns = F1uxType::make_tensor({});
                if (dims.size() == 1 && e.op == "zeros") {
                    const int64_t s0 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*dims[0], i64_t, s0, err)) return false;
                    emit_abi_call("f1ux_tensor_create_1d", {{i64_t, s0}}, false, tns, 0);
                    return true;
                }
                if (dims.size() == 2) {
                    const int64_t s0 = alloc_stack(8, 8);
                    const int64_t s1 = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*dims[0], i64_t, s0, err)) return false;
                    if (!emit_store_expr_to_slot(*dims[1], i64_t, s1, err)) return false;
                    emit_abi_call(e.op == "zeros" ? "f1ux_zeros_2d" : "f1ux_randn_2d",
                                  {{i64_t, s0}, {i64_t, s1}}, false, tns, 0);
                    return true;
                }
            }
        }

        if (e.lhs->inferred_type.kind == TypeKind::List) {
            const F1uxType elem_t = e.lhs->inferred_type.elem_type
                                        ? *e.lhs->inferred_type.elem_type
                                        : F1uxType::make(TypeKind::I64);
            if (e.op == "push" && e.args.size() == 1) {
                const int64_t slist    = alloc_stack(8, 8);
                const int64_t val_slot = alloc_stack(std::max<int64_t>(8, elem_t.size_bytes()), elem_t.align_bytes());
                const int64_t sptr     = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.lhs, ptr_t, slist, err)) return false;
                if (!emit_store_expr_to_slot(*e.args[0], elem_t, val_slot, err)) return false;
                body_os_ << "    lea rax, [rbp - " << val_slot << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << sptr << "], rax\n";
                emit_abi_call("f1ux_list_push", {{ptr_t, slist}, {ptr_t, sptr}},
                              false, F1uxType::make(TypeKind::Void), 0);
                return true;
            }
            if (e.op == "pop" && e.args.empty()) {
                const int64_t slist    = alloc_stack(8, 8);
                const int64_t out_slot = alloc_stack(std::max<int64_t>(8, elem_t.size_bytes()), elem_t.align_bytes());
                const int64_t sout_ptr = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.lhs, ptr_t, slist, err)) return false;
                body_os_ << "    lea rax, [rbp - " << out_slot << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << sout_ptr << "], rax\n";
                emit_abi_call("f1ux_list_pop", {{ptr_t, slist}, {ptr_t, sout_ptr}},
                              false, F1uxType::make(TypeKind::Bool), 0);
                body_os_ << "    lea rax, [rbp - " << out_slot << "]\n";
                emit_load_from_addr_rax(elem_t, agg_dest_off);
                return true;
            }
            if (e.op == "len" && e.args.empty()) {
                if (!emit_expr(*e.lhs, 0, err)) return false;
                body_os_ << "    mov rax, qword ptr [rax + 8]\n";
                return true;
            }
            if (e.op == "clear" && e.args.empty()) {
                const int64_t slist = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.lhs, ptr_t, slist, err)) return false;
                emit_abi_call("f1ux_list_clear", {{ptr_t, slist}},
                              false, F1uxType::make(TypeKind::Void), 0);
                return true;
            }
        }
        if (e.op == "list" && e.args.size() <= 1) {
            const int64_t sa   = alloc_stack(8, 8);
            const int64_t ssz  = alloc_stack(8, 8);
            const int64_t sal  = alloc_stack(8, 8);
            const int64_t scap = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, ptr_t, sa, err)) return false;
            const int64_t esz = std::max<int64_t>(1, e.target_type.size_bytes());
            const int64_t eal = std::max<int64_t>(1, e.target_type.align_bytes());
            body_os_ << "    mov qword ptr [rbp - " << ssz << "], " << esz << "\n";
            body_os_ << "    mov qword ptr [rbp - " << sal << "], " << eal << "\n";
            if (!e.args.empty()) {
                if (!emit_store_expr_to_slot(*e.args[0], i64_t, scap, err)) return false;
            } else {
                body_os_ << "    mov qword ptr [rbp - " << scap << "], 16\n";
            }
            emit_abi_call("f1ux_list_create",
                          {{ptr_t, sa}, {i64_t, ssz}, {i64_t, sal}, {i64_t, scap}},
                          false, ptr_t, 0);
            return true;
        }
        if (e.op == "alloc" && e.args.size() == 1) {
            const int64_t sa  = alloc_stack(8, 8);
            const int64_t ssz = alloc_stack(8, 8);
            const int64_t sal = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, ptr_t, sa, err)) return false;
            if (!emit_expr(*e.args[0], 0, err)) return false;
            emit_convert_scalar(e.args[0]->inferred_type, i64_t);
            const int64_t esz = std::max<int64_t>(1, e.target_type.size_bytes());
            const int64_t eal = std::max<int64_t>(1, e.target_type.align_bytes());
            body_os_ << "    imul rax, " << esz << "\n";
            body_os_ << "    mov qword ptr [rbp - " << ssz << "], rax\n";
            body_os_ << "    mov qword ptr [rbp - " << sal << "], " << eal << "\n";
            emit_abi_call("f1ux_arena_alloc_aligned",
                          {{ptr_t, sa}, {i64_t, ssz}, {i64_t, sal}}, false, ptr_t, 0);
            return true;
        }
        const F1uxType& lhs_t = e.lhs->inferred_type;
        if (lhs_t.kind == TypeKind::Struct &&
            (lhs_t.struct_name == "Sound" || lhs_t.struct_name == "Music")) {
            const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType bl_t  = F1uxType::make(TypeKind::Bool);
            const int64_t self_ptr_slot = alloc_stack(8, 8);
            if (!emit_lvalue_addr(*e.lhs, err)) return false;
            body_os_ << "    mov qword ptr [rbp - " << self_ptr_slot << "], rax\n";
            if (lhs_t.struct_name == "Sound") {
                if (e.op == "play" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_sound_play", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "stop" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_sound_stop", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "set_volume" && e.args.size() == 1) {
                    const int64_t sv = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, sv, err)) return false;
                    emit_abi_call("f1ux_audio_sound_set_volume", {{ptr_t, self_ptr_slot}, {f32_t, sv}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "set_pitch" && e.args.size() == 1) {
                    const int64_t sp = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, sp, err)) return false;
                    emit_abi_call("f1ux_audio_sound_set_pitch", {{ptr_t, self_ptr_slot}, {f32_t, sp}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "destroy" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_sound_destroy", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
            } else {
                if (e.op == "play" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_music_play", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "pause" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_music_pause", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "stop" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_music_stop", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "set_loop" && e.args.size() == 1) {
                    const int64_t sb = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], bl_t, sb, err)) return false;
                    emit_abi_call("f1ux_audio_music_set_loop", {{ptr_t, self_ptr_slot}, {bl_t, sb}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "set_volume" && e.args.size() == 1) {
                    const int64_t sv = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], f32_t, sv, err)) return false;
                    emit_abi_call("f1ux_audio_music_set_volume", {{ptr_t, self_ptr_slot}, {f32_t, sv}}, false, vd_t, 0);
                    return true;
                }
                if (e.op == "is_playing" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_music_is_playing", {{ptr_t, self_ptr_slot}}, false, bl_t, 0);
                    return true;
                }
                if (e.op == "destroy" && e.args.empty()) {
                    emit_abi_call("f1ux_audio_music_destroy", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                    return true;
                }
            }
        }
        if (lhs_t.kind == TypeKind::Struct && lhs_t.struct_name == "SkinnedMesh") {
            const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
            const F1uxType i32_t = F1uxType::make(TypeKind::I32);
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const int64_t self_ptr_slot = alloc_stack(8, 8);
            if (!emit_lvalue_addr(*e.lhs, err)) return false;
            body_os_ << "    mov qword ptr [rbp - " << self_ptr_slot << "], rax\n";
            if (e.op == "update" && e.args.size() == 2) {
                const int64_t sa = alloc_stack(8, 8), st = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[0], i32_t, sa, err)) return false;
                if (!emit_store_expr_to_slot(*e.args[1], f32_t, st, err)) return false;
                emit_abi_call("f1ux_gfx3d_skinned_mesh_update", {{ptr_t, self_ptr_slot}, {i32_t, sa}, {f32_t, st}}, false, vd_t, 0);
                return true;
            }
            if (e.op == "destroy" && e.args.empty()) {
                emit_abi_call("f1ux_gfx3d_skinned_mesh_destroy", {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                return true;
            }
        }
        if (lhs_t.kind == TypeKind::Struct && lhs_t.struct_name == "Texture2D") {
            if (e.op == "destroy" && e.args.empty()) {
                const int64_t self_ptr_slot = alloc_stack(8, 8);
                if (!emit_lvalue_addr(*e.lhs, err)) return false;
                body_os_ << "    mov qword ptr [rbp - " << self_ptr_slot << "], rax\n";
                emit_abi_call("f1ux_gfx_texture_destroy", {{ptr_t, self_ptr_slot}}, false, F1uxType::make(TypeKind::Void), 0);
                return true;
            }
        }
        if (lhs_t.kind == TypeKind::Struct &&
            (lhs_t.struct_name == "Mesh" || lhs_t.struct_name == "Texture" || lhs_t.struct_name == "Shader")) {
            const F1uxType vd_t  = F1uxType::make(TypeKind::Void);
            const F1uxType i32_t = F1uxType::make(TypeKind::I32);
            const int64_t self_ptr_slot = alloc_stack(8, 8);
            if (!emit_lvalue_addr(*e.lhs, err)) return false;
            body_os_ << "    mov qword ptr [rbp - " << self_ptr_slot << "], rax\n";

            if (e.op == "destroy" && e.args.empty()) {
                const std::string cname = (lhs_t.struct_name == "Mesh") ? "f1ux_gfx3d_mesh_destroy"
                                        : (lhs_t.struct_name == "Texture") ? "f1ux_gfx3d_texture_destroy"
                                        : "f1ux_gfx3d_shader_destroy";
                emit_abi_call(cname, {{ptr_t, self_ptr_slot}}, false, vd_t, 0);
                return true;
            }
            if (lhs_t.struct_name == "Shader") {
                if ((e.op == "set_i32" || e.op == "set_f32" || e.op == "set_vec2" ||
                     e.op == "set_vec3" || e.op == "set_vec4" || e.op == "set_mat4") && e.args.size() == 2) {
                    const int64_t sn = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sn, err)) return false;
                    if (e.op == "set_i32") {
                        const int64_t sv = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[1], i32_t, sv, err)) return false;
                        emit_abi_call("f1ux_gfx3d_shader_set_i32", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {i32_t, sv}}, false, vd_t, 0);
                    } else if (e.op == "set_f32") {
                        const int64_t sv = alloc_stack(8, 8);
                        const F1uxType f32_t = F1uxType::make(TypeKind::F32);
                        if (!emit_store_expr_to_slot(*e.args[1], f32_t, sv, err)) return false;
                        emit_abi_call("f1ux_gfx3d_shader_set_f32", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {f32_t, sv}}, false, vd_t, 0);
                    } else if (e.op == "set_vec2") {
                        const int64_t sv = alloc_stack(8, 4);
                        const F1uxType v2_t = F1uxType::make(TypeKind::Vec2);
                        if (!emit_store_expr_to_slot(*e.args[1], v2_t, sv, err)) return false;
                        emit_abi_call("f1ux_gfx3d_shader_set_vec2", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {v2_t, sv}}, false, vd_t, 0);
                    } else if (e.op == "set_vec3") {
                        const int64_t sv = alloc_stack(16, 4);
                        const F1uxType v3_t = F1uxType::make(TypeKind::Vec3);
                        if (!emit_store_expr_to_slot(*e.args[1], v3_t, sv, err)) return false;
                        emit_abi_call("f1ux_gfx3d_shader_set_vec3", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {v3_t, sv}}, false, vd_t, 0);
                    } else if (e.op == "set_vec4") {
                        const int64_t sv = alloc_stack(16, 4);
                        const F1uxType v4_t = F1uxType::make(TypeKind::Vec4);
                        if (!emit_store_expr_to_slot(*e.args[1], v4_t, sv, err)) return false;
                        emit_abi_call("f1ux_gfx3d_shader_set_vec4", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {v4_t, sv}}, false, vd_t, 0);
                    } else if (e.op == "set_mat4") {
                        const int64_t sm = alloc_stack(64, 4), sp = alloc_stack(8, 8);
                        if (!emit_store_expr_to_slot(*e.args[1], F1uxType::make(TypeKind::Mat4), sm, err)) return false;
                        body_os_ << "    lea rax, [rbp - " << sm << "]\n    mov qword ptr [rbp - " << sp << "], rax\n";
                        emit_abi_call("f1ux_gfx3d_shader_set_mat4", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {ptr_t, sp}}, false, vd_t, 0);
                    }
                    return true;
                }
                if (e.op == "set_texture" && e.args.size() == 3) {
                    const int64_t sn = alloc_stack(8, 8), ss = alloc_stack(8, 8), st = alloc_stack(16, 8), sp = alloc_stack(8, 8);
                    if (!emit_store_expr_to_slot(*e.args[0], ptr_t, sn, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[1], i32_t, ss, err)) return false;
                    if (!emit_store_expr_to_slot(*e.args[2], e.args[2]->inferred_type, st, err)) return false;
                    body_os_ << "    lea rax, [rbp - " << st << "]\n    mov qword ptr [rbp - " << sp << "], rax\n";
                    emit_abi_call("f1ux_gfx3d_shader_set_texture_ptr", {{ptr_t, self_ptr_slot}, {ptr_t, sn}, {i32_t, ss}, {ptr_t, sp}}, false, vd_t, 0);
                    return true;
                }
            }
        }
        if ((e.op == "reset" || e.op == "destroy" || e.op == "used") && e.args.empty()) {
            const int64_t sa = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, ptr_t, sa, err)) return false;
            const F1uxType ret_t = (e.op == "used") ? i64_t : F1uxType::make(TypeKind::Void);
            emit_abi_call("f1ux_arena_" + e.op, {{ptr_t, sa}}, false, ret_t, 0);
            return true;
        }
        if ((e.op == "is_open" || e.op == "present" || e.op == "close") && e.args.empty()) {
            const int64_t sw = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.lhs, ptr_t, sw, err)) return false;
            const F1uxType ret_t = (e.op == "is_open") ? F1uxType::make(TypeKind::Bool) : F1uxType::make(TypeKind::Void);
            emit_abi_call("f1ux_window_" + e.op, {{ptr_t, sw}}, false, ret_t, 0);
            return true;
        }
        if (e.op == "clear" && e.args.size() == 1) {
            const F1uxType v4_t = F1uxType::make(TypeKind::Vec4);
            const int64_t sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*e.args[0], v4_t, sc, err)) return false;
            emit_abi_call("f1ux_begin_frame", {{v4_t, sc}}, false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "delta_time" || e.op == "fps" || e.op == "width" || e.op == "height") {
            const std::string cname = (e.op == "delta_time") ? "f1ux_delta_time"
                                    : (e.op == "fps") ? "f1ux_fps"
                                    : (e.op == "width") ? "f1ux_screen_width" : "f1ux_screen_height";
            const F1uxType ret_t = (e.op == "delta_time") ? F1uxType::make(TypeKind::F32) : F1uxType::make(TypeKind::I32);
            emit_abi_call(cname, {}, false, ret_t, 0);
            return true;
        }
        auto find_arg = [&](size_t pos, const char* nm) -> Expr* {
            for (size_t i = 0; i < e.args.size(); ++i) {
                if (i < e.arg_names.size() && e.arg_names[i] == nm) return e.args[i].get();
            }
            if (pos < e.args.size() && (pos >= e.arg_names.size() || e.arg_names[pos].empty())) {
                return e.args[pos].get();
            }
            return nullptr;
        };
        if (e.op == "text" && !e.args.empty()) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_txt = find_arg(0, "text");
            Expr* a_x   = find_arg(1, "x");
            Expr* a_y   = find_arg(2, "y");
            Expr* a_sz  = find_arg(3, "size");
            Expr* a_col = find_arg(4, "color");
            const int64_t st = alloc_stack(8, 8), sx = alloc_stack(8, 8), sy = alloc_stack(8, 8),
                          ss = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_txt, ptr_t, st, err)) return false;
            if (a_x) { if (!emit_store_expr_to_slot(*a_x, f32_t, sx, err)) return false; }
            else     { body_os_ << "    mov dword ptr [rbp - " << sx << "], 0\n"; }
            if (a_y) { if (!emit_store_expr_to_slot(*a_y, f32_t, sy, err)) return false; }
            else     { body_os_ << "    mov dword ptr [rbp - " << sy << "], 0\n"; }
            if (a_sz) { if (!emit_store_expr_to_slot(*a_sz, f32_t, ss, err)) return false; }
            else      { const std::string l = intern_f32(18.0f); body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << ss << "], eax\n"; }
            if (a_col) { if (!emit_store_expr_to_slot(*a_col, v4_t, sc, err)) return false; }
            else       { const std::string l = intern_f32(1.0f); for (int i = 0; i < 4; ++i) body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << (sc - i * 4) << "], eax\n"; }
            emit_abi_call("f1ux_draw_text", {{ptr_t, st}, {f32_t, sx}, {f32_t, sy}, {f32_t, ss}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "draw_texture" && e.args.size() >= 5) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_tex = find_arg(0, "tex");
            Expr* a_x = find_arg(1, "x"); Expr* a_y = find_arg(2, "y");
            Expr* a_w = find_arg(3, "w"); Expr* a_h = find_arg(4, "h");
            Expr* a_t = find_arg(5, "tint");
            const int64_t tmp = alloc_stack(16, 8), stex = alloc_stack(8, 8),
                          sx = alloc_stack(8, 8), sy = alloc_stack(8, 8),
                          sw = alloc_stack(8, 8), sh = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_tex, a_tex->inferred_type, tmp, err)) return false;
            body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << stex << "], rax\n";
            if (!emit_store_expr_to_slot(*a_x, f32_t, sx, err)) return false;
            if (!emit_store_expr_to_slot(*a_y, f32_t, sy, err)) return false;
            if (!emit_store_expr_to_slot(*a_w, f32_t, sw, err)) return false;
            if (!emit_store_expr_to_slot(*a_h, f32_t, sh, err)) return false;
            if (a_t) { if (!emit_store_expr_to_slot(*a_t, v4_t, sc, err)) return false; }
            else     { const std::string l = intern_f32(1.0f); for (int i = 0; i < 4; ++i) body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << (sc - i * 4) << "], eax\n"; }
            emit_abi_call("f1ux_draw_texture", {{ptr_t, stex}, {f32_t, sx}, {f32_t, sy}, {f32_t, sw}, {f32_t, sh}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "draw_sprite" && e.args.size() >= 9) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_tex = find_arg(0, "tex");
            Expr* a_sx = find_arg(1, "src_x"); Expr* a_sy = find_arg(2, "src_y");
            Expr* a_sw = find_arg(3, "src_w"); Expr* a_sh = find_arg(4, "src_h");
            Expr* a_dx = find_arg(5, "dst_x"); Expr* a_dy = find_arg(6, "dst_y");
            Expr* a_dw = find_arg(7, "dst_w"); Expr* a_dh = find_arg(8, "dst_h");
            Expr* a_rot = find_arg(9, "rot");
            Expr* a_t = find_arg(10, "tint");
            const int64_t tmp = alloc_stack(16, 8), stex = alloc_stack(8, 8),
                          ssx = alloc_stack(8, 8), ssy = alloc_stack(8, 8), ssw = alloc_stack(8, 8), ssh = alloc_stack(8, 8),
                          sdx = alloc_stack(8, 8), sdy = alloc_stack(8, 8), sdw = alloc_stack(8, 8), sdh = alloc_stack(8, 8),
                          srot = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_tex, a_tex->inferred_type, tmp, err)) return false;
            body_os_ << "    lea rax, [rbp - " << tmp << "]\n    mov qword ptr [rbp - " << stex << "], rax\n";
            if (!emit_store_expr_to_slot(*a_sx, f32_t, ssx, err)) return false;
            if (!emit_store_expr_to_slot(*a_sy, f32_t, ssy, err)) return false;
            if (!emit_store_expr_to_slot(*a_sw, f32_t, ssw, err)) return false;
            if (!emit_store_expr_to_slot(*a_sh, f32_t, ssh, err)) return false;
            if (!emit_store_expr_to_slot(*a_dx, f32_t, sdx, err)) return false;
            if (!emit_store_expr_to_slot(*a_dy, f32_t, sdy, err)) return false;
            if (!emit_store_expr_to_slot(*a_dw, f32_t, sdw, err)) return false;
            if (!emit_store_expr_to_slot(*a_dh, f32_t, sdh, err)) return false;
            if (a_rot) { if (!emit_store_expr_to_slot(*a_rot, f32_t, srot, err)) return false; }
            else       { body_os_ << "    mov dword ptr [rbp - " << srot << "], 0\n"; }
            if (a_t)   { if (!emit_store_expr_to_slot(*a_t, v4_t, sc, err)) return false; }
            else       { const std::string l = intern_f32(1.0f); for (int i = 0; i < 4; ++i) body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << (sc - i * 4) << "], eax\n"; }
            emit_abi_call("f1ux_draw_sprite", {{ptr_t, stex}, {f32_t, ssx}, {f32_t, ssy}, {f32_t, ssw}, {f32_t, ssh},
                                               {f32_t, sdx}, {f32_t, sdy}, {f32_t, sdw}, {f32_t, sdh}, {f32_t, srot}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "draw_rect" && e.args.size() >= 5) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_x = find_arg(0, "x"); Expr* a_y = find_arg(1, "y");
            Expr* a_w = find_arg(2, "w"); Expr* a_h = find_arg(3, "h");
            Expr* a_c = find_arg(4, "color"); Expr* a_r = find_arg(5, "radius");
            const int64_t sx = alloc_stack(8, 8), sy = alloc_stack(8, 8), sw = alloc_stack(8, 8),
                          sh = alloc_stack(8, 8), sr = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_x, f32_t, sx, err)) return false;
            if (!emit_store_expr_to_slot(*a_y, f32_t, sy, err)) return false;
            if (!emit_store_expr_to_slot(*a_w, f32_t, sw, err)) return false;
            if (!emit_store_expr_to_slot(*a_h, f32_t, sh, err)) return false;
            if (a_r) { if (!emit_store_expr_to_slot(*a_r, f32_t, sr, err)) return false; }
            else     { body_os_ << "    mov dword ptr [rbp - " << sr << "], 0\n"; }
            if (!emit_store_expr_to_slot(*a_c, v4_t, sc, err)) return false;
            emit_abi_call("f1ux_draw_rect_rounded", {{f32_t, sx}, {f32_t, sy}, {f32_t, sw}, {f32_t, sh}, {f32_t, sr}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "draw_circle" && e.args.size() >= 4) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_x = find_arg(0, "x"); Expr* a_y = find_arg(1, "y");
            Expr* a_r = find_arg(2, "radius"); Expr* a_c = find_arg(3, "color");
            const int64_t sx = alloc_stack(8, 8), sy = alloc_stack(8, 8), sr = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_x, f32_t, sx, err)) return false;
            if (!emit_store_expr_to_slot(*a_y, f32_t, sy, err)) return false;
            if (!emit_store_expr_to_slot(*a_r, f32_t, sr, err)) return false;
            if (!emit_store_expr_to_slot(*a_c, v4_t, sc, err)) return false;
            emit_abi_call("f1ux_draw_circle", {{f32_t, sx}, {f32_t, sy}, {f32_t, sr}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        if (e.op == "draw_line" && e.args.size() >= 4) {
            const F1uxType f32_t = F1uxType::make(TypeKind::F32);
            const F1uxType v4_t  = F1uxType::make(TypeKind::Vec4);
            Expr* a_x1 = find_arg(0, "x1"); Expr* a_y1 = find_arg(1, "y1");
            Expr* a_x2 = find_arg(2, "x2"); Expr* a_y2 = find_arg(3, "y2");
            Expr* a_th = find_arg(4, "thickness"); Expr* a_c = find_arg(5, "color");
            const int64_t s1 = alloc_stack(8, 8), s2 = alloc_stack(8, 8), s3 = alloc_stack(8, 8),
                          s4 = alloc_stack(8, 8), st = alloc_stack(8, 8), sc = alloc_stack(16, 4);
            if (!emit_store_expr_to_slot(*a_x1, f32_t, s1, err)) return false;
            if (!emit_store_expr_to_slot(*a_y1, f32_t, s2, err)) return false;
            if (!emit_store_expr_to_slot(*a_x2, f32_t, s3, err)) return false;
            if (!emit_store_expr_to_slot(*a_y2, f32_t, s4, err)) return false;
            if (a_th) { if (!emit_store_expr_to_slot(*a_th, f32_t, st, err)) return false; }
            else      { const std::string l = intern_f32(1.0f); body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << st << "], eax\n"; }
            if (a_c)  { if (!emit_store_expr_to_slot(*a_c, v4_t, sc, err)) return false; }
            else      { const std::string l = intern_f32(1.0f); for (int i = 0; i < 4; ++i) body_os_ << "    mov eax, dword ptr [rip + " << l << "]\n    mov dword ptr [rbp - " << (sc - i * 4) << "], eax\n"; }
            emit_abi_call("f1ux_draw_line", {{f32_t, s1}, {f32_t, s2}, {f32_t, s3}, {f32_t, s4}, {f32_t, st}, {v4_t, sc}},
                          false, F1uxType::make(TypeKind::Void), 0);
            return true;
        }
        err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                       "Unknown method '" + e.op + "'");
        if (e.lhs->kind == Expr::Kind::Var) {
            const std::string& ns = e.lhs->str_val;
            if (ns == "io" || ns == "mem" || ns == "json" || ns == "net" ||
                ns == "archive" || ns == "ml" || ns == "strings" || ns == "os" ||
                ns == "input" || ns == "gfx" || ns == "gfx3d" || ns == "audio" || ns == "thread") {
                err += "\nHint: run 'f1ux doc " + ns + "' to see available functions.";
            }
        } else if (e.lhs->inferred_type.kind == TypeKind::List) {
            err += "\nHint: list[T] supports .push(val), .pop(), .len(), .clear(), and .len.";
        }
        return false;
    }

    bool emit_indirect_fn_call(const F1uxType& fn_type,
                               int64_t fn_slot,
                               const std::vector<std::unique_ptr<Expr>>& args,
                               int line, int col, int len,
                               int64_t agg_dest_off,
                               std::string& err) {
        if (fn_type.kind != TypeKind::FnPtr) {
            err = diag_err("E004", line, col, std::max(1, len), "Expression is not callable");
            return false;
        }
        if (args.size() != fn_type.fn_params.size()) {
            err = diag_err("E004", line, col, std::max(1, len),
                           "Indirect call expects " + std::to_string(fn_type.fn_params.size()) +
                           " arguments, got " + std::to_string(args.size()));
            return false;
        }
        std::vector<std::pair<F1uxType, int64_t>> arg_slots;
        arg_slots.reserve(args.size());
        for (size_t i = 0; i < args.size(); ++i) {
            const F1uxType& pt = fn_type.fn_params[i];
            const int64_t sz   = std::max<int64_t>(8, pt.size_bytes());
            const int64_t al   = std::max<int64_t>(8, pt.align_bytes());
            const int64_t slot = alloc_stack(sz, al);
            if (!emit_store_expr_to_slot(*args[i], pt, slot, err)) return false;
            arg_slots.push_back({pt, slot});
        }
        const F1uxType ret_t = fn_type.fn_ret ? *fn_type.fn_ret : F1uxType::make(TypeKind::Void);
        int64_t ret_slot = agg_dest_off;
        if (ret_t.is_aggregate() && ret_slot == 0) {
            ret_slot = alloc_stack(std::max<int64_t>(8, ret_t.size_bytes()), ret_t.align_bytes());
        }
        emit_abi_call("", arg_slots, false, ret_t, ret_slot, fn_slot);
        return true;
    }

    bool emit_call(Expr& e, int64_t agg_dest_off, std::string& err) {
        if (e.str_val == "print" || e.str_val == "print_raw") {
            const bool is_raw = (e.str_val == "print_raw");
            for (size_t i = 0; i < e.args.size(); ++i) {
                auto& arg = *e.args[i];
                const F1uxType at = arg.inferred_type;
                const int64_t slot = alloc_stack(std::max<int64_t>(8, at.size_bytes()), at.align_bytes());
                if (!emit_store_expr_to_slot(arg, at, slot, err)) return false;

                if (at.kind == TypeKind::Str) {
                    emit_abi_call("f1ux_print_str", {{at, slot}}, false, F1uxType::make(TypeKind::Void), 0);
                } else if (at.is_float()) {
                    const int64_t dslot = alloc_stack(8, 8);
                    if (at.kind == TypeKind::F32) {
                        body_os_ << "    cvtss2sd xmm0, dword ptr [rbp - " << slot << "]\n";
                    } else {
                        body_os_ << "    movsd xmm0, qword ptr [rbp - " << slot << "]\n";
                    }
                    body_os_ << "    movsd qword ptr [rbp - " << dslot << "], xmm0\n";
                    emit_abi_call("f1ux_print_f64", {{F1uxType::make(TypeKind::F64), dslot}}, false,
                                  F1uxType::make(TypeKind::Void), 0);
                } else if (at.kind == TypeKind::Bool) {
                    body_os_ << "    movzx eax, byte ptr [rbp - " << slot << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    emit_abi_call("f1ux_print_bool", {{at, slot}}, false, F1uxType::make(TypeKind::Void), 0);
                } else if (at.kind == TypeKind::Tensor) {
                    emit_abi_call("f1ux_tensor_print", {{at, slot}}, false, F1uxType::make(TypeKind::Void), 0);
                    continue;
                } else {
                    if (at.kind == TypeKind::I8) {
                        body_os_ << "    movsx rax, byte ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    } else if (at.kind == TypeKind::I16) {
                        body_os_ << "    movsx rax, word ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    } else if (at.kind == TypeKind::I32) {
                        body_os_ << "    movsxd rax, dword ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    } else if (at.kind == TypeKind::U8) {
                        body_os_ << "    movzx eax, byte ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    } else if (at.kind == TypeKind::U16) {
                        body_os_ << "    movzx eax, word ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    } else if (at.kind == TypeKind::U32) {
                        body_os_ << "    mov eax, dword ptr [rbp - " << slot << "]\n";
                        body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                    }
                    emit_abi_call("f1ux_print_i64", {{F1uxType::make(TypeKind::I64), slot}}, false,
                                  F1uxType::make(TypeKind::Void), 0);
                }
                if (!is_raw && i + 1 < e.args.size()) {
                    const std::string sp = intern_string(" ");
                    const int64_t sp_slot = alloc_stack(16, 8);
                    body_os_ << "    lea rax, [rip + " << sp << "]\n";
                    body_os_ << "    mov qword ptr [rbp - " << sp_slot << "], rax\n";
                    body_os_ << "    mov qword ptr [rbp - " << (sp_slot - 8) << "], 1\n";
                    emit_abi_call("f1ux_print_str", {{F1uxType::make(TypeKind::Str), sp_slot}}, false,
                                  F1uxType::make(TypeKind::Void), 0);
                }
            }
            if (!is_raw && (e.args.empty() || e.args.back()->inferred_type.kind != TypeKind::Tensor)) {
                emit_abi_call("f1ux_print_newline", {}, false, F1uxType::make(TypeKind::Void), 0);
            }
            return true;
        }

        if (e.str_val == "cstr") {
            if (e.args.size() != 1) {
                err = "cstr() expects 1 argument";
                return false;
            }
            if (e.args[0]->kind == Expr::Kind::StrLit) {
                const std::string lbl = intern_string(e.args[0]->str_val);
                body_os_ << "    lea rax, [rip + " << lbl << "]\n";
                return true;
            }
            const int64_t tmp = alloc_stack(16, 8);
            if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make(TypeKind::Str), tmp, err)) return false;
            body_os_ << "    mov rax, qword ptr [rbp - " << tmp << "]\n";
            return true;
        }

        if (e.str_val == "atomic_load" && e.args.size() == 1) {
            if (!emit_expr(*e.args[0], 0, err)) return false;
            emit_load_from_addr_rax(e.inferred_type, agg_dest_off);
            return true;
        }
        if (e.str_val == "atomic_store" && e.args.size() == 2) {
            const int64_t ps = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make_ptr(F1uxType::make(TypeKind::Void)), ps, err)) return false;
            if (!emit_expr(*e.args[1], 0, err)) return false;
            const F1uxType pt = (e.args[0]->inferred_type.kind == TypeKind::Ptr && e.args[0]->inferred_type.pointee)
                              ? *e.args[0]->inferred_type.pointee : F1uxType::make(TypeKind::I64);
            emit_convert_scalar(e.args[1]->inferred_type, pt);
            body_os_ << "    mov rcx, qword ptr [rbp - " << ps << "]\n";
            if (pt.size_bytes() == 4)      body_os_ << "    xchg dword ptr [rcx], eax\n";
            else if (pt.size_bytes() == 1) body_os_ << "    xchg byte ptr [rcx], al\n";
            else if (pt.size_bytes() == 2) body_os_ << "    xchg word ptr [rcx], ax\n";
            else                           body_os_ << "    xchg qword ptr [rcx], rax\n";
            return true;
        }
        if (e.str_val == "atomic_add" && e.args.size() == 2) {
            const int64_t ps = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make_ptr(F1uxType::make(TypeKind::Void)), ps, err)) return false;
            if (!emit_expr(*e.args[1], 0, err)) return false;
            const F1uxType pt = e.inferred_type;
            emit_convert_scalar(e.args[1]->inferred_type, pt);
            body_os_ << "    mov rcx, qword ptr [rbp - " << ps << "]\n";
            if (pt.size_bytes() == 4)      body_os_ << "    lock xadd dword ptr [rcx], eax\n";
            else if (pt.size_bytes() == 1) body_os_ << "    lock xadd byte ptr [rcx], al\n";
            else if (pt.size_bytes() == 2) body_os_ << "    lock xadd word ptr [rcx], ax\n";
            else                           body_os_ << "    lock xadd qword ptr [rcx], rax\n";
            return true;
        }
        if (e.str_val == "atomic_cas" && e.args.size() == 3) {
            const F1uxType pt = (e.args[0]->inferred_type.kind == TypeKind::Ptr && e.args[0]->inferred_type.pointee)
                              ? *e.args[0]->inferred_type.pointee : F1uxType::make(TypeKind::I64);
            const int64_t ps = alloc_stack(8, 8);
            const int64_t es = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.args[0], F1uxType::make_ptr(F1uxType::make(TypeKind::Void)), ps, err)) return false;
            if (!emit_store_expr_to_slot(*e.args[1], pt, es, err)) return false;
            if (!emit_expr(*e.args[2], 0, err)) return false;
            emit_convert_scalar(e.args[2]->inferred_type, pt);
            body_os_ << "    mov rdx, rax\n";
            body_os_ << "    mov rax, qword ptr [rbp - " << es << "]\n";
            body_os_ << "    mov rcx, qword ptr [rbp - " << ps << "]\n";
            if (pt.size_bytes() == 4)      body_os_ << "    lock cmpxchg dword ptr [rcx], edx\n";
            else if (pt.size_bytes() == 1) body_os_ << "    lock cmpxchg byte ptr [rcx], dl\n";
            else if (pt.size_bytes() == 2) body_os_ << "    lock cmpxchg word ptr [rcx], dx\n";
            else                           body_os_ << "    lock cmpxchg qword ptr [rcx], rdx\n";
            body_os_ << "    sete al\n    movzx eax, al\n";
            return true;
        }
        if (e.str_val == "syscall") {
            if (e.args.empty() || e.args.size() > 7) {
                err = "syscall() expects 1 to 7 arguments (num, a1..a6) at line " + std::to_string(e.line);
                return false;
            }
            const F1uxType i64_t = F1uxType::make(TypeKind::I64);
            std::vector<int64_t> slots(e.args.size());
            for (size_t i = 0; i < e.args.size(); ++i) {
                const F1uxType at = e.args[i]->inferred_type;
                if (!at.is_integer() && at.kind != TypeKind::Ptr) {
                    err = "syscall() arguments must be integer or ptr at line " + std::to_string(e.line);
                    return false;
                }
                slots[i] = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[i], i64_t, slots[i], err)) return false;
            }
            static const char* kSyscallRegs[] = {"rax", "rdi", "rsi", "rdx", "r10", "r8", "r9"};
            for (size_t i = 0; i < slots.size(); ++i) {
                body_os_ << "    mov " << kSyscallRegs[i] << ", qword ptr [rbp - " << slots[i] << "]\n";
            }
            body_os_ << "    syscall\n";
            return true;
        }

        if (struct_decls_.count(e.str_val) != 0) {
            const StructDecl* sd = struct_decls_[e.str_val];
            const int64_t dst = (agg_dest_off != 0) ? agg_dest_off
                : alloc_stack(sd->size_bytes, sd->align_bytes);
            for (int64_t pos = 0; pos < sd->size_bytes; pos += 8) {
                body_os_ << "    mov qword ptr [rbp - " << (dst - pos) << "], 0\n";
            }
            std::vector<Expr*> field_vals(sd->fields.size(), nullptr);
            size_t pos_idx = 0;
            bool seen_named = false;
            for (size_t i = 0; i < e.args.size(); ++i) {
                const std::string aname = (i < e.arg_names.size()) ? e.arg_names[i] : "";
                if (aname.empty()) {
                    if (seen_named || pos_idx >= sd->fields.size()) {
                        err = "Invalid positional argument in '" + sd->name + "' constructor";
                        return false;
                    }
                    field_vals[pos_idx++] = e.args[i].get();
                } else {
                    seen_named = true;
                    bool found = false;
                    for (size_t k = 0; k < sd->fields.size(); ++k) {
                        if (sd->fields[k].name == aname) {
                            field_vals[k] = e.args[i].get();
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        err = "Unknown field '" + aname + "' in '" + sd->name + "' constructor";
                        return false;
                    }
                }
            }
            for (size_t k = 0; k < sd->fields.size(); ++k) {
                Expr* fv = field_vals[k];
                if (!fv && sd->fields[k].default_val) {
                    fv = sd->fields[k].default_val.get();
                    infer_expr_type(*fv);
                }
                if (fv) {
                    if (!emit_store_expr_to_slot(*fv, sd->fields[k].type, dst - sd->fields[k].offset, err)) {
                        return false;
                    }
                }
            }
            return true;
        }

        if (e.str_val == "abs" && e.args.size() == 1) {
            const F1uxType at = e.args[0]->inferred_type;
            if (at.is_float()) {
                const F1uxType f64_t = F1uxType::make(TypeKind::F64);
                const int64_t s = alloc_stack(8, 8);
                if (!emit_store_expr_to_slot(*e.args[0], f64_t, s, err)) return false;
                emit_abi_call("fabs", {{f64_t, s}}, false, f64_t, 0);
                if (at.kind == TypeKind::F32) body_os_ << "    cvtsd2ss xmm0, xmm0\n";
            } else {
                if (!emit_expr(*e.args[0], 0, err)) return false;
                emit_convert_scalar(at, F1uxType::make(TypeKind::I64));
                body_os_ << "    cqo\n    xor rax, rdx\n    sub rax, rdx\n";
            }
            return true;
        }

        if ((e.str_val == "min" || e.str_val == "max") && e.args.size() == 2) {
            const bool is_min = (e.str_val == "min");
            const F1uxType t = e.inferred_type;
            const int64_t s0 = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.args[0], t, s0, err)) return false;
            if (!emit_expr(*e.args[1], 0, err)) return false;
            emit_convert_scalar(e.args[1]->inferred_type, t);
            const std::string lbl = new_label("minmax_done");
            if (t.kind == TypeKind::F32) {
                body_os_ << "    movss xmm1, dword ptr [rbp - " << s0 << "]\n";
                body_os_ << "    ucomiss xmm1, xmm0\n";
                body_os_ << (is_min ? "    jae " : "    jbe ") << lbl << "\n";
                body_os_ << "    movss xmm0, xmm1\n";
            } else if (t.kind == TypeKind::F64) {
                body_os_ << "    movsd xmm1, qword ptr [rbp - " << s0 << "]\n";
                body_os_ << "    ucomisd xmm1, xmm0\n";
                body_os_ << (is_min ? "    jae " : "    jbe ") << lbl << "\n";
                body_os_ << "    movsd xmm0, xmm1\n";
            } else {
                body_os_ << "    mov rcx, qword ptr [rbp - " << s0 << "]\n";
                body_os_ << "    cmp rcx, rax\n";
                body_os_ << (is_min ? "    jge " : "    jle ") << lbl << "\n";
                body_os_ << "    mov rax, rcx\n";
            }
            body_os_ << lbl << ":\n";
            return true;
        }

        if (e.str_val == "clamp" && e.args.size() == 3) {
            const F1uxType t = e.inferred_type;
            const int64_t sx  = alloc_stack(8, 8);
            const int64_t slo = alloc_stack(8, 8);
            const int64_t shi = alloc_stack(8, 8);
            if (!emit_store_expr_to_slot(*e.args[0], t, sx,  err)) return false;
            if (!emit_store_expr_to_slot(*e.args[1], t, slo, err)) return false;
            if (!emit_store_expr_to_slot(*e.args[2], t, shi, err)) return false;
            const std::string l1 = new_label("clamp_hi");
            const std::string l2 = new_label("clamp_done");
            if (t.kind == TypeKind::F32) {
                body_os_ << "    movss xmm0, dword ptr [rbp - " << sx << "]\n";
                body_os_ << "    movss xmm1, dword ptr [rbp - " << slo << "]\n";
                body_os_ << "    ucomiss xmm0, xmm1\n    jae " << l1 << "\n    movss xmm0, xmm1\n";
                body_os_ << l1 << ":\n    movss xmm1, dword ptr [rbp - " << shi << "]\n";
                body_os_ << "    ucomiss xmm0, xmm1\n    jbe " << l2 << "\n    movss xmm0, xmm1\n";
            } else if (t.kind == TypeKind::F64) {
                body_os_ << "    movsd xmm0, qword ptr [rbp - " << sx << "]\n";
                body_os_ << "    movsd xmm1, qword ptr [rbp - " << slo << "]\n";
                body_os_ << "    ucomisd xmm0, xmm1\n    jae " << l1 << "\n    movsd xmm0, xmm1\n";
                body_os_ << l1 << ":\n    movsd xmm1, qword ptr [rbp - " << shi << "]\n";
                body_os_ << "    ucomisd xmm0, xmm1\n    jbe " << l2 << "\n    movsd xmm0, xmm1\n";
            } else {
                body_os_ << "    mov rax, qword ptr [rbp - " << sx << "]\n";
                body_os_ << "    mov rcx, qword ptr [rbp - " << slo << "]\n";
                body_os_ << "    cmp rax, rcx\n    jge " << l1 << "\n    mov rax, rcx\n";
                body_os_ << l1 << ":\n    mov rcx, qword ptr [rbp - " << shi << "]\n";
                body_os_ << "    cmp rax, rcx\n    jle " << l2 << "\n    mov rax, rcx\n";
            }
            body_os_ << l2 << ":\n";
            return true;
        }

        std::string target_fn = e.str_val;
        if (target_fn == "zeros" && e.args.size() == 1)      target_fn = "f1ux_tensor_create_1d";
        else if (target_fn == "zeros" && e.args.size() == 2) target_fn = "f1ux_zeros_2d";
        else if (target_fn == "randn" && e.args.size() == 2) target_fn = "f1ux_randn_2d";
        else if (target_fn == "matmul")                      target_fn = "f1ux_matmul";
        else if (target_fn == "tensor_add")                  target_fn = "f1ux_tensor_add";
        else if (target_fn == "relu")                        target_fn = "f1ux_relu";

        auto loc_it = locals_.find(e.str_val);
        if (loc_it != locals_.end() && loc_it->second.type.kind == TypeKind::FnPtr) {
            const int64_t fn_slot = alloc_stack(8, 8);
            body_os_ << "    mov rax, qword ptr [rbp - " << loc_it->second.rbp_offset << "]\n";
            body_os_ << "    mov qword ptr [rbp - " << fn_slot << "], rax\n";
            return emit_indirect_fn_call(loc_it->second.type, fn_slot, e.args, e.line, e.col, e.len, agg_dest_off, err);
        }

        auto sig_it = fn_sigs_.find(target_fn);
        if (sig_it == fn_sigs_.end()) {
            err = diag_err("E004", e.line, e.col, std::max(1, e.len),
                           "Call to undeclared function '" + e.str_val + "'");
            return false;
        }
        const FnSig& sig = sig_it->second;

        std::vector<Expr*> call_args;
        auto decl_it = fn_decls_.find(target_fn);
        if (decl_it != fn_decls_.end() && !sig.is_variadic) {
            const FnDecl* decl = decl_it->second;
            call_args.assign(decl->params.size(), nullptr);
            size_t pos_idx = 0;
            bool seen_named = false;
            for (size_t i = 0; i < e.args.size(); ++i) {
                const std::string aname = (i < e.arg_names.size()) ? e.arg_names[i] : "";
                if (aname.empty()) {
                    if (seen_named) {
                        err = "Positional argument after named argument in call to '" + e.str_val + "'";
                        return false;
                    }
                    if (pos_idx >= decl->params.size()) {
                        err = "Too many arguments in call to '" + e.str_val + "'";
                        return false;
                    }
                    call_args[pos_idx++] = e.args[i].get();
                } else {
                    seen_named = true;
                    bool found = false;
                    for (size_t k = 0; k < decl->params.size(); ++k) {
                        if (decl->params[k].name == aname) {
                            if (call_args[k] != nullptr) {
                                err = "Duplicate argument '" + aname + "' in call to '" + e.str_val + "'";
                                return false;
                            }
                            call_args[k] = e.args[i].get();
                            found = true;
                            break;
                        }
                    }
                    if (!found) {
                        err = "Unknown named argument '" + aname + "' in call to '" + e.str_val + "'";
                        return false;
                    }
                }
            }
            for (size_t k = 0; k < decl->params.size(); ++k) {
                if (call_args[k] == nullptr) {
                    if (!decl->params[k].default_val) {
                        err = "Missing argument '" + decl->params[k].name + "' in call to '" + e.str_val + "'";
                        return false;
                    }
                    call_args[k] = decl->params[k].default_val.get();
                    infer_expr_type(*call_args[k]);
                }
            }
        } else {
            call_args.reserve(e.args.size());
            for (const auto& a : e.args) call_args.push_back(a.get());
        }

        std::vector<std::pair<F1uxType, int64_t>> evaluated;
        evaluated.reserve(call_args.size());
        for (size_t i = 0; i < call_args.size(); ++i) {
            Expr& arg_expr = *call_args[i];
            F1uxType param_t = (i < sig.params.size()) ? sig.params[i] : arg_expr.inferred_type;
            if (param_t.kind == TypeKind::Ptr && arg_expr.inferred_type.kind == TypeKind::Str) {
                const int64_t str_slot = alloc_stack(16, 8);
                if (!emit_store_expr_to_slot(arg_expr, F1uxType::make(TypeKind::Str), str_slot, err)) return false;
                const int64_t ptr_slot = alloc_stack(8, 8);
                body_os_ << "    mov rax, qword ptr [rbp - " << str_slot << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << ptr_slot << "], rax\n";
                evaluated.push_back({param_t, ptr_slot});
                continue;
            }
            // массив как slice[T]: собрать дескриптор {указатель на данные, длина},
            // иначе emit_store_expr_to_slot копирует байты массива вместо дескриптора
            if (param_t.kind == TypeKind::Slice && arg_expr.inferred_type.kind == TypeKind::Array) {
                const F1uxType arr_t = arg_expr.inferred_type;
                int64_t base_off = 0;
                if (arg_expr.kind == Expr::Kind::Var) {
                    auto vit = locals_.find(arg_expr.str_val);
                    if (vit == locals_.end()) {
                        err = diag_err("E004", arg_expr.line, arg_expr.col, arg_expr.len,
                                       "Array argument must be a local variable");
                        return false;
                    }
                    base_off = vit->second.rbp_offset;
                } else {
                    base_off = alloc_stack(std::max<int64_t>(8, arr_t.size_bytes()), arr_t.align_bytes());
                    if (!emit_store_expr_to_slot(arg_expr, arr_t, base_off, err)) return false;
                }
                const int64_t slot = alloc_stack(16, 8);
                body_os_ << "    lea rax, [rbp - " << base_off << "]\n";
                body_os_ << "    mov qword ptr [rbp - " << slot << "], rax\n";
                body_os_ << "    mov qword ptr [rbp - " << (slot - 8) << "], " << arr_t.array_len << "\n";
                evaluated.push_back({param_t, slot});
                continue;
            }
            const int64_t slot = alloc_stack(std::max<int64_t>(8, param_t.size_bytes()), param_t.align_bytes());
            if (!emit_store_expr_to_slot(arg_expr, param_t, slot, err)) return false;
            evaluated.push_back({param_t, slot});
        }

        const int64_t ret_slot = sig.ret.is_aggregate()
            ? ((agg_dest_off != 0) ? agg_dest_off : alloc_stack(sig.ret.size_bytes(), sig.ret.align_bytes()))
            : 0;
        emit_abi_call(sig.c_name, evaluated, sig.is_variadic, sig.ret, ret_slot);
        return true;
    }

    void emit_abi_call(const std::string& c_name,
                       const std::vector<std::pair<F1uxType, int64_t>>& args,
                       bool is_variadic,
                       const F1uxType& ret_type,
                       int64_t agg_ret_slot,
                       int64_t fn_ptr_slot = 0) {
        static const char* kSysVInt64[]  = {"rdi", "rsi", "rdx", "rcx", "r8", "r9"};
        static const char* kWin64Int64[] = {"rcx", "rdx", "r8",  "r9"};

        if (abi_ == TargetABI::WindowsX64) {
            const bool hidden_ret = uses_hidden_sret(ret_type);
            int slot = hidden_ret ? 1 : 0;
            if (hidden_ret) {
                body_os_ << "    lea rcx, [rbp - " << agg_ret_slot << "]\n";
            }

            for (const auto& [t, off] : args) {
                if (slot < 4) {
                    if (t.is_float()) {
                        const std::string xmm = "xmm" + std::to_string(slot);
                        if (t.kind == TypeKind::F32) {
                            body_os_ << "    movss " << xmm << ", dword ptr [rbp - " << off << "]\n";
                    } else {
                            body_os_ << "    movsd " << xmm << ", qword ptr [rbp - " << off << "]\n";
                        }
                        if (is_variadic) {
                            body_os_ << "    movq " << kWin64Int64[slot] << ", " << xmm << "\n";
                        }
                    } else if (win64_pass_by_ref(t)) {
                        body_os_ << "    lea " << kWin64Int64[slot] << ", [rbp - " << off << "]\n";
                    } else {
                        body_os_ << "    mov " << kWin64Int64[slot] << ", qword ptr [rbp - " << off << "]\n";
                    }
                } else {
                    const int64_t stack_disp = 32 + (slot - 4) * 8;
                    max_out_stack_args_ = std::max(max_out_stack_args_, stack_disp + 8);
                    if (win64_pass_by_ref(t)) {
                        body_os_ << "    lea rax, [rbp - " << off << "]\n";
                        body_os_ << "    mov qword ptr [rsp + " << stack_disp << "], rax\n";
                    } else {
                        body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                        body_os_ << "    mov qword ptr [rsp + " << stack_disp << "], rax\n";
                    }
                }
                ++slot;
            }
            if (fn_ptr_slot != 0) {
                body_os_ << "    mov r11, qword ptr [rbp - " << fn_ptr_slot << "]\n";
                body_os_ << "    call r11\n";
            } else {
                body_os_ << "    call " << mangle_sym(c_name) << "\n";
            }
            if (!hidden_ret && ret_type.is_aggregate()) {
                // ≤8 байт Win64 возвращает в rax (Vec2 — тоже qword)
                const int64_t rsz = ret_type.size_bytes();
                if (rsz <= 8) {
                    if (rsz == 1)      body_os_ << "    mov byte ptr [rbp - " << agg_ret_slot << "], al\n";
                    else if (rsz == 2) body_os_ << "    mov word ptr [rbp - " << agg_ret_slot << "], ax\n";
                    else if (rsz == 4) body_os_ << "    mov dword ptr [rbp - " << agg_ret_slot << "], eax\n";
                    else               body_os_ << "    mov qword ptr [rbp - " << agg_ret_slot << "], rax\n";
                }
            }
            return;
        }

        int int_idx = 0;
        int xmm_idx = 0;
        int stk_idx = 0;
        for (const auto& [t, off] : args) {
            if (t.is_float()) {
                if (xmm_idx < 8) {
                    const std::string xmm = "xmm" + std::to_string(xmm_idx++);
                    if (t.kind == TypeKind::F32) {
                        body_os_ << "    movss " << xmm << ", dword ptr [rbp - " << off << "]\n";
                    } else {
                        body_os_ << "    movsd " << xmm << ", qword ptr [rbp - " << off << "]\n";
                    }
                } else {
                    const int64_t disp = (stk_idx++) * 8;
                    max_out_stack_args_ = std::max(max_out_stack_args_, disp + 8);
                    body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << disp << "], rax\n";
                }
            } else if (t.kind == TypeKind::Str || t.kind == TypeKind::Slice) {
                if (int_idx + 1 < 6) {
                    body_os_ << "    mov " << kSysVInt64[int_idx++] << ", qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov " << kSysVInt64[int_idx++] << ", qword ptr [rbp - " << (off - 8) << "]\n";
                } else {
                    const int64_t disp = stk_idx * 8;
                    stk_idx += 2;
                    max_out_stack_args_ = std::max(max_out_stack_args_, disp + 16);
                    body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << disp << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (off - 8) << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << (disp + 8) << "], rax\n";
                }
            } else if (t.kind == TypeKind::Vec2) {
                if (xmm_idx < 8) {
                    body_os_ << "    movq xmm" << xmm_idx++ << ", qword ptr [rbp - " << off << "]\n";
                } else {
                    const int64_t disp = (stk_idx++) * 8;
                    max_out_stack_args_ = std::max(max_out_stack_args_, disp + 8);
                    body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << disp << "], rax\n";
                }
            } else if (t.kind == TypeKind::Vec3 || t.kind == TypeKind::Vec4) {
                if (xmm_idx + 1 < 8) {
                    body_os_ << "    movq xmm" << xmm_idx++ << ", qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    movq xmm" << xmm_idx++ << ", qword ptr [rbp - " << (off - 8) << "]\n";
                } else {
                    const int64_t disp = stk_idx * 8;
                    stk_idx += 2;
                    max_out_stack_args_ = std::max(max_out_stack_args_, disp + 16);
                    body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << disp << "], rax\n";
                    body_os_ << "    mov rax, qword ptr [rbp - " << (off - 8) << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << (disp + 8) << "], rax\n";
                }
            } else {
                if (int_idx < 6) {
                    body_os_ << "    mov " << kSysVInt64[int_idx++] << ", qword ptr [rbp - " << off << "]\n";
                } else {
                    const int64_t disp = (stk_idx++) * 8;
                    max_out_stack_args_ = std::max(max_out_stack_args_, disp + 8);
                    body_os_ << "    mov rax, qword ptr [rbp - " << off << "]\n";
                    body_os_ << "    mov qword ptr [rsp + " << disp << "], rax\n";
                }
            }
        }
        if (is_variadic) {
            if (opts_.kernel_mode) {
                body_os_ << "    xor eax, eax\n";
            } else {
                body_os_ << "    mov al, " << std::min(8, xmm_idx) << "\n";
            }
        }
        if (fn_ptr_slot != 0) {
            body_os_ << "    mov r11, qword ptr [rbp - " << fn_ptr_slot << "]\n";
            body_os_ << "    call r11\n";
        } else {
            body_os_ << "    call " << mangle_sym(c_name) << "\n";
        }

        if (ret_type.kind == TypeKind::Str || ret_type.kind == TypeKind::Slice) {
            body_os_ << "    mov qword ptr [rbp - " << agg_ret_slot << "], rax\n";
            body_os_ << "    mov qword ptr [rbp - " << (agg_ret_slot - 8) << "], rdx\n";
        } else if (ret_type.kind == TypeKind::Vec2) {
            body_os_ << "    movq qword ptr [rbp - " << agg_ret_slot << "], xmm0\n";
        } else if (ret_type.kind == TypeKind::Vec3 || ret_type.kind == TypeKind::Vec4) {
            body_os_ << "    movq qword ptr [rbp - " << agg_ret_slot << "], xmm0\n";
            body_os_ << "    movq qword ptr [rbp - " << (agg_ret_slot - 8) << "], xmm1\n";
        } else if (ret_type.is_aggregate() && !uses_hidden_sret(ret_type)) {
            // маленький агрегат вернулся в rax — сохранить ровно его размер
            const int64_t rsz = ret_type.size_bytes();
            if (rsz == 1)      body_os_ << "    mov byte ptr [rbp - " << agg_ret_slot << "], al\n";
            else if (rsz == 2) body_os_ << "    mov word ptr [rbp - " << agg_ret_slot << "], ax\n";
            else if (rsz == 4) body_os_ << "    mov dword ptr [rbp - " << agg_ret_slot << "], eax\n";
            else               body_os_ << "    mov qword ptr [rbp - " << agg_ret_slot << "], rax\n";
        }
    }

    void emit_rodata_section(std::ostringstream& full) const {
        if (!str_lits_.empty()) {
            if (abi_ == TargetABI::MacosSysV) {
                full << "\n.section __TEXT,__cstring,cstring_literals\n";
            } else if (abi_ == TargetABI::WindowsX64) {
                full << "\n.section .rdata,\"dr\"\n";
            } else {
                full << "\n.section .rodata\n";
            }
            for (const auto& s : str_lits_) {
                full << s.label << ":\n    .asciz \"";
                for (unsigned char c : s.value) {
                    if (c == '\\')      full << "\\\\";
                    else if (c == '"')  full << "\\\"";
                    else if (c == '\n') full << "\\n";
                    else if (c == '\r') full << "\\r";
                    else if (c == '\t') full << "\\t";
                    else if (c < 32 || c >= 127) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\%03o", c);
                        full << buf;
                    } else {
                        full << static_cast<char>(c);
                    }
                }
                full << "\"\n";
            }
        }

        if (!float_lits_.empty()) {
            if (abi_ == TargetABI::MacosSysV) {
                full << "\n.section __TEXT,__const\n";
            } else if (abi_ == TargetABI::WindowsX64) {
                full << "\n.section .rdata,\"dr\"\n";
            } else {
                full << "\n.section .rodata\n";
            }
            full << "    .balign 16\n";
            for (const auto& fl : float_lits_) {
                full << "    .balign 16\n";
                full << fl.label << ":\n";
                if (fl.is_f64) {
                    full << "    .quad 0x" << std::hex << fl.bits << std::dec << "\n";
                    full << "    .quad 0\n";
                } else {
                    full << "    .long 0x" << std::hex << static_cast<uint32_t>(fl.bits) << std::dec << "\n";
                    full << "    .long 0, 0, 0\n";
                }
            }
        }
    }

    void emit_global_data_sections(std::ostringstream& full) const {
        if (!rodata_blobs_.empty()) {
            full << (abi_ == TargetABI::WindowsX64 ? "\n    .section .rdata,\"dr\"\n" : "\n    .section .rodata\n");
            for (const auto& b : rodata_blobs_) {
                full << "    .align 16\n" << b.label << ":\n";
                for (size_t i = 0; i < b.bytes.size(); i += 16) {
                    full << "    .byte ";
                    const size_t end = std::min(b.bytes.size(), i + 16);
                    for (size_t j = i; j < end; ++j) {
                        if (j > i) full << ", ";
                        full << static_cast<int>(b.bytes[j]);
                    }
                    full << "\n";
                }
            }
        }
        for (const auto& c : mod_.constants) {
            if (c.section_name.empty() && !c.is_exported && !c.is_mutable) {
                continue;
            }
            const std::string sym = c.is_exported ? c.name : mangle_sym(c.name);
            if (!c.section_name.empty()) {
                if (abi_ == TargetABI::LinuxSysV) {
                    full << "\n    .section " << c.section_name
                         << (c.is_mutable ? ",\"aw\",@progbits\n" : ",\"a\",@progbits\n");
                } else {
                    full << "\n    .section " << c.section_name << "\n";
                }
            } else if (c.is_mutable) {
                full << "\n    .data\n";
            } else {
                full << (abi_ == TargetABI::WindowsX64 ? "\n    .section .rdata,\"dr\"\n" : "\n    .section .rodata\n");
            }
            if (c.is_exported) {
                full << "    .globl " << sym << "\n";
            }
            full << sym << ":\n";
            if (c.value && c.value->kind == Expr::Kind::StrLit) {
                full << "    .asciz \"";
                for (unsigned char ch : c.value->str_val) {
                    if (ch == '\\')      full << "\\\\";
                    else if (ch == '"')  full << "\\\"";
                    else if (ch == '\n') full << "\\n";
                    else if (ch == '\r') full << "\\r";
                    else if (ch == '\t') full << "\\t";
                    else                 full << static_cast<char>(ch);
                }
                full << "\"\n";
            } else {
                const int64_t sz = c.has_explicit_type ? c.type.size_bytes() : 8;
                const int64_t iv = (c.value && c.value->kind == Expr::Kind::IntLit) ? c.value->int_val
                                 : ((c.value && c.value->kind == Expr::Kind::BoolLit) ? (c.value->bool_val ? 1 : 0) : 0);
                if (sz == 1)      full << "    .byte " << iv << "\n";
                else if (sz == 2) full << "    .word " << iv << "\n";
                else if (sz == 4) full << "    .long " << iv << "\n";
                else              full << "    .quad " << iv << "\n";
            }
        }
    }

    void emit_text_header(std::ostringstream& full) const {
        if (abi_ == TargetABI::MacosSysV) {
            full << "\n.section __TEXT,__text,regular,pure_instructions\n";
        } else {
            full << "\n.text\n";
        }
    }
};

bool executable_on_path(const std::string& exe_name) {
#if defined(_WIN32)
    const std::string cmd = "where " + exe_name + " >nul 2>nul";
#else
    const std::string cmd = "command -v " + exe_name + " >/dev/null 2>&1";
#endif
    return std::system(cmd.c_str()) == 0;
}

int run_shell(const std::string& cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}

} // namespace

bool Codegen::parse_file(const std::string& path,
                         const std::vector<std::string>& include_dirs,
                         ModuleAST& out_module,
                         std::string& out_error) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        out_error = "Cannot open source file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    out_module.name = fs::path(path).stem().string();
    return parse_source(ss.str(), path, include_dirs, out_module, out_error);
}

bool Codegen::parse_source(const std::string& source,
                           const std::string& filename,
                           const std::vector<std::string>& include_dirs,
                           ModuleAST& out_module,
                           std::string& out_error) {
    out_module.filename = filename;
    if (!out_module.diag) {
        out_module.diag = std::make_shared<DiagnosticEngine>();
    }
    out_module.diag->register_source(filename, source);

    std::vector<Token> tokens;
    if (!lex_source(source, tokens, out_error, filename, out_module.diag.get())) {
        return false;
    }
    std::unordered_set<std::string> visited;
    std::error_code ec;
    const auto canon = fs::weakly_canonical(filename, ec);
    if (!ec) {
        visited.insert(canon.string());
    }
    Parser parser(std::move(tokens), filename, include_dirs, visited);
    return parser.parse_module(out_module, out_error);
}

bool Codegen::emit_assembly(const ModuleAST& module,
                            const CodegenOptions& opts,
                            std::string& out_asm,
                            std::string& out_error) {
    X64Emitter emitter(module, opts);
    return emitter.emit(out_asm, out_error);
}

bool Codegen::assemble_object(const std::string& asm_path,
                              const std::string& obj_path,
                              const CodegenOptions& opts,
                              std::string& out_error) {
    const std::string driver = find_cross_toolchain(opts.compiler_driver);
    if (driver.empty()) {
        out_error = "No assembler/toolchain found on PATH (expected 'zig' or 'clang')";
        return false;
    }

    std::ostringstream cmd;
    if (driver == "zig" || fs::path(driver).stem() == "zig") {
        cmd << "\"" << driver << "\" cc -target " << zig_target_triple(opts.target)
            << " -c \"" << asm_path << "\" -o \"" << obj_path << "\"";
    } else {
        cmd << "\"" << driver << "\" -target " << clang_target_triple(opts.target)
            << " -c \"" << asm_path << "\" -o \"" << obj_path << "\"";
    }

    const int rc = run_shell(cmd.str());
    if (rc != 0) {
        out_error = "Object assembly failed (exit " + std::to_string(rc) + "): " + cmd.str();
        return false;
    }
    return true;
}

bool Codegen::package_f1xlib(const std::string& obj_path,
                             const std::string& f1xlib_path,
                             const CodegenOptions& opts,
                             std::string& out_error) {
    const std::string driver = find_cross_toolchain(opts.compiler_driver);
    std::ostringstream cmd;
    if (driver == "zig" || fs::path(driver).stem() == "zig") {
        cmd << "\"" << driver << "\" ar rcs \"" << f1xlib_path << "\" \"" << obj_path << "\"";
    } else if (executable_on_path("llvm-ar")) {
        cmd << "llvm-ar rcs \"" << f1xlib_path << "\" \"" << obj_path << "\"";
    } else if (executable_on_path("ar")) {
        cmd << "ar rcs \"" << f1xlib_path << "\" \"" << obj_path << "\"";
    } else {
        out_error = "No archiver (zig ar / llvm-ar / ar) found to package .f1xlib";
        return false;
    }

    std::error_code ec;
    fs::remove(f1xlib_path, ec);
    const int rc = run_shell(cmd.str());
    if (rc != 0) {
        out_error = "Failed to package .f1xlib (exit " + std::to_string(rc) + ")";
        return false;
    }
    return true;
}

TargetABI Codegen::abi_for_target(TargetPlatform target) {
    switch (target) {
        case TargetPlatform::LinuxX64:   return TargetABI::LinuxSysV;
        case TargetPlatform::WindowsX64: return TargetABI::WindowsX64;
        case TargetPlatform::MacosX64:   return TargetABI::MacosSysV;
    }
    return TargetABI::LinuxSysV;
}

std::string Codegen::zig_target_triple(TargetPlatform target) {
    switch (target) {
        case TargetPlatform::LinuxX64:   return "x86_64-linux-gnu";
        case TargetPlatform::WindowsX64: return "x86_64-windows-gnu";
        case TargetPlatform::MacosX64:   return "x86_64-macos";
    }
    return "x86_64-linux-gnu";
}

std::string Codegen::clang_target_triple(TargetPlatform target) {
    switch (target) {
        case TargetPlatform::LinuxX64:   return "x86_64-pc-linux-gnu";
        case TargetPlatform::WindowsX64: return "x86_64-w64-mingw32";
        case TargetPlatform::MacosX64:   return "x86_64-apple-darwin";
    }
    return "x86_64-pc-linux-gnu";
}

std::string Codegen::object_extension(TargetPlatform target) {
    return (target == TargetPlatform::WindowsX64) ? ".obj" : ".o";
}

std::string Codegen::executable_extension(TargetPlatform target) {
    return (target == TargetPlatform::WindowsX64) ? ".exe" : "";
}

std::string Codegen::find_cross_toolchain(const std::string& preferred) {
    if (!preferred.empty()) {
        return preferred;
    }
    if (executable_on_path("zig"))     return "zig";
    if (executable_on_path("clang++")) return "clang++";
    if (executable_on_path("clang"))   return "clang";
    if (executable_on_path("g++"))     return "g++";
    return "";
}

} // namespace f1ux
