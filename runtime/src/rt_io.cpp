#include "f1ux_runtime.h"

#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sys/stat.h>
#include <string>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
#endif

struct F1uxFile {
    FILE* handle;
};

namespace {

const char* mode_to_cstr(F1uxFileMode mode) {    switch (mode) {
        case F1UX_FILE_READ:      return "r";
        case F1UX_FILE_WRITE:     return "w";
        case F1UX_FILE_APPEND:    return "a";
        case F1UX_FILE_READ_BIN:  return "rb";
        case F1UX_FILE_WRITE_BIN: return "wb";
        default:                  return "rb";
    }
}

int64_t seek_64(FILE* f, int64_t offset, int origin) {
#if defined(_WIN32)
    return _fseeki64(f, offset, origin);
#else
    return fseeko(f, static_cast<off_t>(offset), origin);
#endif
}

int64_t tell_64(FILE* f) {
#if defined(_WIN32)
    return _ftelli64(f);
#else
    return static_cast<int64_t>(ftello(f));
#endif
}

} // namespace

extern "C" {

void f1ux_print_str(F1uxStr s) {
    if (s.data && s.len > 0) {
        std::fwrite(s.data, 1, static_cast<size_t>(s.len), stdout);
    }
}

void f1ux_println_str(F1uxStr s) {
    f1ux_print_str(s);
    std::putchar('\n');
}

void f1ux_print_cstr(const char* s) {
    if (s) {
        std::fputs(s, stdout);
    }
}

void f1ux_print_i64(int64_t value) {
    std::printf("%" PRId64, value);
}

void f1ux_print_f64(double value) {
    std::printf("%g", value);
}

void f1ux_print_bool(bool value) {
    std::fputs(value ? "true" : "false", stdout);
}

void f1ux_print_newline(void) {
    std::putchar('\n');
}

F1uxStr f1ux_str_from_cstr(const char* cstr) {
    if (!cstr) {
        return {nullptr, 0};
    }
    return {cstr, static_cast<int64_t>(std::strlen(cstr))};
}

F1uxStr f1ux_str_concat(F1uxArena* arena, F1uxStr a, F1uxStr b) {
    const int64_t len_a     = (a.data && a.len > 0) ? a.len : 0;
    const int64_t len_b     = (b.data && b.len > 0) ? b.len : 0;
    const int64_t total_len = len_a + len_b;

    char* buf = nullptr;
    if (arena) {
        buf = static_cast<char*>(f1ux_arena_alloc_aligned(arena, static_cast<size_t>(total_len) + 1u, 16));
    } else {
        buf = static_cast<char*>(std::malloc(static_cast<size_t>(total_len) + 1u));
    }
    if (!buf) {
        return {nullptr, 0};
    }

    if (len_a > 0) {
        std::memcpy(buf, a.data, static_cast<size_t>(len_a));
    }
    if (len_b > 0) {
        std::memcpy(buf + len_a, b.data, static_cast<size_t>(len_b));
    }
    buf[total_len] = '\0';
    return {buf, total_len};
}

bool f1ux_str_eq(F1uxStr a, F1uxStr b) {
    if (a.len != b.len) {
        return false;
    }
    if (a.len <= 0) {
        return true;
    }
    if (!a.data || !b.data) {
        return a.data == b.data;
    }
    return std::memcmp(a.data, b.data, static_cast<size_t>(a.len)) == 0;
}

F1uxFile* f1ux_file_open(const char* path, F1uxFileMode mode) {
    if (!path || !*path) {
        return nullptr;
    }
    FILE* handle = std::fopen(path, mode_to_cstr(mode));
    if (!handle) {
        return nullptr;
    }
    auto* file = static_cast<F1uxFile*>(std::malloc(sizeof(F1uxFile)));
    if (!file) {
        std::fclose(handle);
        return nullptr;
    }
    file->handle = handle;
    return file;
}

void f1ux_file_close(F1uxFile* file) {
    if (!file) {
        return;
    }
    if (file->handle) {
        std::fclose(file->handle);
        file->handle = nullptr;
    }
    std::free(file);
}

int64_t f1ux_file_read(F1uxFile* file, void* buffer, int64_t size_bytes) {
    if (!file || !file->handle || !buffer || size_bytes <= 0) {
        return 0;
    }
    const size_t n = std::fread(buffer, 1, static_cast<size_t>(size_bytes), file->handle);
    return static_cast<int64_t>(n);
}

int64_t f1ux_file_write(F1uxFile* file, const void* buffer, int64_t size_bytes) {
    if (!file || !file->handle || !buffer || size_bytes <= 0) {
        return 0;
    }
    const size_t n = std::fwrite(buffer, 1, static_cast<size_t>(size_bytes), file->handle);
    return static_cast<int64_t>(n);
}

int64_t f1ux_file_size(F1uxFile* file) {
    if (!file || !file->handle) {
        return -1;
    }
    const int64_t cur = tell_64(file->handle);
    if (cur < 0 || seek_64(file->handle, 0, SEEK_END) != 0) {
        return -1;
    }
    const int64_t sz = tell_64(file->handle);
    seek_64(file->handle, cur, SEEK_SET);
    return sz;
}

bool f1ux_file_seek(F1uxFile* file, int64_t offset, int32_t origin) {
    if (!file || !file->handle) {
        return false;
    }
    return seek_64(file->handle, offset, origin) == 0;
}

bool f1ux_file_exists(const char* path) {
    if (!path || !*path) {
        return false;
    }
#if defined(_WIN32)
    struct _stat64 st{};
    return _stat64(path, &st) == 0;
#else
    struct stat st{};
    return stat(path, &st) == 0;
#endif
}

F1uxStr f1ux_read_entire_file(const char* path, F1uxArena* arena) {
    F1uxFile* f = f1ux_file_open(path, F1UX_FILE_READ_BIN);
    if (!f) {
        return {nullptr, 0};
    }

    const int64_t sz = f1ux_file_size(f);
    if (sz < 0) {
        f1ux_file_close(f);
        return {nullptr, 0};
    }

    char* buf = nullptr;
    if (arena) {
        buf = static_cast<char*>(f1ux_arena_alloc_aligned(arena, static_cast<size_t>(sz) + 1u, 16));
    } else {
        buf = static_cast<char*>(std::malloc(static_cast<size_t>(sz) + 1u));
    }
    if (!buf) {
        f1ux_file_close(f);
        return {nullptr, 0};
    }

    int64_t read_total = 0;
    while (read_total < sz) {
        const int64_t chunk = f1ux_file_read(f, buf + read_total, sz - read_total);
        if (chunk <= 0) {
            break;
        }
        read_total += chunk;
    }
    buf[read_total] = '\0';
    f1ux_file_close(f);
    return {buf, read_total};
}

bool f1ux_write_entire_file(const char* path, const void* data, int64_t size_bytes) {
    if (!path || (!data && size_bytes > 0)) {
        return false;
    }
    F1uxFile* f = f1ux_file_open(path, F1UX_FILE_WRITE_BIN);
    if (!f) {
        return false;
    }
    const int64_t written = (size_bytes > 0) ? f1ux_file_write(f, data, size_bytes) : 0;
    f1ux_file_close(f);
    return written == size_bytes;
}

int32_t f1ux_run_command(const char* command) {
    if (!command || !*command) {
        return -1;
    }
    const int rc = std::system(command);
    return static_cast<int32_t>(rc);
}

int32_t f1ux_run_command_quiet(const char* command) {
    if (!command || !*command) {
        return -1;
    }
#if defined(_WIN32)
    STARTUPINFOA si{};
    si.cb          = sizeof(si);
    si.dwFlags     = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;
    PROCESS_INFORMATION pi{};
    const std::string cmdline = std::string("cmd.exe /C ") + command;
    std::vector<char> mutable_cmd(cmdline.begin(), cmdline.end());
    mutable_cmd.push_back('\0');
    if (!CreateProcessA(nullptr, mutable_cmd.data(), nullptr, nullptr, FALSE,
                        CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
        return -1;
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int32_t>(code);
#else
    const int rc = std::system(command);
    return static_cast<int32_t>(rc);
#endif
}

void f1ux_free_file_str(F1uxStr s) {
    if (s.data) {
        std::free(const_cast<char*>(s.data));
    }
}

namespace {

void print_prompt_if_any(const char* prompt) {
    if (prompt && *prompt) {
        std::fputs(prompt, stdout);
        std::fflush(stdout);
    }
}

F1uxStr make_heap_str(const std::string& s) {
    char* buf = static_cast<char*>(std::malloc(s.size() + 1));
    if (!buf) {
        return {nullptr, 0};
    }
    if (!s.empty()) {
        std::memcpy(buf, s.data(), s.size());
    }
    buf[s.size()] = '\0';
    return {buf, static_cast<int64_t>(s.size())};
}

bool read_next_token(std::string& out) {
    out.clear();
    int ch = std::fgetc(stdin);
    while (ch != EOF && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f')) {
        ch = std::fgetc(stdin);
    }
    if (ch == EOF) {
        return false;
    }
    while (ch != EOF && ch != ' ' && ch != '\t' && ch != '\r' && ch != '\n' && ch != '\v' && ch != '\f') {
        out.push_back(static_cast<char>(ch));
        ch = std::fgetc(stdin);
    }
    if (ch != EOF) {
        std::ungetc(ch, stdin);
    }
    return !out.empty();
}

} // namespace

F1uxStr f1ux_io_input(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string line;
    int ch = std::fgetc(stdin);
    while (ch != EOF && ch != '\n') {
        if (ch != '\r') {
            line.push_back(static_cast<char>(ch));
        }
        ch = std::fgetc(stdin);
    }
    return make_heap_str(line);
}

F1uxStr f1ux_io_input_word(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string tok;
    read_next_token(tok);
    return make_heap_str(tok);
}

int32_t f1ux_io_input_i32(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string tok;
    if (!read_next_token(tok)) return 0;
    return static_cast<int32_t>(std::strtol(tok.c_str(), nullptr, 10));
}

int64_t f1ux_io_input_i64(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string tok;
    if (!read_next_token(tok)) return 0;
    return static_cast<int64_t>(std::strtoll(tok.c_str(), nullptr, 10));
}

float f1ux_io_input_f32(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string tok;
    if (!read_next_token(tok)) return 0.0f;
    return std::strtof(tok.c_str(), nullptr);
}

double f1ux_io_input_f64(const char* prompt) {
    print_prompt_if_any(prompt);
    std::string tok;
    if (!read_next_token(tok)) return 0.0;
    return std::strtod(tok.c_str(), nullptr);
}

bool f1ux_io_has_next(void) {
    int ch = std::fgetc(stdin);
    while (ch != EOF && (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' || ch == '\v' || ch == '\f')) {
        ch = std::fgetc(stdin);
    }
    if (ch == EOF) {
        return false;
    }
    std::ungetc(ch, stdin);
    return true;
}

bool f1ux_io_mkdir(const char* path) {
    if (!path || !*path) return false;
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path), ec);
    return !ec;
}

bool f1ux_io_is_dir(const char* path) {
    if (!path || !*path) return false;
    std::error_code ec;
    return std::filesystem::is_directory(std::filesystem::path(path), ec);
}

bool f1ux_io_remove(const char* path) {
    if (!path || !*path) return false;
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(path), ec);
    return !ec;
}

bool f1ux_io_copy_file(const char* src, const char* dst) {
    if (!src || !*src || !dst || !*dst) return false;
    std::error_code ec;
    return std::filesystem::copy_file(
        std::filesystem::path(src),
        std::filesystem::path(dst),
        std::filesystem::copy_options::overwrite_existing,
        ec);
}

F1uxSlice f1ux_io_list_dir(const char* path, F1uxArena* arena) {
    if (!path || !*path) return {nullptr, 0};
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(path), ec)) {
        names.push_back(entry.path().filename().string());
    }
    if (ec || names.empty()) return {nullptr, 0};

    const size_t arr_bytes = names.size() * sizeof(F1uxStr);
    F1uxStr* out = arena
        ? static_cast<F1uxStr*>(f1ux_arena_alloc_aligned(arena, arr_bytes, 8))
        : static_cast<F1uxStr*>(std::malloc(arr_bytes));
    if (!out) return {nullptr, 0};

    for (size_t i = 0; i < names.size(); ++i) {
        const size_t slen = names[i].size();
        char* buf = arena
            ? static_cast<char*>(f1ux_arena_alloc_aligned(arena, slen + 1, 1))
            : static_cast<char*>(std::malloc(slen + 1));
        if (!buf) {
            out[i] = {nullptr, 0};
            continue;
        }
        std::memcpy(buf, names[i].data(), slen);
        buf[slen] = '\0';
        out[i] = {buf, static_cast<int64_t>(slen)};
    }
    return {out, static_cast<int64_t>(names.size())};
}

static bool has_unsafe_quote(const char* s) {
    if (!s) return true;
    for (const char* p = s; *p; ++p) {
        if (*p == '"' || *p == '\n' || *p == '\r') return true;
    }
    return false;
}

bool f1ux_archive_extract(const char* archive_path, const char* dest_dir) {
    if (!archive_path || !*archive_path || !dest_dir || !*dest_dir) return false;
    if (has_unsafe_quote(archive_path) || has_unsafe_quote(dest_dir)) return false;
    f1ux_io_mkdir(dest_dir);
    std::string cmd = std::string("tar -xf \"") + archive_path + "\" -C \"" + dest_dir + "\"";
    return f1ux_run_command_quiet(cmd.c_str()) == 0;
}

bool f1ux_archive_pack(const char* src_dir, const char* archive_path) {
    if (!src_dir || !*src_dir || !archive_path || !*archive_path) return false;
    if (has_unsafe_quote(src_dir) || has_unsafe_quote(archive_path)) return false;
    const std::string ap(archive_path);
    std::string cmd;
    if (ap.size() >= 7 && ap.substr(ap.size() - 7) == ".tar.gz") {
        cmd = std::string("tar -czf \"") + archive_path + "\" -C \"" + src_dir + "\" .";
    } else if (ap.size() >= 4 && ap.substr(ap.size() - 4) == ".tgz") {
        cmd = std::string("tar -czf \"") + archive_path + "\" -C \"" + src_dir + "\" .";
    } else {
        cmd = std::string("tar -a -cf \"") + archive_path + "\" -C \"" + src_dir + "\" .";
    }
    return f1ux_run_command_quiet(cmd.c_str()) == 0;
}

} // extern "C"
