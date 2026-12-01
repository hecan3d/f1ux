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
#else
    #include <cerrno>
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <sys/wait.h>
    #include <unistd.h>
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

F1uxMappedFile* f1ux_mmap_open(const char* path) {
    if (!path || !*path) {
        return nullptr;
    }
#if defined(_WIN32)
    HANDLE hFile = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hFile == INVALID_HANDLE_VALUE) {
        return nullptr;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(hFile, &li) || li.QuadPart < 0) {
        CloseHandle(hFile);
        return nullptr;
    }
    const int64_t size = static_cast<int64_t>(li.QuadPart);
    if (size == 0) {
        auto* mf = static_cast<F1uxMappedFile*>(std::calloc(1, sizeof(F1uxMappedFile)));
        if (!mf) { CloseHandle(hFile); return nullptr; }
        mf->_impl_file = static_cast<void*>(hFile);
        return mf;
    }
    HANDLE hMap = CreateFileMappingA(hFile, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hMap) {
        CloseHandle(hFile);
        return nullptr;
    }
    void* view = MapViewOfFile(hMap, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(hMap);
        CloseHandle(hFile);
        return nullptr;
    }
    auto* mf = static_cast<F1uxMappedFile*>(std::calloc(1, sizeof(F1uxMappedFile)));
    if (!mf) {
        UnmapViewOfFile(view);
        CloseHandle(hMap);
        CloseHandle(hFile);
        return nullptr;
    }
    mf->data = static_cast<const uint8_t*>(view);
    mf->size = size;
    mf->_impl_file = static_cast<void*>(hFile);
    mf->_impl_map  = static_cast<void*>(hMap);
    return mf;
#else
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        return nullptr;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 0) {
        ::close(fd);
        return nullptr;
    }
    const int64_t size = static_cast<int64_t>(st.st_size);
    if (size == 0) {
        auto* mf = static_cast<F1uxMappedFile*>(std::calloc(1, sizeof(F1uxMappedFile)));
        if (!mf) { ::close(fd); return nullptr; }
        mf->_impl_file = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
        return mf;
    }
    void* view = ::mmap(nullptr, static_cast<size_t>(size), PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        return nullptr;
    }
    auto* mf = static_cast<F1uxMappedFile*>(std::calloc(1, sizeof(F1uxMappedFile)));
    if (!mf) {
        ::munmap(view, static_cast<size_t>(size));
        ::close(fd);
        return nullptr;
    }
    mf->data = static_cast<const uint8_t*>(view);
    mf->size = size;
    mf->_impl_file = reinterpret_cast<void*>(static_cast<intptr_t>(fd));
    return mf;
#endif
}

void f1ux_mmap_close(F1uxMappedFile* mf) {
    if (!mf) return;
#if defined(_WIN32)
    if (mf->data) UnmapViewOfFile(mf->data);
    if (mf->_impl_map) CloseHandle(static_cast<HANDLE>(mf->_impl_map));
    if (mf->_impl_file) CloseHandle(static_cast<HANDLE>(mf->_impl_file));
#else
    if (mf->data && mf->size > 0) {
        ::munmap(const_cast<uint8_t*>(mf->data), static_cast<size_t>(mf->size));
    }
    int fd = static_cast<int>(reinterpret_cast<intptr_t>(mf->_impl_file));
    if (fd >= 0) ::close(fd);
#endif
    std::free(mf);
}

const void* f1ux_mmap_data(const F1uxMappedFile* mf) {
    return mf ? static_cast<const void*>(mf->data) : nullptr;
}

int64_t f1ux_mmap_size(const F1uxMappedFile* mf) {
    return mf ? mf->size : 0;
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

namespace {

thread_local std::string g_last_error_str;

} // namespace

void f1ux_set_last_error(const char* msg) {
    g_last_error_str = msg ? msg : "";
}

F1uxStr f1ux_last_error(void) {
    if (g_last_error_str.empty()) return {"", 0};
    const size_t n = g_last_error_str.size();
    char* buf = static_cast<char*>(std::malloc(n + 1));
    if (!buf) return {"", 0};
    std::memcpy(buf, g_last_error_str.data(), n);
    buf[n] = '\0';
    return {buf, static_cast<int64_t>(n)};
}

bool f1ux_io_mkdir(const char* path) {
    if (!path || !*path) { f1ux_set_last_error("io.mkdir: empty path"); return false; }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path), ec);
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return false; }
    return true;
}

bool f1ux_io_is_dir(const char* path) {
    if (!path || !*path) return false;
    std::error_code ec;
    return std::filesystem::is_directory(std::filesystem::path(path), ec);
}

bool f1ux_io_remove(const char* path) {
    if (!path || !*path) { f1ux_set_last_error("io.remove: empty path"); return false; }
    std::error_code ec;
    const bool ok = std::filesystem::remove(std::filesystem::path(path), ec);
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return false; }
    return ok;
}

static bool path_is_strictly_inside(const std::filesystem::path& child,
                                    const std::filesystem::path& parent) {
    std::error_code ec;
    const auto c_norm = std::filesystem::weakly_canonical(child, ec);
    if (ec) return false;
    const auto p_norm = std::filesystem::weakly_canonical(parent, ec);
    if (ec) return false;
    if (c_norm == p_norm) return false;
    auto it_p = p_norm.begin();
    auto it_c = c_norm.begin();
    for (; it_p != p_norm.end(); ++it_p, ++it_c) {
        if (it_c == c_norm.end() || *it_p != *it_c) return false;
    }
    return it_c != c_norm.end();
}

bool f1ux_io_remove_tree_in(const char* root_dir, const char* path) {
    if (!root_dir || !*root_dir || !path || !*path) {
        f1ux_set_last_error("io.remove_tree_in: empty path");
        return false;
    }
    const std::string pstr(path);
    if (pstr.find("..") != std::string::npos) {
        f1ux_set_last_error("io.remove_tree_in: '..' is forbidden");
        return false;
    }
    const std::filesystem::path root_p(root_dir);
    const std::filesystem::path target_p(pstr);
    if (!path_is_strictly_inside(target_p, root_p)) {
        f1ux_set_last_error("io.remove_tree_in: target escapes root_dir");
        return false;
    }
    std::error_code ec;
    std::filesystem::remove_all(target_p, ec);
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return false; }
    return true;
}

bool f1ux_io_remove_tree(const char* path) {
    if (!path || !*path) { f1ux_set_last_error("io.remove_tree: empty path"); return false; }
    const std::string pstr(path);
    if (pstr.find("..") != std::string::npos) {
        f1ux_set_last_error("io.remove_tree: '..' is forbidden");
        return false;
    }
    const std::filesystem::path p(pstr);
    if (p.is_absolute()) {
        f1ux_set_last_error("io.remove_tree: absolute path refused (use io.remove_tree_in for explicit root)");
        return false;
    }
    std::error_code ec;
    const auto cwd = std::filesystem::current_path(ec);
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return false; }
    if (!path_is_strictly_inside(cwd / p, cwd)) {
        f1ux_set_last_error("io.remove_tree: target escapes working directory");
        return false;
    }
    std::filesystem::remove_all(cwd / p, ec);
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return false; }
    return true;
}

bool f1ux_io_copy_file(const char* src, const char* dst) {
    if (!src || !*src || !dst || !*dst) { f1ux_set_last_error("io.copy_file: empty path"); return false; }
    std::error_code ec;
    const bool ok = std::filesystem::copy_file(
        std::filesystem::path(src),
        std::filesystem::path(dst),
        std::filesystem::copy_options::overwrite_existing,
        ec);
    if (!ok) f1ux_set_last_error(ec ? ec.message().c_str() : "io.copy_file failed");
    return ok;
}

F1uxSlice f1ux_io_list_dir(const char* path, F1uxArena* arena) {
    if (!path || !*path) { f1ux_set_last_error("io.list_dir: empty path"); return {nullptr, 0}; }
    std::error_code ec;
    std::vector<std::string> names;
    for (const auto& entry : std::filesystem::directory_iterator(std::filesystem::path(path), ec)) {
        names.push_back(entry.path().filename().string());
    }
    if (ec) { f1ux_set_last_error(ec.message().c_str()); return {nullptr, 0}; }
    if (names.empty()) return {nullptr, 0};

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

namespace {

inline uint32_t sha_rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

void sha256_transform(uint32_t state[8], const uint8_t block[64]) {
    static const uint32_t k[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[i * 4]) << 24) |
               (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
               (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
               static_cast<uint32_t>(block[i * 4 + 3]);
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = sha_rotr(w[i - 15], 7) ^ sha_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = sha_rotr(w[i - 2], 17) ^ sha_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = sha_rotr(e, 6) ^ sha_rotr(e, 11) ^ sha_rotr(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + S1 + ch + k[i] + w[i];
        const uint32_t S0 = sha_rotr(a, 2) ^ sha_rotr(a, 13) ^ sha_rotr(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

bool is_safe_archive_entry(const std::string& entry) {
    if (entry.empty()) return true;
    for (unsigned char ch : entry) {
        if (ch < 0x20u) return false;
    }
    if (entry[0] == '/' || entry[0] == '\\' || entry[0] == '~') return false;
    if (entry.size() >= 2 && entry[1] == ':') return false;
    size_t start = 0;
    while (start < entry.size()) {
        size_t end = entry.find_first_of("/\\", start);
        if (end == std::string::npos) end = entry.size();
        const std::string seg = entry.substr(start, end - start);
        if (seg == "..") return false;
        start = end + 1;
    }
    return true;
}

/* Spawn subprocess directly WITHOUT shell (no cmd.exe / /bin/sh) */
int run_process_argv(const std::vector<std::string>& args, std::string* out_stdout, bool* out_not_found) {
    if (out_not_found) *out_not_found = false;
    if (out_stdout) out_stdout->clear();
    if (args.empty()) return -1;

#if defined(_WIN32)
    auto quote_win32 = [](const std::string& s) {
        std::string r = "\"";
        for (size_t i = 0; i < s.size(); ++i) {
            size_t bs = 0;
            while (i < s.size() && s[i] == '\\') { ++bs; ++i; }
            if (i == s.size()) {
                r.append(bs * 2, '\\');
                break;
            }
            if (s[i] == '"') {
                r.append(bs * 2 + 1, '\\');
                r.push_back('"');
            } else {
                r.append(bs, '\\');
                r.push_back(s[i]);
            }
        }
        r.push_back('"');
        return r;
    };
    std::string exe_name = args[0];
    if (exe_name == "tar" || exe_name == "tar.exe") {
        char sys_dir[MAX_PATH] = {};
        const UINT n = GetSystemDirectoryA(sys_dir, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            exe_name = std::string(sys_dir) + "\\tar.exe";
        }
    }
    std::string cmdline = quote_win32(exe_name);
    for (size_t i = 1; i < args.size(); ++i) {
        cmdline.push_back(' ');
        cmdline += quote_win32(args[i]);
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE hRead = nullptr, hWrite = nullptr;
    if (out_stdout) {
        if (!CreatePipe(&hRead, &hWrite, &sa, 0)) return -1;
        SetHandleInformation(hRead, HANDLE_FLAG_INHERIT, 0);
    }

    STARTUPINFOA si{};
    si.cb          = sizeof(si);
    si.dwFlags     = STARTF_USESHOWWINDOW | (out_stdout ? STARTF_USESTDHANDLES : 0);
    si.wShowWindow = SW_HIDE;
    if (out_stdout) {
        si.hStdOutput = hWrite;
        si.hStdError  = hWrite;
        si.hStdInput  = GetStdHandle(STD_INPUT_HANDLE);
    }
    PROCESS_INFORMATION pi{};
    std::vector<char> mut(cmdline.begin(), cmdline.end());
    mut.push_back('\0');

    const BOOL ok = CreateProcessA(exe_name.c_str(), mut.data(), nullptr, nullptr,
                                   out_stdout ? TRUE : FALSE, CREATE_NO_WINDOW,
                                   nullptr, nullptr, &si, &pi);
    if (hWrite) CloseHandle(hWrite);
    if (!ok) {
        if (GetLastError() == ERROR_FILE_NOT_FOUND && out_not_found) *out_not_found = true;
        if (hRead) CloseHandle(hRead);
        return -1;
    }
    if (out_stdout && hRead) {
        char buf[4096];
        DWORD rd = 0;
        while (ReadFile(hRead, buf, sizeof(buf), &rd, nullptr) && rd > 0) {
            out_stdout->append(buf, rd);
        }
        CloseHandle(hRead);
    }
    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(code);
#else
    int pipefd[2] = {-1, -1};
    if (out_stdout && pipe(pipefd) != 0) return -1;

    pid_t pid = fork();
    if (pid < 0) {
        if (pipefd[0] >= 0) { close(pipefd[0]); close(pipefd[1]); }
        return -1;
    }
    if (pid == 0) {
        if (out_stdout) {
            close(pipefd[0]);
            dup2(pipefd[1], STDOUT_FILENO);
            dup2(pipefd[1], STDERR_FILENO);
            close(pipefd[1]);
        }
        std::vector<char*> cargs;
        cargs.reserve(args.size() + 1);
        for (const auto& a : args) cargs.push_back(const_cast<char*>(a.c_str()));
        cargs.push_back(nullptr);
        execvp(cargs[0], cargs.data());
        _exit(errno == ENOENT ? 127 : 126);
    }
    if (out_stdout) {
        close(pipefd[1]);
        char buf[4096];
        ssize_t rd = 0;
        while ((rd = read(pipefd[0], buf, sizeof(buf))) > 0) {
            out_stdout->append(buf, static_cast<size_t>(rd));
        }
        close(pipefd[0]);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) {
        const int code = WEXITSTATUS(status);
        if (code == 127 && out_not_found) *out_not_found = true;
        return code;
    }
    return -1;
#endif
}

bool parse_tar_tv_size(const std::string& line, uint64_t& out_size) {
    /* bsdtar/GNU tar -tvf columns: perms links owner/group size date time name */
    size_t i = 0;
    const size_t n = line.size();
    for (int col = 0; col < 4; ++col) {
        while (i < n && line[i] != ' ' && line[i] != '\t') ++i;
        while (i < n && (line[i] == ' ' || line[i] == '\t')) ++i;
        if (col == 1 && i < n && line.find("->", i) != std::string::npos) {
            /* keep scanning */
        }
    }
    /* In bsdtar/GNU tar: col 0=perms, 1=links, 2=owner, 3=group(or size if combined), check digits */
    std::vector<std::string> toks;
    size_t p = 0;
    while (p < n && toks.size() < 6) {
        while (p < n && (line[p] == ' ' || line[p] == '\t')) ++p;
        if (p >= n) break;
        size_t e = p;
        while (e < n && line[e] != ' ' && line[e] != '\t') ++e;
        toks.push_back(line.substr(p, e - p));
        p = e;
    }
    auto is_num = [](const std::string& s) {
        if (s.empty()) return false;
        for (char c : s) if (c < '0' || c > '9') return false;
        return true;
    };
    /* Size is typically token 2 (GNU owner/group) or token 4 (bsdtar: perms links owner group size) */
    for (size_t idx : {size_t(4), size_t(3), size_t(2)}) {
        if (idx < toks.size() && is_num(toks[idx])) {
            out_size = std::strtoull(toks[idx].c_str(), nullptr, 10);
            return true;
        }
    }
    out_size = 0;
    return true;
}

static F1uxStr sha256_finalize_hex(uint32_t state[8], uint8_t buf[64], size_t buf_len, uint64_t total_bits, F1uxArena* arena) {
    buf[buf_len++] = 0x80;
    if (buf_len > 56) {
        while (buf_len < 64) buf[buf_len++] = 0;
        sha256_transform(state, buf);
        buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) {
        buf[buf_len++] = static_cast<uint8_t>((total_bits >> (i * 8)) & 0xFF);
    }
    sha256_transform(state, buf);

    static const char kHex[] = "0123456789abcdef";
    char* hex = arena
        ? static_cast<char*>(f1ux_arena_alloc_aligned(arena, 65, 1))
        : static_cast<char*>(std::malloc(65));
    if (!hex) return {nullptr, 0};
    for (int i = 0; i < 8; ++i) {
        for (int j = 7; j >= 0; --j) {
            hex[i * 8 + (7 - j)] = kHex[(state[i] >> (j * 4)) & 0xF];
        }
    }
    hex[64] = '\0';
    return {hex, 64};
}

} // namespace

F1uxStr f1ux_io_sha256(const char* path, F1uxArena* arena) {
    if (!path || !*path) { f1ux_set_last_error("io.sha256: empty path"); return {nullptr, 0}; }
    FILE* f = std::fopen(path, "rb");
    if (!f) { f1ux_set_last_error("io.sha256: cannot open file"); return {nullptr, 0}; }

    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64];
    uint64_t total_bits = 0;
    size_t buf_len = 0;
    uint8_t io_chunk[4096];
    size_t rd = 0;
    while ((rd = std::fread(io_chunk, 1, sizeof(io_chunk), f)) > 0) {
        total_bits += static_cast<uint64_t>(rd) * 8ULL;
        size_t off = 0;
        while (off < rd) {
            const size_t take = std::min(64 - buf_len, rd - off);
            std::memcpy(buf + buf_len, io_chunk + off, take);
            buf_len += take;
            off += take;
            if (buf_len == 64) {
                sha256_transform(state, buf);
                buf_len = 0;
            }
        }
    }
    std::fclose(f);

    return sha256_finalize_hex(state, buf, buf_len, total_bits, arena);
}

F1uxStr f1ux_io_sha256_str(F1uxStr s, F1uxArena* arena) {
    uint32_t state[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    uint8_t buf[64];
    size_t len = (s.data && s.len > 0) ? static_cast<size_t>(s.len) : 0;
    uint64_t total_bits = static_cast<uint64_t>(len) * 8ULL;
    size_t buf_len = 0;
    size_t off = 0;
    while (off < len) {
        const size_t take = std::min(64 - buf_len, len - off);
        std::memcpy(buf + buf_len, s.data + off, take);
        buf_len += take;
        off += take;
        if (buf_len == 64) {
            sha256_transform(state, buf);
            buf_len = 0;
        }
    }
    return sha256_finalize_hex(state, buf, buf_len, total_bits, arena);
}

bool f1ux_archive_extract(const char* archive_path, const char* dest_dir) {
    if (!archive_path || !*archive_path || !dest_dir || !*dest_dir) {
        f1ux_set_last_error("archive.extract: empty path");
        return false;
    }

    constexpr size_t   kMaxEntries          = 10000;
    constexpr uint64_t kMaxUncompressedBytes = 256ULL * 1024ULL * 1024ULL; /* 256 MB bomb cap */

    /* 1. Inspect archive with whitelist ('-' regular file or 'd' directory ONLY) */
    std::string tv_out;
    bool not_found = false;
    if (run_process_argv({"tar", "-tvf", archive_path}, &tv_out, &not_found) != 0) {
        f1ux_set_last_error(not_found ? "archive.extract: tar not found in PATH" : "archive.extract: failed to inspect archive");
        return false;
    }

    size_t tv_lines = 0;
    uint64_t total_bytes = 0;
    {
        size_t pos = 0;
        while (pos < tv_out.size()) {
            size_t end = tv_out.find('\n', pos);
            if (end == std::string::npos) end = tv_out.size();
            std::string ln = tv_out.substr(pos, end - pos);
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            pos = end + 1;
            if (ln.empty()) continue;

            if (ln[0] != '-' && ln[0] != 'd') {
                f1ux_set_last_error("archive.extract: only regular files (-) and directories (d) are allowed");
                return false;
            }
            if (++tv_lines > kMaxEntries) {
                f1ux_set_last_error("archive.extract: archive exceeds 10000 entry limit");
                return false;
            }
            uint64_t sz = 0;
            parse_tar_tv_size(ln, sz);
            total_bytes += sz;
            if (total_bytes > kMaxUncompressedBytes) {
                f1ux_set_last_error("archive.extract: uncompressed size exceeds 256 MB limit");
                return false;
            }
        }
    }
    if (tv_lines == 0) {
        f1ux_set_last_error("archive.extract: empty archive");
        return false;
    }

    /* 2. Inspect raw names with tar -tf and verify line count matches & no Zip Slip */
    std::string tf_out;
    if (run_process_argv({"tar", "-tf", archive_path}, &tf_out, &not_found) != 0) {
        f1ux_set_last_error("archive.extract: failed to list archive entries");
        return false;
    }
    size_t tf_lines = 0;
    {
        size_t pos = 0;
        while (pos < tf_out.size()) {
            size_t end = tf_out.find('\n', pos);
            if (end == std::string::npos) end = tf_out.size();
            std::string entry = tf_out.substr(pos, end - pos);
            if (!entry.empty() && entry.back() == '\r') entry.pop_back();
            pos = end + 1;
            if (entry.empty()) continue;
            ++tf_lines;
            if (!is_safe_archive_entry(entry)) {
                f1ux_set_last_error(("archive.extract: Zip Slip path rejected: " + entry).c_str());
                return false;
            }
        }
    }
    if (tf_lines != tv_lines) {
        f1ux_set_last_error("archive.extract: entry count mismatch (possible newline in filename)");
        return false;
    }

    if (!f1ux_io_mkdir(dest_dir)) return false;
    if (run_process_argv({"tar", "--no-same-owner", "--no-same-permissions", "-xf", archive_path, "-C", dest_dir}, nullptr, &not_found) != 0) {
        f1ux_set_last_error(not_found ? "archive.extract: tar not found in PATH" : "archive.extract: tar extraction failed");
        return false;
    }
    return true;
}

bool f1ux_archive_pack(const char* src_dir, const char* archive_path) {
    if (!src_dir || !*src_dir || !archive_path || !*archive_path) {
        f1ux_set_last_error("archive.pack: empty path");
        return false;
    }
    const std::string ap(archive_path);
    bool not_found = false;
    int rc = -1;
    if ((ap.size() >= 7 && ap.substr(ap.size() - 7) == ".tar.gz") ||
        (ap.size() >= 4 && ap.substr(ap.size() - 4) == ".tgz")) {
        rc = run_process_argv({"tar", "-czf", archive_path, "-C", src_dir, "."}, nullptr, &not_found);
    } else {
        rc = run_process_argv({"tar", "-a", "-cf", archive_path, "-C", src_dir, "."}, nullptr, &not_found);
    }
    if (rc != 0) {
        f1ux_set_last_error(not_found ? "archive.pack: tar not found in PATH" : "archive.pack: tar packing failed");
        return false;
    }
    return true;
}

} // extern "C"
