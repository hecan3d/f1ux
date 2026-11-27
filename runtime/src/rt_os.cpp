#include "f1ux_runtime.h"

#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <shellapi.h>
#elif defined(__APPLE__)
#include <crt_externs.h>
#else
#include <fstream>
#endif

extern "C" {

F1uxSlice f1ux_os_args(void) {
    static std::vector<std::string> storage;
    static std::vector<F1uxStr>     slices;
    static bool                     initialized = false;
    if (!initialized) {
        initialized = true;
#if defined(_WIN32)
        int argc = 0;
        LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc);
        if (argv) {
            for (int i = 0; i < argc; ++i) {
                int len = WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, nullptr, 0, nullptr, nullptr);
                std::string utf8(len > 0 ? len - 1 : 0, '\0');
                if (len > 1) WideCharToMultiByte(CP_UTF8, 0, argv[i], -1, utf8.data(), len, nullptr, nullptr);
                storage.push_back(std::move(utf8));
            }
            LocalFree(argv);
        }
#elif defined(__APPLE__)
        int argc = *_NSGetArgc();
        char** argv = *_NSGetArgv();
        for (int i = 0; i < argc; ++i) {
            storage.emplace_back(argv[i] ? argv[i] : "");
        }
#else
        std::ifstream ifs("/proc/self/cmdline", std::ios::binary);
        std::string cur;
        char ch;
        while (ifs.get(ch)) {
            if (ch == '\0') {
                storage.push_back(std::move(cur));
                cur.clear();
            } else {
                cur.push_back(ch);
            }
        }
        if (!cur.empty()) storage.push_back(std::move(cur));
#endif
        for (const auto& s : storage) {
            slices.push_back({s.c_str(), static_cast<int64_t>(s.size())});
        }
    }
    return {slices.data(), static_cast<int64_t>(slices.size())};
}

F1uxStr f1ux_os_env(const char* name) {
    if (!name) return {"", 0};
    const char* val = std::getenv(name);
    if (!val) return {"", 0};
    return {val, static_cast<int64_t>(std::strlen(val))};
}

void f1ux_os_exit(int32_t code) {
    std::exit(code);
}

} // extern "C"
