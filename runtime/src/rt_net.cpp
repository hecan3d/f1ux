#include "f1ux_runtime.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
static void ensure_wsa() {
    static bool init = false;
    if (!init) {
        WSADATA wsa{};
        WSAStartup(MAKEWORD(2, 2), &wsa);
        init = true;
    }
}
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netdb.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

extern "C" {

int64_t f1ux_net_tcp_connect(const char* host, int32_t port) {
#if defined(_WIN32)
    ensure_wsa();
#endif
    if (!host) return -1;
    struct addrinfo hints{};
    hints.ai_family   = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    char port_buf[16];
    std::snprintf(port_buf, sizeof(port_buf), "%d", port);
    struct addrinfo* res = nullptr;
    if (getaddrinfo(host, port_buf, &hints, &res) != 0 || !res) return -1;
    int64_t sock_fd = -1;
    for (auto* rp = res; rp != nullptr; rp = rp->ai_next) {
        auto fd = socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
#if defined(_WIN32)
        if (fd == INVALID_SOCKET) continue;
#else
        if (fd < 0) continue;
#endif
        if (connect(fd, rp->ai_addr, static_cast<int>(rp->ai_addrlen)) == 0) {
            sock_fd = static_cast<int64_t>(fd);
            break;
        }
#if defined(_WIN32)
        closesocket(fd);
#else
        close(fd);
#endif
    }
    freeaddrinfo(res);
    return sock_fd;
}

int64_t f1ux_net_tcp_listen(int32_t port) {
#if defined(_WIN32)
    ensure_wsa();
#endif
    auto fd = socket(AF_INET, SOCK_STREAM, 0);
#if defined(_WIN32)
    if (fd == INVALID_SOCKET) return -1;
#else
    if (fd < 0) return -1;
#endif
    int opt = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port        = htons(static_cast<uint16_t>(port));
    if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || listen(fd, 16) != 0) {
#if defined(_WIN32)
        closesocket(fd);
#else
        close(fd);
#endif
        return -1;
    }
    return static_cast<int64_t>(fd);
}

int64_t f1ux_net_tcp_accept(int64_t server) {
    if (server < 0) return -1;
#if defined(_WIN32)
    auto c = accept(static_cast<SOCKET>(server), nullptr, nullptr);
    return (c == INVALID_SOCKET) ? -1 : static_cast<int64_t>(c);
#else
    int c = accept(static_cast<int>(server), nullptr, nullptr);
    return (c < 0) ? -1 : static_cast<int64_t>(c);
#endif
}

int32_t f1ux_net_send(int64_t sock, const void* data, int64_t len) {
    if (sock < 0 || !data || len <= 0) return 0;
#if defined(_WIN32)
    return static_cast<int32_t>(send(static_cast<SOCKET>(sock), static_cast<const char*>(data), static_cast<int>(len), 0));
#else
    return static_cast<int32_t>(send(static_cast<int>(sock), data, static_cast<size_t>(len), 0));
#endif
}

int32_t f1ux_net_recv(int64_t sock, void* buf, int64_t len) {
    if (sock < 0 || !buf || len <= 0) return 0;
#if defined(_WIN32)
    return static_cast<int32_t>(recv(static_cast<SOCKET>(sock), static_cast<char*>(buf), static_cast<int>(len), 0));
#else
    return static_cast<int32_t>(recv(static_cast<int>(sock), buf, static_cast<size_t>(len), 0));
#endif
}

void f1ux_net_close(int64_t sock) {
    if (sock < 0) return;
#if defined(_WIN32)
    closesocket(static_cast<SOCKET>(sock));
#else
    close(static_cast<int>(sock));
#endif
}

} // extern "C"

namespace {

constexpr size_t kHttpGetMaxBytes = 16ULL * 1024ULL * 1024ULL; /* 16 MB cap for in-memory http_get */

bool winhttp_fetch(const char* url, std::string* out_body, FILE* out_file) {
#if defined(_WIN32)
    using HINTERNET = void*;
    struct URL_COMPONENTSW_MIN {
        DWORD   dwStructSize;
        wchar_t* lpszScheme;
        DWORD   dwSchemeLength;
        int     nScheme;
        wchar_t* lpszHostName;
        DWORD   dwHostNameLength;
        WORD    nPort;
        wchar_t* lpszUserName;
        DWORD   dwUserNameLength;
        wchar_t* lpszPassword;
        DWORD   dwPasswordLength;
        wchar_t* lpszUrlPath;
        DWORD   dwUrlPathLength;
        wchar_t* lpszExtraInfo;
        DWORD   dwExtraInfoLength;
    };

    HMODULE hMod = LoadLibraryA("winhttp.dll");
    if (!hMod) { f1ux_set_last_error("net: cannot load winhttp.dll"); return false; }

    auto pOpen    = reinterpret_cast<HINTERNET (WINAPI*)(const wchar_t*, DWORD, const wchar_t*, const wchar_t*, DWORD)>(GetProcAddress(hMod, "WinHttpOpen"));
    auto pCrack   = reinterpret_cast<BOOL (WINAPI*)(const wchar_t*, DWORD, DWORD, URL_COMPONENTSW_MIN*)>(GetProcAddress(hMod, "WinHttpCrackUrl"));
    auto pConn    = reinterpret_cast<HINTERNET (WINAPI*)(HINTERNET, const wchar_t*, WORD, DWORD)>(GetProcAddress(hMod, "WinHttpConnect"));
    auto pReq     = reinterpret_cast<HINTERNET (WINAPI*)(HINTERNET, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t**, DWORD)>(GetProcAddress(hMod, "WinHttpOpenRequest"));
    auto pSend    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, const wchar_t*, DWORD, void*, DWORD, DWORD, DWORD_PTR)>(GetProcAddress(hMod, "WinHttpSendRequest"));
    auto pRecv    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, void*)>(GetProcAddress(hMod, "WinHttpReceiveResponse"));
    auto pQryHdr  = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, DWORD, const wchar_t*, void*, DWORD*, DWORD*)>(GetProcAddress(hMod, "WinHttpQueryHeaders"));
    auto pAvail   = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, DWORD*)>(GetProcAddress(hMod, "WinHttpQueryDataAvailable"));
    auto pRead    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, void*, DWORD, DWORD*)>(GetProcAddress(hMod, "WinHttpReadData"));
    auto pClose   = reinterpret_cast<BOOL (WINAPI*)(HINTERNET)>(GetProcAddress(hMod, "WinHttpCloseHandle"));
    if (!pOpen || !pCrack || !pConn || !pReq || !pSend || !pRecv || !pAvail || !pRead || !pClose) {
        f1ux_set_last_error("net: missing winhttp exports");
        return false;
    }

    int wlen = MultiByteToWideChar(CP_UTF8, 0, url, -1, nullptr, 0);
    if (wlen <= 0) { f1ux_set_last_error("net: invalid UTF-8 URL"); return false; }
    std::wstring wurl(static_cast<size_t>(wlen), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, url, -1, &wurl[0], wlen);

    wchar_t host[256] = {};
    wchar_t path[2048] = {};
    URL_COMPONENTSW_MIN uc{};
    uc.dwStructSize     = sizeof(uc);
    uc.lpszHostName     = host;
    uc.dwHostNameLength = 255;
    uc.lpszUrlPath      = path;
    uc.dwUrlPathLength  = 2047;
    if (!pCrack(wurl.c_str(), 0, 0, &uc)) {
        f1ux_set_last_error("net: invalid URL");
        return false;
    }

    const bool is_https = (uc.nScheme == 2); /* INTERNET_SCHEME_HTTPS = 2 */
    if (!is_https) {
        f1ux_set_last_error("net: only https:// URLs are allowed");
        return false;
    }
    const WORD port = uc.nPort ? uc.nPort : 443;
    if (!path[0]) { path[0] = L'/'; path[1] = L'\0'; }

    HINTERNET hSess = pOpen(L"F1ux/1.1", 0, nullptr, nullptr, 0);
    if (!hSess) { f1ux_set_last_error("net: WinHttpOpen failed"); return false; }
    HINTERNET hConn = pConn(hSess, host, port, 0);
    if (!hConn) { pClose(hSess); f1ux_set_last_error("net: WinHttpConnect failed"); return false; }

    const DWORD flags = 0x00800000u; /* WINHTTP_FLAG_SECURE */
    HINTERNET hReq = pReq(hConn, L"GET", path, nullptr, nullptr, nullptr, flags);
    if (!hReq) { pClose(hConn); pClose(hSess); f1ux_set_last_error("net: WinHttpOpenRequest failed"); return false; }
    auto pSetOpt = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, DWORD, LPVOID, DWORD)>(GetProcAddress(hMod, "WinHttpSetOption"));
    if (pSetOpt) {
        DWORD redir_policy = 1u; /* WINHTTP_OPTION_REDIRECT_POLICY_DISALLOW_HTTPS_TO_HTTP */
        pSetOpt(hReq, 88u /* WINHTTP_OPTION_REDIRECT_POLICY */, &redir_policy, sizeof(redir_policy));
    }

    bool ok = false;
    if (pSend(hReq, nullptr, 0, nullptr, 0, 0, 0) && pRecv(hReq, nullptr)) {
        DWORD status = 200;
        DWORD st_sz  = sizeof(status);
        /* WINHTTP_QUERY_STATUS_CODE (19) | WINHTTP_QUERY_FLAG_NUMBER (0x20000000) */
        if (pQryHdr && pQryHdr(hReq, 19u | 0x20000000u, nullptr, &status, &st_sz, nullptr)) {
            if (status >= 400) {
                char msg[64];
                std::snprintf(msg, sizeof(msg), "net: HTTP status %lu", static_cast<unsigned long>(status));
                f1ux_set_last_error(msg);
                pClose(hReq); pClose(hConn); pClose(hSess);
                return false;
            }
        }
        if (out_body) out_body->clear();
        DWORD avail = 0;
        std::vector<char> chunk;
        ok = true;
        while (pAvail(hReq, &avail) && avail > 0) {
            if (out_body && out_body->size() + avail > kHttpGetMaxBytes) {
                f1ux_set_last_error("net.http_get: response exceeds 16 MB limit (use net.download_file)");
                ok = false;
                break;
            }
            chunk.resize(avail);
            DWORD read_bytes = 0;
            if (!pRead(hReq, chunk.data(), avail, &read_bytes)) {
                f1ux_set_last_error("net: WinHttpReadData failed");
                ok = false;
                break;
            }
            if (out_body) {
                out_body->append(chunk.data(), read_bytes);
            }
            if (out_file && read_bytes > 0) {
                if (std::fwrite(chunk.data(), 1, read_bytes, out_file) != read_bytes) {
                    f1ux_set_last_error("net.download_file: disk write failed");
                    ok = false;
                    break;
                }
            }
        }
    } else {
        f1ux_set_last_error("net: HTTP request failed (network or TLS error)");
    }

    pClose(hReq);
    pClose(hConn);
    pClose(hSess);
    return ok;
#else
    if (!url || !*url) { f1ux_set_last_error("net: empty URL"); return false; }
    for (const char* p = url; *p; ++p) {
        if (static_cast<unsigned char>(*p) < 0x20u) {
            f1ux_set_last_error("net: control character in URL");
            return false;
        }
    }
    int pipefd[2] = {-1, -1};
    if (pipe(pipefd) != 0) { f1ux_set_last_error("net: pipe() failed"); return false; }

    pid_t pid = fork();
    if (pid < 0) {
        close(pipefd[0]); close(pipefd[1]);
        f1ux_set_last_error("net: fork() failed");
        return false;
    }
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        const char* max_sz = out_body ? "16777216" : "268435456";
        const char* argv[] = {
            "curl", "-fsSL",
            "--proto", "=https",
            "--proto-redir", "=https",
            "--max-redirs", "5",
            "--max-filesize", max_sz,
            "--", url,
            nullptr
        };
        execvp("curl", const_cast<char* const*>(argv));
        _exit(errno == ENOENT ? 127 : 126);
    }
    close(pipefd[1]);
    if (out_body) out_body->clear();
    char buf[8192];
    ssize_t n = 0;
    size_t total = 0;
    bool ok = true;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        total += static_cast<size_t>(n);
        if (out_body) {
            if (total > kHttpGetMaxBytes) {
                f1ux_set_last_error("net.http_get: response exceeds 16 MB limit (use net.download_file)");
                ok = false;
                break;
            }
            out_body->append(buf, static_cast<size_t>(n));
        }
        if (out_file && std::fwrite(buf, 1, static_cast<size_t>(n), out_file) != static_cast<size_t>(n)) {
            f1ux_set_last_error("net.download_file: disk write failed");
            ok = false;
            break;
        }
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
    if (code == 127) {
        f1ux_set_last_error("net: curl not found in PATH");
        return false;
    }
    if (code != 0 && ok) {
        f1ux_set_last_error("net: HTTP download failed (curl non-zero exit)");
        return false;
    }
    return ok;
#endif
}

} // namespace

extern "C" {

F1uxStr f1ux_net_http_get(const char* url, F1uxArena* arena) {
    if (!url || !*url) { f1ux_set_last_error("net.http_get: empty URL"); return {nullptr, 0}; }
    std::string body;
    if (!winhttp_fetch(url, &body, nullptr)) return {nullptr, 0};
    char* buf = arena
        ? static_cast<char*>(f1ux_arena_alloc_aligned(arena, body.size() + 1, 16))
        : static_cast<char*>(std::malloc(body.size() + 1));
    if (!buf) return {nullptr, 0};
    if (!body.empty()) std::memcpy(buf, body.data(), body.size());
    buf[body.size()] = '\0';
    return {buf, static_cast<int64_t>(body.size())};
}

bool f1ux_net_download_file(const char* url, const char* dest_path) {
    if (!url || !*url || !dest_path || !*dest_path) {
        f1ux_set_last_error("net.download_file: empty URL or dest_path");
        return false;
    }
    const std::string part_path = std::string(dest_path) + ".part";
    FILE* f = std::fopen(part_path.c_str(), "wb");
    if (!f) {
        f1ux_set_last_error("net.download_file: cannot open temp .part file");
        return false;
    }
    const bool ok = winhttp_fetch(url, nullptr, f);
    const bool flush_ok = (std::fflush(f) == 0);
    std::fclose(f);
    if (!ok || !flush_ok) {
        std::remove(part_path.c_str());
        return false;
    }
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(part_path), std::filesystem::path(dest_path), ec);
    if (ec) {
        std::remove(part_path.c_str());
        f1ux_set_last_error(ec.message().c_str());
        return false;
    }
    return true;
}

} // extern "C"
