#include "f1ux_runtime.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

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
#include <netdb.h>
#include <sys/socket.h>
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

bool winhttp_fetch_bytes(const char* url, std::string& out_body) {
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
    if (!hMod) return false;

    auto pOpen    = reinterpret_cast<HINTERNET (WINAPI*)(const wchar_t*, DWORD, const wchar_t*, const wchar_t*, DWORD)>(GetProcAddress(hMod, "WinHttpOpen"));
    auto pCrack   = reinterpret_cast<BOOL (WINAPI*)(const wchar_t*, DWORD, DWORD, URL_COMPONENTSW_MIN*)>(GetProcAddress(hMod, "WinHttpCrackUrl"));
    auto pConn    = reinterpret_cast<HINTERNET (WINAPI*)(HINTERNET, const wchar_t*, WORD, DWORD)>(GetProcAddress(hMod, "WinHttpConnect"));
    auto pReq     = reinterpret_cast<HINTERNET (WINAPI*)(HINTERNET, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t**, DWORD)>(GetProcAddress(hMod, "WinHttpOpenRequest"));
    auto pSend    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, const wchar_t*, DWORD, void*, DWORD, DWORD, DWORD_PTR)>(GetProcAddress(hMod, "WinHttpSendRequest"));
    auto pRecv    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, void*)>(GetProcAddress(hMod, "WinHttpReceiveResponse"));
    auto pAvail   = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, DWORD*)>(GetProcAddress(hMod, "WinHttpQueryDataAvailable"));
    auto pRead    = reinterpret_cast<BOOL (WINAPI*)(HINTERNET, void*, DWORD, DWORD*)>(GetProcAddress(hMod, "WinHttpReadData"));
    auto pClose   = reinterpret_cast<BOOL (WINAPI*)(HINTERNET)>(GetProcAddress(hMod, "WinHttpCloseHandle"));
    if (!pOpen || !pCrack || !pConn || !pReq || !pSend || !pRecv || !pAvail || !pRead || !pClose) {
        return false;
    }

    int wlen = MultiByteToWideChar(CP_UTF8, 0, url, -1, nullptr, 0);
    if (wlen <= 0) return false;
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
    if (!pCrack(wurl.c_str(), 0, 0, &uc)) return false;

    const bool is_https = (uc.nScheme == 2); /* INTERNET_SCHEME_HTTPS = 2 */
    const WORD port = uc.nPort ? uc.nPort : (is_https ? 443 : 80);
    if (!path[0]) { path[0] = L'/'; path[1] = L'\0'; }

    HINTERNET hSess = pOpen(L"F1ux/1.1", 0, nullptr, nullptr, 0);
    if (!hSess) return false;
    HINTERNET hConn = pConn(hSess, host, port, 0);
    if (!hConn) { pClose(hSess); return false; }

    const DWORD flags = is_https ? 0x00800000u : 0u; /* WINHTTP_FLAG_SECURE */
    HINTERNET hReq = pReq(hConn, L"GET", path, nullptr, nullptr, nullptr, flags);
    if (!hReq) { pClose(hConn); pClose(hSess); return false; }

    bool ok = false;
    if (pSend(hReq, nullptr, 0, nullptr, 0, 0, 0) && pRecv(hReq, nullptr)) {
        out_body.clear();
        DWORD avail = 0;
        while (pAvail(hReq, &avail) && avail > 0) {
            const size_t prev = out_body.size();
            out_body.resize(prev + avail);
            DWORD read_bytes = 0;
            if (!pRead(hReq, &out_body[prev], avail, &read_bytes)) {
                out_body.resize(prev);
                break;
            }
            out_body.resize(prev + read_bytes);
        }
        ok = true;
    }

    pClose(hReq);
    pClose(hConn);
    pClose(hSess);
    return ok;
#else
    if (!url || !*url) return false;
    for (const char* p = url; *p; ++p) {
        if (*p == '"' || *p == '\'' || *p == '\n' || *p == '\r') return false;
    }
    std::string cmd = std::string("curl -fsSL \"") + url + "\"";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return false;
    out_body.clear();
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), pipe)) > 0) {
        out_body.append(buf, n);
    }
    return pclose(pipe) == 0;
#endif
}

} // namespace

extern "C" {

F1uxStr f1ux_net_http_get(const char* url, F1uxArena* arena) {
    if (!url || !*url) return {nullptr, 0};
    std::string body;
    if (!winhttp_fetch_bytes(url, body)) return {nullptr, 0};
    char* buf = arena
        ? static_cast<char*>(f1ux_arena_alloc_aligned(arena, body.size() + 1, 16))
        : static_cast<char*>(std::malloc(body.size() + 1));
    if (!buf) return {nullptr, 0};
    if (!body.empty()) std::memcpy(buf, body.data(), body.size());
    buf[body.size()] = '\0';
    return {buf, static_cast<int64_t>(body.size())};
}

bool f1ux_net_download_file(const char* url, const char* dest_path) {
    if (!url || !*url || !dest_path || !*dest_path) return false;
    std::string body;
    if (!winhttp_fetch_bytes(url, body)) return false;
    FILE* f = std::fopen(dest_path, "wb");
    if (!f) return false;
    const size_t wr = body.empty() ? 0 : std::fwrite(body.data(), 1, body.size(), f);
    std::fclose(f);
    return wr == body.size();
}

} // extern "C"
