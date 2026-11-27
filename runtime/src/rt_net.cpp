#include "f1ux_runtime.h"

#include <cstdio>
#include <cstring>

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
