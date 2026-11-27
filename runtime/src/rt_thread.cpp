#include "f1ux_runtime.h"

#include <cstdlib>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

struct WinThreadWrap {
    HANDLE       handle;
    F1uxThreadFn fn;
    void*        arg;
};

static DWORD WINAPI win_thread_trampoline(LPVOID param) {
    WinThreadWrap* w = static_cast<WinThreadWrap*>(param);
    w->fn(w->arg);
    return 0;
}

extern "C" {
void* f1ux_thread_spawn(F1uxThreadFn fn, void* arg) {
    WinThreadWrap* w = static_cast<WinThreadWrap*>(std::malloc(sizeof(WinThreadWrap)));
    w->fn  = fn;
    w->arg = arg;
    w->handle = CreateThread(nullptr, 0, win_thread_trampoline, w, 0, nullptr);
    return w;
}
void f1ux_thread_join(void* thread) {
    if (!thread) return;
    WinThreadWrap* w = static_cast<WinThreadWrap*>(thread);
    if (w->handle) {
        WaitForSingleObject(w->handle, INFINITE);
        CloseHandle(w->handle);
    }
    std::free(w);
}
int32_t f1ux_thread_cpu_count(void) {
    SYSTEM_INFO si{};
    GetSystemInfo(&si);
    return static_cast<int32_t>(si.dwNumberOfProcessors > 0 ? si.dwNumberOfProcessors : 1);
}
void f1ux_thread_sleep_ms(int32_t ms) {
    if (ms > 0) Sleep(static_cast<DWORD>(ms));
}
void* f1ux_mutex_create(void) {
    CRITICAL_SECTION* cs = static_cast<CRITICAL_SECTION*>(std::malloc(sizeof(CRITICAL_SECTION)));
    InitializeCriticalSection(cs);
    return cs;
}
void f1ux_mutex_lock(void* m) { if (m) EnterCriticalSection(static_cast<CRITICAL_SECTION*>(m)); }
void f1ux_mutex_unlock(void* m) { if (m) LeaveCriticalSection(static_cast<CRITICAL_SECTION*>(m)); }
void f1ux_mutex_destroy(void* m) {
    if (!m) return;
    DeleteCriticalSection(static_cast<CRITICAL_SECTION*>(m));
    std::free(m);
}
}
#else
#include <pthread.h>
#include <unistd.h>

struct PosixThreadWrap {
    pthread_t    tid;
    F1uxThreadFn fn;
    void*        arg;
};

static void* posix_thread_trampoline(void* param) {
    PosixThreadWrap* w = static_cast<PosixThreadWrap*>(param);
    w->fn(w->arg);
    return nullptr;
}

extern "C" {
void* f1ux_thread_spawn(F1uxThreadFn fn, void* arg) {
    PosixThreadWrap* w = static_cast<PosixThreadWrap*>(std::malloc(sizeof(PosixThreadWrap)));
    w->fn  = fn;
    w->arg = arg;
    if (pthread_create(&w->tid, nullptr, posix_thread_trampoline, w) != 0) {
        std::free(w);
        return nullptr;
    }
    return w;
}
void f1ux_thread_join(void* thread) {
    if (!thread) return;
    PosixThreadWrap* w = static_cast<PosixThreadWrap*>(thread);
    pthread_join(w->tid, nullptr);
    std::free(w);
}
int32_t f1ux_thread_cpu_count(void) {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return static_cast<int32_t>(n > 0 ? n : 1);
}
void f1ux_thread_sleep_ms(int32_t ms) {
    if (ms > 0) usleep(static_cast<useconds_t>(ms) * 1000U);
}
void* f1ux_mutex_create(void) {
    pthread_mutex_t* m = static_cast<pthread_mutex_t*>(std::malloc(sizeof(pthread_mutex_t)));
    pthread_mutex_init(m, nullptr);
    return m;
}
void f1ux_mutex_lock(void* m) { if (m) pthread_mutex_lock(static_cast<pthread_mutex_t*>(m)); }
void f1ux_mutex_unlock(void* m) { if (m) pthread_mutex_unlock(static_cast<pthread_mutex_t*>(m)); }
void f1ux_mutex_destroy(void* m) {
    if (!m) return;
    pthread_mutex_destroy(static_cast<pthread_mutex_t*>(m));
    std::free(m);
}
}
#endif
