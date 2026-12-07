#include "f1ux_runtime.h"

#if defined(_MSC_VER)
#pragma warning(push, 0)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif

#define MINIAUDIO_IMPLEMENTATION
#include "third_party/miniaudio.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#elif defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif

#include <cstdlib>
#include <cstring>

namespace {

ma_engine g_audio_engine;
bool      g_audio_initialized = false;

struct F1uxAudioHandle {
    ma_sound sound;
    bool     valid;
};

} // namespace

extern "C" {

F1UX_API bool f1ux_audio_init(void) {
    if (g_audio_initialized) {
        return true;
    }
    ma_result res = ma_engine_init(nullptr, &g_audio_engine);
    if (res != MA_SUCCESS) {
        f1ux_set_last_error("audio.init: ma_engine_init failed");
        return false;
    }
    g_audio_initialized = true;
    return true;
}

F1UX_API void f1ux_audio_shutdown(void) {
    if (!g_audio_initialized) {
        return;
    }
    ma_engine_uninit(&g_audio_engine);
    g_audio_initialized = false;
}

F1UX_API void f1ux_audio_set_master_volume(float vol) {
    if (!g_audio_initialized) {
        return;
    }
    ma_engine_set_volume(&g_audio_engine, vol);
}

static void f1ux_audio_load_internal(const char* path, ma_uint32 flags, void** out_handle) {
    *out_handle = nullptr;
    if (!g_audio_initialized || !path || !*path) {
        return;
    }
    auto* impl = static_cast<F1uxAudioHandle*>(std::calloc(1, sizeof(F1uxAudioHandle)));
    if (!impl) {
        return;
    }
    ma_result res = ma_sound_init_from_file(&g_audio_engine, path, flags, nullptr, nullptr, &impl->sound);
    if (res != MA_SUCCESS) {
        std::free(impl);
        f1ux_set_last_error("audio: failed to load audio file");
        return;
    }
    impl->valid = true;
    *out_handle = impl;
}

F1UX_API void f1ux_audio_load_sound_out(const char* path, F1uxSound* out) {
    if (!out) return;
    f1ux_audio_load_internal(path, MA_SOUND_FLAG_DECODE, &out->handle);
}

F1UX_API void f1ux_audio_sound_play(F1uxSound* s) {
    if (!s || !s->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(s->handle);
    if (!impl->valid) return;
    ma_sound_seek_to_pcm_frame(&impl->sound, 0);
    ma_sound_start(&impl->sound);
}

F1UX_API void f1ux_audio_sound_stop(F1uxSound* s) {
    if (!s || !s->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(s->handle);
    if (!impl->valid) return;
    ma_sound_stop(&impl->sound);
}

F1UX_API void f1ux_audio_sound_set_volume(F1uxSound* s, float vol) {
    if (!s || !s->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(s->handle);
    if (!impl->valid) return;
    ma_sound_set_volume(&impl->sound, vol);
}

F1UX_API void f1ux_audio_sound_set_pitch(F1uxSound* s, float pitch) {
    if (!s || !s->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(s->handle);
    if (!impl->valid) return;
    ma_sound_set_pitch(&impl->sound, pitch);
}

F1UX_API void f1ux_audio_sound_destroy(F1uxSound* s) {
    if (!s || !s->handle) return;
    auto* impl = static_cast<F1uxAudioHandle*>(s->handle);
    if (impl->valid && g_audio_initialized) {
        ma_sound_uninit(&impl->sound);
    }
    impl->valid = false;
    std::free(impl);
    s->handle = nullptr;
}

F1UX_API void f1ux_audio_load_music_out(const char* path, F1uxMusic* out) {
    if (!out) return;
    f1ux_audio_load_internal(path, MA_SOUND_FLAG_STREAM, &out->handle);
}

F1UX_API void f1ux_audio_music_play(F1uxMusic* m) {
    if (!m || !m->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return;
    ma_sound_start(&impl->sound);
}

F1UX_API void f1ux_audio_music_pause(F1uxMusic* m) {
    if (!m || !m->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return;
    ma_sound_stop(&impl->sound);
}

F1UX_API void f1ux_audio_music_stop(F1uxMusic* m) {
    if (!m || !m->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return;
    ma_sound_stop(&impl->sound);
    ma_sound_seek_to_pcm_frame(&impl->sound, 0);
}

F1UX_API void f1ux_audio_music_set_loop(F1uxMusic* m, bool loop) {
    if (!m || !m->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return;
    ma_sound_set_looping(&impl->sound, loop ? MA_TRUE : MA_FALSE);
}

F1UX_API void f1ux_audio_music_set_volume(F1uxMusic* m, float vol) {
    if (!m || !m->handle || !g_audio_initialized) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return;
    ma_sound_set_volume(&impl->sound, vol);
}

F1UX_API bool f1ux_audio_music_is_playing(const F1uxMusic* m) {
    if (!m || !m->handle || !g_audio_initialized) return false;
    auto* impl = static_cast<const F1uxAudioHandle*>(m->handle);
    if (!impl->valid) return false;
    return ma_sound_is_playing(&impl->sound) == MA_TRUE;
}

F1UX_API void f1ux_audio_music_destroy(F1uxMusic* m) {
    if (!m || !m->handle) return;
    auto* impl = static_cast<F1uxAudioHandle*>(m->handle);
    if (impl->valid && g_audio_initialized) {
        ma_sound_uninit(&impl->sound);
    }
    impl->valid = false;
    std::free(impl);
    m->handle = nullptr;
}

} // extern "C"
