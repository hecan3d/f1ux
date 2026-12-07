#include "f1ux_runtime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(_WIN32)
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <windows.h>
    #include <xinput.h>
    static DWORD f1ux_xinput_get_state(DWORD idx, XINPUT_STATE* st) {
        typedef DWORD (WINAPI *PFN_XInputGetState)(DWORD, XINPUT_STATE*);
        static PFN_XInputGetState pfn = nullptr;
        static bool searched = false;
        if (!searched) {
            searched = true;
            HMODULE hm = LoadLibraryA("xinput1_4.dll");
            if (!hm) hm = LoadLibraryA("xinput1_3.dll");
            if (!hm) hm = LoadLibraryA("xinput9_1_0.dll");
            if (hm) pfn = reinterpret_cast<PFN_XInputGetState>(GetProcAddress(hm, "XInputGetState"));
        }
        return pfn ? pfn(idx, st) : ERROR_DEVICE_NOT_CONNECTED;
    }
#endif

#define SOKOL_IMPL
#if defined(_WIN32) && !defined(SOKOL_D3D11)
    #define SOKOL_D3D11
#elif defined(__APPLE__) && !defined(SOKOL_GLCORE)
    #define SOKOL_GLCORE
#elif !defined(_WIN32) && !defined(__APPLE__) && !defined(SOKOL_GLCORE)
    #define SOKOL_GLCORE
#endif
#ifndef SOKOL_NO_ENTRY
    #define SOKOL_NO_ENTRY
#endif

#if defined(__APPLE__)
    #define GLFW_INCLUDE_NONE
    #include <GLFW/glfw3.h>
    #define F1UX_USE_GLFW 1
#else
    #define F1UX_USE_GLFW 0
    #include "sokol_app.h"
#endif
#include "sokol_gfx.h"
#include "sokol_time.h"
#if !F1UX_USE_GLFW && __has_include("sokol_glue.h")
    #include "sokol_glue.h"
    #define F1UX_HAS_SOKOL_GLUE 1
#else
    #define F1UX_HAS_SOKOL_GLUE 0
#endif
#include "sokol_gl.h"

/* TrueType-растеризация для нормального шрифта (кириллица, антиалиасинг) */
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_STATIC
#include "third_party/stb_truetype.h"

#if F1UX_USE_GLFW
uint32_t f1ux_internal_default_2d_view_id(bool* out_linear);

namespace {
    GLFWwindow* g_glfw_win      = nullptr;
    bool        g_cursor_locked = false;
}
#elif defined(_WIN32)
#include <windows.h>
uint32_t f1ux_internal_default_2d_view_id(bool* out_linear);

namespace {
    LPVOID g_caller_fiber = nullptr;
    LPVOID g_sapp_fiber   = nullptr;
    bool   g_win_mode     = false;
    bool   g_win_closed   = false;
}
#else
#include <ucontext.h>
uint32_t f1ux_internal_default_2d_view_id(bool* out_linear);

namespace {
    ucontext_t g_caller_ctx{};
    ucontext_t g_sapp_ctx{};
    std::vector<uint8_t> g_sapp_stack;
    bool   g_win_mode     = false;
    bool   g_win_closed   = false;
}
#endif

uint32_t f1ux_internal_default_2d_view_id(bool* out_linear);

namespace {

constexpr int32_t kMaxBatchQuads    = 16384;
constexpr int32_t kMaxBatchVertices = kMaxBatchQuads * 4;
constexpr int32_t kMaxBatchIndices  = kMaxBatchQuads * 6;
constexpr int32_t kMaxKeys          = 512;
constexpr int32_t kMaxMouseButtons  = 8;

constexpr int32_t kAtlasWidth  = 128;
constexpr int32_t kAtlasHeight = 64;
constexpr int32_t kCellW       = 8;
constexpr int32_t kCellH       = 10;
constexpr int32_t kAtlasCols   = 16;

constexpr float kPi = 3.14159265358979323846f;

struct Batch2DVertex {
    float x, y, mode, pad;
    float u, v;
    float half_w, half_h, radius, thickness;
    float r, g, b, a;
};

struct Batch2DUniforms {
    float screen_w;
    float screen_h;
    float cam_zoom;
    float cam_rot;
    float cam_tx;
    float cam_ty;
    float cam_ox;
    float cam_oy;
};

struct Batch2DCmd {
    uint32_t     index_offset;
    uint32_t     index_count;
    uint32_t     view_id;
    bool         linear_smp;
    bool         use_cam;
    F1uxCamera2D cam;
};

struct UiState {
    F1uxStyle style{};
    bool      style_initialized = false;
    bool      in_panel          = false;
    float     panel_x           = 0.0f;
    float     panel_y           = 0.0f;
    float     panel_w           = 0.0f;
    float     panel_h           = 0.0f;
    float     cursor_x          = 16.0f;
    float     cursor_y          = 16.0f;
    float     content_w         = 220.0f;
    uint64_t  active_slider_id  = 0;
};

struct GfxState {
    F1uxGfxConfig config{};
    bool          initialized       = false;
    bool          in_frame          = false;
    bool          in_3d             = false;
    bool          used_3d_in_frame  = false;
    F1uxColor     clear_color       = {0.08f, 0.09f, 0.12f, 1.0f};
    int32_t       last_draw_calls   = 0;

    uint64_t      start_ticks       = 0;
    uint64_t      last_frame_ticks  = 0;
    float         delta_time        = 1.0f / 60.0f;
    double        elapsed_time      = 0.0;
    float         fps_accum_time    = 0.0f;
    int32_t       fps_accum_frames  = 0;
    int32_t       current_fps       = 0;

    bool          keys_curr[kMaxKeys]{};
    bool          keys_prev[kMaxKeys]{};
    bool          mouse_curr[kMaxMouseButtons]{};
    bool          mouse_prev[kMaxMouseButtons]{};
    float         mouse_x           = 0.0f;
    float         mouse_y           = 0.0f;
    float         mouse_dx          = 0.0f;
    float         mouse_dy          = 0.0f;
    float         mouse_wheel       = 0.0f;
    bool          has_prev_mouse    = false;

    /* «импульсы» клавиш: нажатие и автоповтор, сбрасываются в конце кадра */
    bool          keys_pulse[kMaxKeys]{};

    /* UTF-8 символы, набранные за последний кадр (см. f1ux_input_text) */
    char          text_buf[512]{};
    int32_t       text_len          = 0;

    sg_shader     shd_2d{};
    sg_pipeline   pip_2d{};
    sg_buffer     vbuf_2d{};
    sg_buffer     ibuf_2d{};
    sg_image      font_img{};
    sg_view       font_view{};
    sg_sampler    font_smp{};
    sg_sampler    font_smp_linear{};
    sgl_pipeline  pip_3d{};

    std::vector<Batch2DVertex> vertices;
    std::vector<uint32_t>      indices;
    std::vector<Batch2DCmd>    cmds;
    bool                       cam_2d_active = false;
    F1uxCamera2D               cam_2d{};

    UiState ui;
};

GfxState g_gfx;

/* определена ниже, в блоке шрифтов */
void font_cleanup();

/* ------------------------------------------------------------------------- */
/*  Текстовый ввод (для редакторов/IDE): копим UTF-8 символы за кадр          */
/* ------------------------------------------------------------------------- */

static void text_input_push(uint32_t cp) {
    if (cp < 32 || cp == 127) {
        return; /* управляющие клавиши читаются через input.key_* */
    }
    unsigned char tmp[4];
    int n = 0;
    if (cp < 0x80u) {
        tmp[0] = static_cast<unsigned char>(cp);
        n = 1;
    } else if (cp < 0x800u) {
        tmp[0] = static_cast<unsigned char>(0xC0u | (cp >> 6));
        tmp[1] = static_cast<unsigned char>(0x80u | (cp & 0x3Fu));
        n = 2;
    } else if (cp < 0x10000u) {
        tmp[0] = static_cast<unsigned char>(0xE0u | (cp >> 12));
        tmp[1] = static_cast<unsigned char>(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[2] = static_cast<unsigned char>(0x80u | (cp & 0x3Fu));
        n = 3;
    } else if (cp <= 0x10FFFFu) {
        tmp[0] = static_cast<unsigned char>(0xF0u | (cp >> 18));
        tmp[1] = static_cast<unsigned char>(0x80u | ((cp >> 12) & 0x3Fu));
        tmp[2] = static_cast<unsigned char>(0x80u | ((cp >> 6) & 0x3Fu));
        tmp[3] = static_cast<unsigned char>(0x80u | (cp & 0x3Fu));
        n = 4;
    } else {
        return;
    }
    if (g_gfx.text_len + n > static_cast<int32_t>(sizeof(g_gfx.text_buf)) - 1) {
        return;
    }
    std::memcpy(g_gfx.text_buf + g_gfx.text_len, tmp, static_cast<size_t>(n));
    g_gfx.text_len += n;
    g_gfx.text_buf[g_gfx.text_len] = '\0';
}

static void text_input_clear(void) {
    g_gfx.text_len        = 0;
    g_gfx.text_buf[0]     = '\0';
}

struct GlyphRows5x7 {
    uint8_t r[7];
};

GlyphRows5x7 make_glyph_5x7(unsigned char ch) {
    switch (ch) {
        case ' ': return {{0x00,0x00,0x00,0x00,0x00,0x00,0x00}};
        case '!': return {{0x04,0x04,0x04,0x04,0x04,0x00,0x04}};
        case '"': return {{0x0A,0x0A,0x0A,0x00,0x00,0x00,0x00}};
        case '#': return {{0x0A,0x1F,0x0A,0x0A,0x1F,0x0A,0x00}};
        case '$': return {{0x04,0x0F,0x14,0x0E,0x05,0x1E,0x04}};
        case '%': return {{0x18,0x19,0x02,0x04,0x08,0x13,0x03}};
        case '&': return {{0x0C,0x12,0x14,0x08,0x15,0x12,0x0D}};
        case '\'':return {{0x04,0x04,0x08,0x00,0x00,0x00,0x00}};
        case '(': return {{0x02,0x04,0x08,0x08,0x08,0x04,0x02}};
        case ')': return {{0x08,0x04,0x02,0x02,0x02,0x04,0x08}};
        case '*': return {{0x00,0x04,0x15,0x0E,0x15,0x04,0x00}};
        case '+': return {{0x00,0x04,0x04,0x1F,0x04,0x04,0x00}};
        case ',': return {{0x00,0x00,0x00,0x00,0x04,0x04,0x08}};
        case '-': return {{0x00,0x00,0x00,0x1F,0x00,0x00,0x00}};
        case '.': return {{0x00,0x00,0x00,0x00,0x00,0x0C,0x0C}};
        case '/': return {{0x01,0x01,0x02,0x04,0x08,0x10,0x10}};
        case '0': return {{0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}};
        case '1': return {{0x04,0x0C,0x04,0x04,0x04,0x04,0x0E}};
        case '2': return {{0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}};
        case '3': return {{0x1F,0x02,0x04,0x02,0x01,0x11,0x0E}};
        case '4': return {{0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}};
        case '5': return {{0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E}};
        case '6': return {{0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}};
        case '7': return {{0x1F,0x01,0x02,0x04,0x08,0x08,0x08}};
        case '8': return {{0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}};
        case '9': return {{0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C}};
        case ':': return {{0x00,0x0C,0x0C,0x00,0x0C,0x0C,0x00}};
        case ';': return {{0x00,0x0C,0x0C,0x00,0x04,0x04,0x08}};
        case '<': return {{0x02,0x04,0x08,0x10,0x08,0x04,0x02}};
        case '=': return {{0x00,0x00,0x1F,0x00,0x1F,0x00,0x00}};
        case '>': return {{0x08,0x04,0x02,0x01,0x02,0x04,0x08}};
        case '?': return {{0x0E,0x11,0x01,0x02,0x04,0x00,0x04}};
        case '@': return {{0x0E,0x11,0x17,0x15,0x17,0x10,0x0E}};
        case 'A': return {{0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}};
        case 'B': return {{0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}};
        case 'C': return {{0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}};
        case 'D': return {{0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}};
        case 'E': return {{0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}};
        case 'F': return {{0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}};
        case 'G': return {{0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}};
        case 'H': return {{0x11,0x11,0x11,0x1F,0x11,0x11,0x11}};
        case 'I': return {{0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}};
        case 'J': return {{0x07,0x02,0x02,0x02,0x02,0x12,0x0C}};
        case 'K': return {{0x11,0x12,0x14,0x18,0x14,0x12,0x11}};
        case 'L': return {{0x10,0x10,0x10,0x10,0x10,0x10,0x1F}};
        case 'M': return {{0x11,0x1B,0x15,0x15,0x11,0x11,0x11}};
        case 'N': return {{0x11,0x19,0x15,0x13,0x11,0x11,0x11}};
        case 'O': return {{0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}};
        case 'P': return {{0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}};
        case 'Q': return {{0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}};
        case 'R': return {{0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}};
        case 'S': return {{0x0E,0x11,0x10,0x0E,0x01,0x11,0x0E}};
        case 'T': return {{0x1F,0x04,0x04,0x04,0x04,0x04,0x04}};
        case 'U': return {{0x11,0x11,0x11,0x11,0x11,0x11,0x0E}};
        case 'V': return {{0x11,0x11,0x11,0x11,0x11,0x0A,0x04}};
        case 'W': return {{0x11,0x11,0x11,0x15,0x15,0x1B,0x11}};
        case 'X': return {{0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}};
        case 'Y': return {{0x11,0x11,0x0A,0x04,0x04,0x04,0x04}};
        case 'Z': return {{0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}};
        case '[': return {{0x0E,0x08,0x08,0x08,0x08,0x08,0x0E}};
        case '\\':return {{0x10,0x10,0x08,0x04,0x02,0x01,0x01}};
        case ']': return {{0x0E,0x02,0x02,0x02,0x02,0x02,0x0E}};
        case '^': return {{0x04,0x0A,0x11,0x00,0x00,0x00,0x00}};
        case '_': return {{0x00,0x00,0x00,0x00,0x00,0x00,0x1F}};
        case '`': return {{0x08,0x04,0x02,0x00,0x00,0x00,0x00}};
        case 'a': return {{0x00,0x00,0x0E,0x01,0x0F,0x11,0x0F}};
        case 'b': return {{0x10,0x10,0x16,0x19,0x11,0x11,0x1E}};
        case 'c': return {{0x00,0x00,0x0E,0x11,0x10,0x11,0x0E}};
        case 'd': return {{0x01,0x01,0x0D,0x13,0x11,0x11,0x0F}};
        case 'e': return {{0x00,0x00,0x0E,0x11,0x1F,0x10,0x0E}};
        case 'f': return {{0x06,0x08,0x08,0x1E,0x08,0x08,0x08}};
        case 'g': return {{0x00,0x0F,0x11,0x11,0x0F,0x01,0x0E}};
        case 'h': return {{0x10,0x10,0x16,0x19,0x11,0x11,0x11}};
        case 'i': return {{0x04,0x00,0x0C,0x04,0x04,0x04,0x0E}};
        case 'j': return {{0x02,0x00,0x06,0x02,0x02,0x12,0x0C}};
        case 'k': return {{0x10,0x10,0x12,0x14,0x18,0x14,0x12}};
        case 'l': return {{0x0C,0x04,0x04,0x04,0x04,0x04,0x0E}};
        case 'm': return {{0x00,0x00,0x1A,0x15,0x15,0x15,0x15}};
        case 'n': return {{0x00,0x00,0x16,0x19,0x11,0x11,0x11}};
        case 'o': return {{0x00,0x00,0x0E,0x11,0x11,0x11,0x0E}};
        case 'p': return {{0x00,0x00,0x1E,0x11,0x1E,0x10,0x10}};
        case 'q': return {{0x00,0x00,0x0F,0x11,0x0F,0x01,0x01}};
        case 'r': return {{0x00,0x00,0x16,0x19,0x10,0x10,0x10}};
        case 's': return {{0x00,0x00,0x0E,0x10,0x0E,0x01,0x1E}};
        case 't': return {{0x08,0x08,0x1E,0x08,0x08,0x09,0x06}};
        case 'u': return {{0x00,0x00,0x11,0x11,0x11,0x13,0x0D}};
        case 'v': return {{0x00,0x00,0x11,0x11,0x11,0x0A,0x04}};
        case 'w': return {{0x00,0x00,0x11,0x11,0x15,0x15,0x0A}};
        case 'x': return {{0x00,0x00,0x11,0x0A,0x04,0x0A,0x11}};
        case 'y': return {{0x00,0x00,0x11,0x11,0x0F,0x01,0x0E}};
        case 'z': return {{0x00,0x00,0x1F,0x02,0x04,0x08,0x1F}};
        case '{': return {{0x02,0x04,0x04,0x08,0x04,0x04,0x02}};
        case '|': return {{0x04,0x04,0x04,0x04,0x04,0x04,0x04}};
        case '}': return {{0x08,0x04,0x04,0x02,0x04,0x04,0x08}};
        case '~': return {{0x00,0x00,0x08,0x15,0x02,0x00,0x00}};
        default:  return {{0x1F,0x11,0x11,0x11,0x11,0x11,0x1F}};
    }
}

void build_font_atlas_rgba(std::vector<uint32_t>& out_pixels) {
    out_pixels.assign(static_cast<size_t>(kAtlasWidth) * kAtlasHeight, 0x00FFFFFFu);

    for (int idx = 0; idx < 96; ++idx) {
        const unsigned char ch = static_cast<unsigned char>(32 + idx);
        const GlyphRows5x7 g   = make_glyph_5x7(ch);

        const int gx = (idx % kAtlasCols) * kCellW + 1;
        const int gy = (idx / kAtlasCols) * kCellH + 1;

        for (int row = 0; row < 7; ++row) {
            const uint8_t bits = g.r[row];
            for (int col = 0; col < 5; ++col) {
                if ((bits & (1u << (4 - col))) != 0) {
                    const int px = gx + col;
                    const int py = gy + row;
                    out_pixels[static_cast<size_t>(py) * kAtlasWidth + px] = 0xFFFFFFFFu;
                }
            }
        }
    }

    for (int py = 60; py < 64; ++py) {
        for (int px = 0; px < 4; ++px) {
            out_pixels[static_cast<size_t>(py) * kAtlasWidth + px] = 0xFFFFFFFFu;
        }
    }
}

const char* kGlslVs2D = R"(
#version 330
uniform vec4 u_screen;
uniform vec4 u_cam;
in vec4 a_pos;
in vec2 a_uv;
in vec4 a_params;
in vec4 a_color;
out vec2 v_uv;
out vec4 v_params;
out vec4 v_color;
out float v_mode;
void main() {
    vec2 p = a_pos.xy;
    if (u_screen.z > 0.0) {
        vec2 d = p - u_cam.xy;
        float c = cos(u_screen.w);
        float s = sin(u_screen.w);
        p = vec2(d.x * c - d.y * s, d.x * s + d.y * c) * u_screen.z + u_cam.zw;
    }
    float nx = (p.x / max(u_screen.x, 1.0)) * 2.0 - 1.0;
    float ny = 1.0 - (p.y / max(u_screen.y, 1.0)) * 2.0;
    gl_Position = vec4(nx, ny, 0.0, 1.0);
    v_mode   = a_pos.z;
    v_uv     = a_uv;
    v_params = a_params;
    v_color  = a_color;
}
)";

const char* kGlslFs2D = R"(
#version 330
uniform sampler2D u_tex;
in vec2 v_uv;
in vec4 v_params;
in vec4 v_color;
in float v_mode;
out vec4 frag_color;
float sd_round_box(vec2 p, vec2 b, float r) {
    vec2 q = abs(p) - b + vec2(r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
void main() {
    if (v_mode < 0.5) {
        float tex_a = texture(u_tex, v_uv).a;
        frag_color = vec4(v_color.rgb, v_color.a * tex_a);
    } else if (v_mode < 1.5) {
        float r  = min(v_params.z, min(v_params.x, v_params.y));
        float d  = sd_round_box(v_uv, v_params.xy, r);
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        frag_color = vec4(v_color.rgb, v_color.a * aa);
    } else if (v_mode < 2.5) {
        float d  = length(v_uv) - v_params.z;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        frag_color = vec4(v_color.rgb, v_color.a * aa);
    } else if (v_mode < 3.5) {
        float r  = min(v_params.z, min(v_params.x, v_params.y));
        float d  = abs(sd_round_box(v_uv, v_params.xy, r)) - 0.5 * v_params.w;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        frag_color = vec4(v_color.rgb, v_color.a * aa);
    } else {
        frag_color = texture(u_tex, v_uv) * v_color;
    }
}
)";

const char* kHlslVs2D = R"(
cbuffer params : register(b0) {
    float4 u_screen;
    float4 u_cam;
};
struct vs_in {
    float4 pos    : ATTR0;
    float2 uv     : ATTR1;
    float4 params : ATTR2;
    float4 color  : ATTR3;
};
struct vs_out {
    float2 uv     : TEXCOORD0;
    float4 params : TEXCOORD1;
    float4 color  : COLOR0;
    float  mode   : TEXCOORD2;
    float4 pos    : SV_Position;
};
vs_out main(vs_in inp) {
    vs_out outp;
    float2 p = inp.pos.xy;
    if (u_screen.z > 0.0) {
        float2 d = p - u_cam.xy;
        float c = cos(u_screen.w);
        float s = sin(u_screen.w);
        p = float2(d.x * c - d.y * s, d.x * s + d.y * c) * u_screen.z + u_cam.zw;
    }
    float nx = (p.x / max(u_screen.x, 1.0)) * 2.0 - 1.0;
    float ny = 1.0 - (p.y / max(u_screen.y, 1.0)) * 2.0;
    outp.pos    = float4(nx, ny, 0.0, 1.0);
    outp.uv     = inp.uv;
    outp.params = inp.params;
    outp.color  = inp.color;
    outp.mode   = inp.pos.z;
    return outp;
}
)";

const char* kHlslFs2D = R"(
Texture2D<float4> u_tex_t : register(t0);
SamplerState      u_tex_s : register(s0);
struct ps_in {
    float2 uv     : TEXCOORD0;
    float4 params : TEXCOORD1;
    float4 color  : COLOR0;
    float  mode   : TEXCOORD2;
};
float sd_round_box(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r, r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
float4 main(ps_in inp) : SV_Target0 {
    if (inp.mode < 0.5) {
        float tex_a = u_tex_t.Sample(u_tex_s, inp.uv).a;
        return float4(inp.color.rgb, inp.color.a * tex_a);
    } else if (inp.mode < 1.5) {
        float r  = min(inp.params.z, min(inp.params.x, inp.params.y));
        float d  = sd_round_box(inp.uv, inp.params.xy, r);
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else if (inp.mode < 2.5) {
        float d  = length(inp.uv) - inp.params.z;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else if (inp.mode < 3.5) {
        float r  = min(inp.params.z, min(inp.params.x, inp.params.y));
        float d  = abs(sd_round_box(inp.uv, inp.params.xy, r)) - 0.5 * inp.params.w;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else {
        return u_tex_t.Sample(u_tex_s, inp.uv) * inp.color;
    }
}
)";

const char* kMslVs2D = R"(
#include <metal_stdlib>
using namespace metal;
struct Params {
    float4 u_screen;
    float4 u_cam;
};
struct VsIn {
    float4 pos    [[attribute(0)]];
    float2 uv     [[attribute(1)]];
    float4 params [[attribute(2)]];
    float4 color  [[attribute(3)]];
};
struct VsOut {
    float4 pos [[position]];
    float2 uv;
    float4 params;
    float4 color;
    float  mode;
};
vertex VsOut _main(VsIn inp [[stage_in]], constant Params& u [[buffer(0)]]) {
    VsOut outp;
    float2 p = inp.pos.xy;
    if (u.u_screen.z > 0.0) {
        float2 d = p - u.u_cam.xy;
        float c = cos(u.u_screen.w);
        float s = sin(u.u_screen.w);
        p = float2(d.x * c - d.y * s, d.x * s + d.y * c) * u.u_screen.z + u.u_cam.zw;
    }
    float nx = (p.x / max(u.u_screen.x, 1.0)) * 2.0 - 1.0;
    float ny = 1.0 - (p.y / max(u.u_screen.y, 1.0)) * 2.0;
    outp.pos    = float4(nx, ny, 0.0, 1.0);
    outp.uv     = inp.uv;
    outp.params = inp.params;
    outp.color  = inp.color;
    outp.mode   = inp.pos.z;
    return outp;
}
)";

const char* kMslFs2D = R"(
#include <metal_stdlib>
using namespace metal;
struct FsIn {
    float2 uv;
    float4 params;
    float4 color;
    float  mode;
};
static float sd_round_box(float2 p, float2 b, float r) {
    float2 q = abs(p) - b + float2(r, r);
    return length(max(q, 0.0)) + min(max(q.x, q.y), 0.0) - r;
}
fragment float4 _main(FsIn inp [[stage_in]],
                      texture2d<float> u_tex [[texture(0)]],
                      sampler u_smp [[sampler(0)]]) {
    if (inp.mode < 0.5) {
        float tex_a = u_tex.sample(u_smp, inp.uv).a;
        return float4(inp.color.rgb, inp.color.a * tex_a);
    } else if (inp.mode < 1.5) {
        float r  = min(inp.params.z, min(inp.params.x, inp.params.y));
        float d  = sd_round_box(inp.uv, inp.params.xy, r);
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else if (inp.mode < 2.5) {
        float d  = length(inp.uv) - inp.params.z;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else if (inp.mode < 3.5) {
        float r  = min(inp.params.z, min(inp.params.x, inp.params.y));
        float d  = abs(sd_round_box(inp.uv, inp.params.xy, r)) - 0.5 * inp.params.w;
        float aa = 1.0 - smoothstep(-0.75, 0.75, d);
        return float4(inp.color.rgb, inp.color.a * aa);
    } else {
        return u_tex.sample(u_smp, inp.uv) * inp.color;
    }
}
)";

sg_environment query_sg_env() {
#if F1UX_USE_GLFW
    sg_environment env{};
    env.defaults.color_format = SG_PIXELFORMAT_RGBA8;
    env.defaults.depth_format = SG_PIXELFORMAT_DEPTH_STENCIL;
    env.defaults.sample_count = 1;
    return env;
#elif F1UX_HAS_SOKOL_GLUE
    return sglue_environment();
#else
    sg_environment env{};
    env.defaults.color_format = static_cast<sg_pixel_format>(sapp_color_format());
    env.defaults.depth_format = static_cast<sg_pixel_format>(sapp_depth_format());
    env.defaults.sample_count = sapp_sample_count();
    #if defined(SOKOL_D3D11)
        env.d3d11.device         = sapp_d3d11_get_device();
        env.d3d11.device_context = sapp_d3d11_get_device_context();
    #elif defined(SOKOL_METAL)
        env.metal.device         = sapp_metal_get_device();
    #endif
    return env;
#endif
}

sg_swapchain query_sg_swapchain() {
#if F1UX_USE_GLFW
    int fb_w = 1280, fb_h = 720;
    if (g_glfw_win) {
        glfwGetFramebufferSize(g_glfw_win, &fb_w, &fb_h);
    }
    sg_swapchain sc{};
    sc.width          = (fb_w > 0) ? fb_w : 1;
    sc.height         = (fb_h > 0) ? fb_h : 1;
    sc.sample_count   = 1;
    sc.color_format   = SG_PIXELFORMAT_RGBA8;
    sc.depth_format   = SG_PIXELFORMAT_DEPTH_STENCIL;
    sc.gl.framebuffer = 0;
    return sc;
#elif F1UX_HAS_SOKOL_GLUE
    return sglue_swapchain();
#else
    sg_swapchain sc{};
    sc.width        = sapp_width();
    sc.height       = sapp_height();
    sc.sample_count = sapp_sample_count();
    sc.color_format = static_cast<sg_pixel_format>(sapp_color_format());
    sc.depth_format = static_cast<sg_pixel_format>(sapp_depth_format());
    #if defined(SOKOL_D3D11)
        sc.d3d11.render_view        = sapp_d3d11_get_render_view();
        sc.d3d11.resolve_view       = sapp_d3d11_get_resolve_view();
        sc.d3d11.depth_stencil_view = sapp_d3d11_get_depth_stencil_view();
    #elif defined(SOKOL_METAL)
        sc.metal.current_drawable      = sapp_metal_get_current_drawable();
        sc.metal.depth_stencil_texture = sapp_metal_get_depth_stencil_texture();
        sc.metal.msaa_color_texture    = sapp_metal_get_msaa_color_texture();
    #elif defined(SOKOL_GLCORE)
        sc.gl.framebuffer = sapp_gl_get_framebuffer();
    #endif
    return sc;
#endif
}

uint64_t fnv1a_hash(const char* str) {
    uint64_t h = 14695981039346656037ULL;
    if (!str) {
        return h;
    }
    while (*str) {
        h ^= static_cast<uint8_t>(*str++);
        h *= 1099511628211ULL;
    }
    return h;
}

void push_quad_tex(const Batch2DVertex& v0, const Batch2DVertex& v1,
                   const Batch2DVertex& v2, const Batch2DVertex& v3,
                   uint32_t override_view_id, bool override_linear) {
    if (g_gfx.vertices.size() + 4 > static_cast<size_t>(kMaxBatchVertices)) {
        return;
    }
    bool linear = false;
    uint32_t view_id = override_view_id;
    if (view_id != 0) {
        linear = override_linear;
    } else {
        view_id = ::f1ux_internal_default_2d_view_id(&linear);
    }

    const bool need_new = g_gfx.cmds.empty() ||
                          g_gfx.cmds.back().view_id != view_id ||
                          g_gfx.cmds.back().linear_smp != linear ||
                          g_gfx.cmds.back().use_cam != g_gfx.cam_2d_active ||
                          (g_gfx.cam_2d_active &&
                           std::memcmp(&g_gfx.cmds.back().cam, &g_gfx.cam_2d, sizeof(F1uxCamera2D)) != 0);
    if (need_new) {
        Batch2DCmd cmd{};
        cmd.index_offset = static_cast<uint32_t>(g_gfx.indices.size());
        cmd.index_count  = 0;
        cmd.view_id      = view_id;
        cmd.linear_smp   = linear;
        cmd.use_cam      = g_gfx.cam_2d_active;
        cmd.cam          = g_gfx.cam_2d;
        g_gfx.cmds.push_back(cmd);
    }

    const uint32_t base = static_cast<uint32_t>(g_gfx.vertices.size());
    g_gfx.vertices.push_back(v0);
    g_gfx.vertices.push_back(v1);
    g_gfx.vertices.push_back(v2);
    g_gfx.vertices.push_back(v3);

    g_gfx.indices.push_back(base + 0);
    g_gfx.indices.push_back(base + 1);
    g_gfx.indices.push_back(base + 2);
    g_gfx.indices.push_back(base + 0);
    g_gfx.indices.push_back(base + 2);
    g_gfx.indices.push_back(base + 3);

    g_gfx.cmds.back().index_count += 6;
}

void push_quad(const Batch2DVertex& v0, const Batch2DVertex& v1,
               const Batch2DVertex& v2, const Batch2DVertex& v3) {
    push_quad_tex(v0, v1, v2, v3, 0, false);
}

void push_sdf_box(float x, float y, float w, float h,
                  float radius, float thickness, float mode, F1uxColor c) {
    if (w <= 0.0f || h <= 0.0f) {
        return;
    }
    const float hw  = w * 0.5f;
    const float hh  = h * 0.5f;
    const float cx  = x + hw;
    const float cy  = y + hh;
    const float pad = 1.0f;

    const float x0 = cx - hw - pad;
    const float y0 = cy - hh - pad;
    const float x1 = cx + hw + pad;
    const float y1 = cy + hh + pad;

    const float u0 = -(hw + pad);
    const float v0 = -(hh + pad);
    const float u1 = +(hw + pad);
    const float v1 = +(hh + pad);

    push_quad(
        {x0, y0, mode, 0.0f, u0, v0, hw, hh, radius, thickness, c.r, c.g, c.b, c.a},
        {x1, y0, mode, 0.0f, u1, v0, hw, hh, radius, thickness, c.r, c.g, c.b, c.a},
        {x1, y1, mode, 0.0f, u1, v1, hw, hh, radius, thickness, c.r, c.g, c.b, c.a},
        {x0, y1, mode, 0.0f, u0, v1, hw, hh, radius, thickness, c.r, c.g, c.b, c.a}
    );
}

void ensure_ui_style_init() {
    if (!g_gfx.ui.style_initialized) {
        g_gfx.ui.style             = f1ux_style_default();
        g_gfx.ui.style_initialized = true;
    }
}

void init_2d_pipeline() {
    std::vector<uint32_t> atlas_pixels;
    build_font_atlas_rgba(atlas_pixels);

    sg_image_desc img_desc{};
    img_desc.width        = kAtlasWidth;
    img_desc.height       = kAtlasHeight;
    img_desc.pixel_format = SG_PIXELFORMAT_RGBA8;
    const sg_range atlas_range{atlas_pixels.data(), atlas_pixels.size() * sizeof(uint32_t)};
    img_desc.data  = atlas_range;
    g_gfx.font_img = sg_make_image(&img_desc);

    sg_view_desc view_desc{};
    view_desc.texture.image = g_gfx.font_img;
    g_gfx.font_view         = sg_make_view(&view_desc);

    sg_sampler_desc smp_desc{};
    smp_desc.min_filter = SG_FILTER_NEAREST;
    smp_desc.mag_filter = SG_FILTER_NEAREST;
    smp_desc.wrap_u     = SG_WRAP_CLAMP_TO_EDGE;
    smp_desc.wrap_v     = SG_WRAP_CLAMP_TO_EDGE;
    g_gfx.font_smp      = sg_make_sampler(&smp_desc);

    sg_sampler_desc smp_lin{};
    smp_lin.min_filter = SG_FILTER_LINEAR;
    smp_lin.mag_filter = SG_FILTER_LINEAR;
    smp_lin.wrap_u     = SG_WRAP_CLAMP_TO_EDGE;
    smp_lin.wrap_v     = SG_WRAP_CLAMP_TO_EDGE;
    g_gfx.font_smp_linear = sg_make_sampler(&smp_lin);

    sg_buffer_desc vb_desc{};
    vb_desc.size                  = static_cast<size_t>(kMaxBatchVertices) * sizeof(Batch2DVertex);
    vb_desc.usage.vertex_buffer   = true;
    vb_desc.usage.write_transient = true;
    g_gfx.vbuf_2d = sg_make_buffer(&vb_desc);

    sg_buffer_desc ib_desc{};
    ib_desc.size                  = static_cast<size_t>(kMaxBatchIndices) * sizeof(uint32_t);
    ib_desc.usage.index_buffer    = true;
    ib_desc.usage.write_transient = true;
    g_gfx.ibuf_2d = sg_make_buffer(&ib_desc);

    sg_shader_desc shd_desc{};
    shd_desc.attrs[0].glsl_name     = "a_pos";
    shd_desc.attrs[0].hlsl_sem_name = "ATTR";
    shd_desc.attrs[0].hlsl_sem_index = 0;
    shd_desc.attrs[1].glsl_name     = "a_uv";
    shd_desc.attrs[1].hlsl_sem_name = "ATTR";
    shd_desc.attrs[1].hlsl_sem_index = 1;
    shd_desc.attrs[2].glsl_name     = "a_params";
    shd_desc.attrs[2].hlsl_sem_name = "ATTR";
    shd_desc.attrs[2].hlsl_sem_index = 2;
    shd_desc.attrs[3].glsl_name     = "a_color";
    shd_desc.attrs[3].hlsl_sem_name = "ATTR";
    shd_desc.attrs[3].hlsl_sem_index = 3;

    shd_desc.uniform_blocks[0].stage                         = SG_SHADERSTAGE_VERTEX;
    shd_desc.uniform_blocks[0].size                          = sizeof(Batch2DUniforms);
    shd_desc.uniform_blocks[0].hlsl_register_b_n             = 0;
    shd_desc.uniform_blocks[0].msl_buffer_n                  = 0;
    shd_desc.uniform_blocks[0].glsl_uniforms[0].type         = SG_UNIFORMTYPE_FLOAT4;
    shd_desc.uniform_blocks[0].glsl_uniforms[0].glsl_name    = "u_screen";
    shd_desc.uniform_blocks[0].glsl_uniforms[1].type         = SG_UNIFORMTYPE_FLOAT4;
    shd_desc.uniform_blocks[0].glsl_uniforms[1].glsl_name    = "u_cam";

    shd_desc.views[0].texture.stage                          = SG_SHADERSTAGE_FRAGMENT;
    shd_desc.views[0].texture.hlsl_register_t_n              = 0;
    shd_desc.views[0].texture.msl_texture_n                  = 0;
    shd_desc.samplers[0].stage                               = SG_SHADERSTAGE_FRAGMENT;
    shd_desc.samplers[0].hlsl_register_s_n                   = 0;
    shd_desc.samplers[0].msl_sampler_n                       = 0;
    shd_desc.texture_sampler_pairs[0].stage                  = SG_SHADERSTAGE_FRAGMENT;
    shd_desc.texture_sampler_pairs[0].view_slot              = 0;
    shd_desc.texture_sampler_pairs[0].sampler_slot           = 0;
    shd_desc.texture_sampler_pairs[0].glsl_name              = "u_tex";

#if defined(SOKOL_D3D11)
    shd_desc.vertex_func.source         = kHlslVs2D;
    shd_desc.vertex_func.d3d11_target   = "vs_5_0";
    shd_desc.fragment_func.source       = kHlslFs2D;
    shd_desc.fragment_func.d3d11_target = "ps_5_0";
#elif defined(SOKOL_METAL)
    shd_desc.vertex_func.source   = kMslVs2D;
    shd_desc.vertex_func.entry    = "_main";
    shd_desc.fragment_func.source = kMslFs2D;
    shd_desc.fragment_func.entry  = "_main";
#else
    shd_desc.vertex_func.source   = kGlslVs2D;
    shd_desc.fragment_func.source = kGlslFs2D;
#endif

    g_gfx.shd_2d = sg_make_shader(&shd_desc);

    sg_pipeline_desc pip_desc{};
    pip_desc.shader                                = g_gfx.shd_2d;
    pip_desc.index_type                            = SG_INDEXTYPE_UINT32;
    pip_desc.layout.buffers[0].stride              = sizeof(Batch2DVertex);
    pip_desc.layout.attrs[0].format                = SG_VERTEXFORMAT_FLOAT4;
    pip_desc.layout.attrs[0].offset                = offsetof(Batch2DVertex, x);
    pip_desc.layout.attrs[1].format                = SG_VERTEXFORMAT_FLOAT2;
    pip_desc.layout.attrs[1].offset                = offsetof(Batch2DVertex, u);
    pip_desc.layout.attrs[2].format                = SG_VERTEXFORMAT_FLOAT4;
    pip_desc.layout.attrs[2].offset                = offsetof(Batch2DVertex, half_w);
    pip_desc.layout.attrs[3].format                = SG_VERTEXFORMAT_FLOAT4;
    pip_desc.layout.attrs[3].offset                = offsetof(Batch2DVertex, r);
    pip_desc.colors[0].blend.enabled               = true;
    pip_desc.colors[0].blend.src_factor_rgb        = SG_BLENDFACTOR_SRC_ALPHA;
    pip_desc.colors[0].blend.dst_factor_rgb        = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    pip_desc.colors[0].blend.src_factor_alpha      = SG_BLENDFACTOR_ONE;
    pip_desc.colors[0].blend.dst_factor_alpha      = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    g_gfx.pip_2d                                   = sg_make_pipeline(&pip_desc);
}

void sokol_init_cb() {
    sg_desc sg_init{};
    sg_init.environment = query_sg_env();
    sg_setup(&sg_init);

    sgl_desc_t sgl_init{};
    sgl_setup(&sgl_init);

    sg_pipeline_desc pip3d{};
    pip3d.depth.write_enabled            = true;
    pip3d.depth.compare                  = SG_COMPAREFUNC_LESS_EQUAL;
    pip3d.cull_mode                      = SG_CULLMODE_NONE;
    pip3d.colors[0].blend.enabled        = true;
    pip3d.colors[0].blend.src_factor_rgb = SG_BLENDFACTOR_SRC_ALPHA;
    pip3d.colors[0].blend.dst_factor_rgb = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    g_gfx.pip_3d                         = sgl_make_pipeline(&pip3d);

    init_2d_pipeline();

    stm_setup();
    g_gfx.start_ticks      = stm_now();
    g_gfx.last_frame_ticks = g_gfx.start_ticks;
    g_gfx.initialized      = true;
    ensure_ui_style_init();

    g_gfx.vertices.reserve(4096);
    g_gfx.indices.reserve(6144);

    if (g_gfx.config.init_cb) {
        g_gfx.config.init_cb(g_gfx.config.user_data);
    }
#if !F1UX_USE_GLFW
    if (g_win_mode) {
    #if defined(_WIN32)
        SwitchToFiber(g_caller_fiber);
    #else
        swapcontext(&g_sapp_ctx, &g_caller_ctx);
    #endif
    }
#endif
}

void sokol_frame_begin_step() {
    const uint64_t now   = stm_now();
    const uint64_t lap   = now - g_gfx.last_frame_ticks;
    g_gfx.last_frame_ticks = now;

    double dt = stm_sec(lap);
    if (dt < 0.0 || dt > 0.25) {
        dt = 1.0 / 60.0;
    }
    g_gfx.delta_time   = static_cast<float>(dt);
    g_gfx.elapsed_time = stm_sec(now - g_gfx.start_ticks);

    g_gfx.fps_accum_time += g_gfx.delta_time;
    g_gfx.fps_accum_frames += 1;
    if (g_gfx.fps_accum_time >= 0.5f) {
        g_gfx.current_fps      = static_cast<int32_t>(
            static_cast<float>(g_gfx.fps_accum_frames) / g_gfx.fps_accum_time + 0.5f);
        g_gfx.fps_accum_time   = 0.0f;
        g_gfx.fps_accum_frames = 0;
    }

    g_gfx.in_frame         = false;
    g_gfx.used_3d_in_frame = false;
    g_gfx.vertices.clear();
    g_gfx.indices.clear();
    g_gfx.cmds.clear();
    g_gfx.cam_2d_active    = false;
}

void sokol_frame_end_step() {
    std::memcpy(g_gfx.keys_prev,  g_gfx.keys_curr,  sizeof(g_gfx.keys_curr));
    std::memset(g_gfx.keys_pulse, 0,                sizeof(g_gfx.keys_pulse));
    std::memcpy(g_gfx.mouse_prev, g_gfx.mouse_curr, sizeof(g_gfx.mouse_curr));
    g_gfx.mouse_dx    = 0.0f;
    g_gfx.mouse_dy    = 0.0f;
    g_gfx.mouse_wheel = 0.0f;
}

void sokol_frame_cb() {
    sokol_frame_begin_step();

#if !F1UX_USE_GLFW
    if (g_win_mode) {
    #if defined(_WIN32)
        SwitchToFiber(g_caller_fiber);
    #else
        swapcontext(&g_sapp_ctx, &g_caller_ctx);
    #endif
        if (g_gfx.in_frame) {
            f1ux_end_frame();
        }
        sokol_frame_end_step();
        return;
    }
#endif

    if (g_gfx.config.frame_cb) {
        g_gfx.config.frame_cb(g_gfx.config.user_data);
    }
    if (g_gfx.in_frame) {
        f1ux_end_frame();
    }

    sokol_frame_end_step();
}

void sokol_cleanup_cb() {    if (g_gfx.config.cleanup_cb) {
        g_gfx.config.cleanup_cb(g_gfx.config.user_data);
    }
    sgl_destroy_pipeline(g_gfx.pip_3d);
    sg_destroy_pipeline(g_gfx.pip_2d);
    sg_destroy_shader(g_gfx.shd_2d);
    sg_destroy_buffer(g_gfx.vbuf_2d);
    sg_destroy_buffer(g_gfx.ibuf_2d);
    sg_destroy_view(g_gfx.font_view);
    sg_destroy_image(g_gfx.font_img);
    sg_destroy_sampler(g_gfx.font_smp);
    sg_destroy_sampler(g_gfx.font_smp_linear);
    font_cleanup();
    sgl_shutdown();
    sg_shutdown();
    g_gfx.initialized = false;
#if !F1UX_USE_GLFW
    if (g_win_mode) {
        g_win_closed = true;
    #if defined(_WIN32)
        SwitchToFiber(g_caller_fiber);
    #else
        swapcontext(&g_sapp_ctx, &g_caller_ctx);
    #endif
    }
#endif
}

#if F1UX_USE_GLFW
void glfw_key_cb(GLFWwindow*, int key, int, int action, int) {
    if (key >= 0 && key < kMaxKeys) {
        if (action == GLFW_PRESS || action == GLFW_REPEAT) {
            g_gfx.keys_curr[key]  = true;
            g_gfx.keys_pulse[key] = true;
        } else if (action == GLFW_RELEASE) {
            g_gfx.keys_curr[key] = false;
        }
    }
}
void glfw_mouse_btn_cb(GLFWwindow*, int button, int action, int) {
    if (button >= 0 && button < kMaxMouseButtons) {
        if (action == GLFW_PRESS)        g_gfx.mouse_curr[button] = true;
        else if (action == GLFW_RELEASE) g_gfx.mouse_curr[button] = false;
    }
}
void glfw_cursor_pos_cb(GLFWwindow*, double xpos, double ypos) {
    const float nx = static_cast<float>(xpos);
    const float ny = static_cast<float>(ypos);
    if (g_gfx.has_prev_mouse) {
        g_gfx.mouse_dx += nx - g_gfx.mouse_x;
        g_gfx.mouse_dy += ny - g_gfx.mouse_y;
    }
    g_gfx.mouse_x        = nx;
    g_gfx.mouse_y        = ny;
    g_gfx.has_prev_mouse = true;
}
void glfw_scroll_cb(GLFWwindow*, double, double yoffset) {
    g_gfx.mouse_wheel += static_cast<float>(yoffset);
}
void glfw_char_cb(GLFWwindow*, unsigned int cp) {
    text_input_push(cp);
}
#else
void sokol_event_cb(const sapp_event* ev) {
    if (!ev) {
        return;
    }
    switch (ev->type) {
        case SAPP_EVENTTYPE_KEY_DOWN: {
            const int code = static_cast<int>(ev->key_code);
            if (code >= 0 && code < kMaxKeys) {
                g_gfx.keys_curr[code]  = true;
                g_gfx.keys_pulse[code] = true;
            }
            break;
        }
        case SAPP_EVENTTYPE_KEY_UP: {
            const int code = static_cast<int>(ev->key_code);
            if (code >= 0 && code < kMaxKeys) {
                g_gfx.keys_curr[code] = false;
            }
            break;
        }
        case SAPP_EVENTTYPE_MOUSE_DOWN: {
            const int btn = static_cast<int>(ev->mouse_button);
            if (btn >= 0 && btn < kMaxMouseButtons) {
                g_gfx.mouse_curr[btn] = true;
            }
            break;
        }
        case SAPP_EVENTTYPE_MOUSE_UP: {
            const int btn = static_cast<int>(ev->mouse_button);
            if (btn >= 0 && btn < kMaxMouseButtons) {
                g_gfx.mouse_curr[btn] = false;
            }
            break;
        }
        case SAPP_EVENTTYPE_MOUSE_MOVE: {
            const float dpi = sapp_dpi_scale() > 0.0f ? sapp_dpi_scale() : 1.0f;
            const float nx  = ev->mouse_x / dpi;
            const float ny  = ev->mouse_y / dpi;
            if (sapp_mouse_locked()) {
                g_gfx.mouse_dx += ev->mouse_dx / dpi;
                g_gfx.mouse_dy += ev->mouse_dy / dpi;
            } else if (g_gfx.has_prev_mouse) {
                g_gfx.mouse_dx += nx - g_gfx.mouse_x;
                g_gfx.mouse_dy += ny - g_gfx.mouse_y;
            }
            g_gfx.mouse_x        = nx;
            g_gfx.mouse_y        = ny;
            g_gfx.has_prev_mouse = true;
            break;
        }
        case SAPP_EVENTTYPE_MOUSE_SCROLL:
            g_gfx.mouse_wheel += ev->scroll_y;
            break;
        case SAPP_EVENTTYPE_CHAR:
            text_input_push(static_cast<uint32_t>(ev->char_code));
            break;
        default:
            break;
    }
}
#endif

F1uxVec3 vec3_sub(F1uxVec3 a, F1uxVec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
F1uxVec3 vec3_cross(F1uxVec3 a, F1uxVec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
float vec3_dot(F1uxVec3 a, F1uxVec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
F1uxVec3 vec3_norm(F1uxVec3 v) {
    const float len = std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
    if (len < 1e-6f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const float inv = 1.0f / len;
    return {v.x * inv, v.y * inv, v.z * inv};
}

F1uxColor scale_rgb(F1uxColor c, float k) {
    return {
        std::clamp(c.r * k, 0.0f, 1.0f),
        std::clamp(c.g * k, 0.0f, 1.0f),
        std::clamp(c.b * k, 0.0f, 1.0f),
        c.a
    };
}

void emit_cube_face(float x0, float y0, float z0,
                    float x1, float y1, float z1,
                    float x2, float y2, float z2,
                    float x3, float y3, float z3, F1uxColor c) {
    sgl_c4f(c.r, c.g, c.b, c.a);
    sgl_v3f(x0, y0, z0); sgl_v3f(x1, y1, z1); sgl_v3f(x2, y2, z2);
    sgl_v3f(x0, y0, z0); sgl_v3f(x2, y2, z2); sgl_v3f(x3, y3, z3);
}

int parse_obj_index(const std::string& token, int total_count) {
    if (token.empty()) {
        return -1;
    }
    const int idx = std::stoi(token);
    if (idx > 0) {
        return idx - 1;
    }
    if (idx < 0) {
        return total_count + idx;
    }
    return -1;
}

uint32_t next_utf8_ascii_fallback(const char*& p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) {
        ++p;
        return c;
    }
    ++p;
    while ((*p & 0xC0) == 0x80) {
        ++p;
    }
    return '?';
}

/* Нормальный UTF-8 декодер — для TrueType-пути (кириллица и прочее) */
uint32_t next_utf8_cp(const char*& p) {
    const unsigned char c = static_cast<unsigned char>(*p);
    if (c < 0x80) {
        ++p;
        return c;
    }
    int extra = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0)      { extra = 1; cp = c & 0x1Fu; }
    else if ((c & 0xF0) == 0xE0) { extra = 2; cp = c & 0x0Fu; }
    else if ((c & 0xF8) == 0xF0) { extra = 3; cp = c & 0x07u; }
    else {
        ++p;
        return '?';
    }
    ++p;
    for (int i = 0; i < extra; ++i) {
        if ((static_cast<unsigned char>(*p) & 0xC0) != 0x80) {
            return '?';
        }
        cp = (cp << 6) | (static_cast<unsigned char>(*p) & 0x3Fu);
        ++p;
    }
    return cp;
}

/* ------------------------------------------------------------------------- */
/*  TrueType-шрифты: растеризация в атлас, отрисовка с антиалиасингом         */
/* ------------------------------------------------------------------------- */

constexpr int kFontAtlasW  = 1024;
constexpr int kFontAtlasH  = 1024;
constexpr int kFontBasePx  = 32;
constexpr int kFontCpFirst = 0x20;
constexpr int kFontCpLast  = 0x2200;   /* ASCII + кириллица + «» № … — ‘ ’ “ ” */
constexpr int kMaxFonts    = 2;

struct FontGlyph {
    float xoff = 0.0f, yoff = 0.0f, w = 0.0f, h = 0.0f;
    float u0 = 0.0f, v0 = 0.0f, u1 = 0.0f, v1 = 0.0f;
    float adv = 0.0f;
    bool  has = false;
};

struct FontData {
    bool      valid     = false;
    int       base_px   = kFontBasePx;
    float     ascent    = 0.0f;
    float     descent   = 0.0f;
    float     line_gap  = 0.0f;
    float     space_adv = 0.0f;
    sg_image  img{};
    sg_view   view{};
    FontGlyph glyphs[kFontCpLast - kFontCpFirst + 1];
};

FontData  g_fonts[kMaxFonts];
FontData* g_font_active = nullptr;

void font_cleanup() {
    for (auto& f : g_fonts) {
        if (f.valid) {
            sg_destroy_view(f.view);
            sg_destroy_image(f.img);
            f.valid = false;
        }
    }
    g_font_active = nullptr;
}

FontData* font_slot_from_ptr(void* p) {
    for (auto& f : g_fonts) {
        if (p == static_cast<void*>(&f)) {
            return &f;
        }
    }
    return nullptr;
}

const FontGlyph* font_find_glyph(const FontData* f, uint32_t cp) {
    if (!f || !f->valid || cp < kFontCpFirst || cp > kFontCpLast) {
        return nullptr;
    }
    const FontGlyph& g = f->glyphs[cp - kFontCpFirst];
    return g.has ? &g : nullptr;
}

FontData* font_load_file(const char* path, int32_t pixel_size) {
    if (!path || !*path) {
        return nullptr;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        return nullptr;
    }
    std::vector<unsigned char> ttf((std::istreambuf_iterator<char>(file)),
                                    std::istreambuf_iterator<char>());
    if (ttf.size() < 256) {
        return nullptr;
    }
    stbtt_fontinfo info{};
    const int off = stbtt_GetFontOffsetForIndex(ttf.data(), 0);
    if (off < 0 || !stbtt_InitFont(&info, ttf.data(), off)) {
        return nullptr;
    }

    FontData* slot = nullptr;
    for (auto& s : g_fonts) {
        if (!s.valid) {
            slot = &s;
            break;
        }
    }
    if (!slot) {
        slot = &g_fonts[0];
        if (slot->valid) {
            sg_destroy_view(slot->view);
            sg_destroy_image(slot->img);
        }
    }
    *slot = FontData{};

    const int base = (pixel_size >= 8 && pixel_size <= 96) ? pixel_size : kFontBasePx;
    int asc = 0, desc = 0, gap = 0;
    stbtt_GetFontVMetrics(&info, &asc, &desc, &gap);
    const float stb_scale = stbtt_ScaleForPixelHeight(&info, static_cast<float>(base));
    slot->base_px  = base;
    slot->ascent   = static_cast<float>(asc) * stb_scale;
    slot->descent  = static_cast<float>(desc) * stb_scale;
    slot->line_gap = static_cast<float>(gap) * stb_scale;

    std::vector<unsigned char> alpha(static_cast<size_t>(kFontAtlasW) * kFontAtlasH, 0);
    stbtt_pack_context pc{};
    if (!stbtt_PackBegin(&pc, alpha.data(), kFontAtlasW, kFontAtlasH, 0, 1, nullptr)) {
        return nullptr;
    }
    stbtt_PackSetOversampling(&pc, 2, 2);

    auto store = [&](uint32_t cp, const stbtt_packedchar& ch) {
        if (cp < kFontCpFirst || cp > kFontCpLast) {
            return;
        }
        FontGlyph& g = slot->glyphs[cp - kFontCpFirst];
        if (ch.x1 < ch.x0 || ch.y1 < ch.y0) {
            return;
        }
        g.has = true;
        g.xoff = ch.xoff;
        g.yoff = ch.yoff;
        /* битмап упакован с oversampling 2x — геометрию возвращаем в пиксели шрифта */
        g.w    = static_cast<float>(ch.x1 - ch.x0) * 0.5f;
        g.h    = static_cast<float>(ch.y1 - ch.y0) * 0.5f;
        g.u0   = static_cast<float>(ch.x0) / static_cast<float>(kFontAtlasW);
        g.v0   = static_cast<float>(ch.y0) / static_cast<float>(kFontAtlasH);
        g.u1   = static_cast<float>(ch.x1) / static_cast<float>(kFontAtlasW);
        g.v1   = static_cast<float>(ch.y1) / static_cast<float>(kFontAtlasH);
        g.adv  = ch.xadvance;
    };

    const int ranges[3][2] = {
        {0x0020, 0x007F},
        {0x0400, 0x0460},
        {0x2010, 0x2030},
    };
    for (const auto& r : ranges) {
        const int count = r[1] - r[0];
        std::vector<stbtt_packedchar> chars(static_cast<size_t>(count));
        stbtt_pack_range pr{};
        pr.font_size                       = static_cast<float>(base);
        pr.first_unicode_codepoint_in_range = r[0];
        pr.num_chars                       = count;
        pr.chardata_for_range              = chars.data();
        pr.h_oversample                    = 2;
        pr.v_oversample                    = 2;
        if (!stbtt_PackFontRanges(&pc, ttf.data(), 0, &pr, 1)) {
            continue;
        }
        for (int i = 0; i < count; ++i) {
            store(static_cast<uint32_t>(r[0] + i), chars[static_cast<size_t>(i)]);
        }
    }
    const uint32_t extras[4] = {0x00AB, 0x00BB, 0x00B0, 0x2116};
    for (uint32_t cp : extras) {
        stbtt_packedchar ch{};
        stbtt_pack_range pr{};
        pr.font_size                        = static_cast<float>(base);
        pr.first_unicode_codepoint_in_range = static_cast<int>(cp);
        pr.num_chars                        = 1;
        pr.chardata_for_range               = &ch;
        pr.h_oversample                     = 2;
        pr.v_oversample                     = 2;
        if (!stbtt_PackFontRanges(&pc, ttf.data(), 0, &pr, 1)) {
            continue;
        }
        store(cp, ch);
    }
    stbtt_PackEnd(&pc);

    std::vector<uint32_t> rgba(static_cast<size_t>(kFontAtlasW) * kFontAtlasH);
    for (size_t i = 0; i < rgba.size(); ++i) {
        rgba[i] = (static_cast<uint32_t>(alpha[i]) << 24) | 0x00FFFFFFu;
    }

    sg_image_desc img{};
    img.width        = kFontAtlasW;
    img.height       = kFontAtlasH;
    img.pixel_format = SG_PIXELFORMAT_RGBA8;
    img.data         = {rgba.data(), rgba.size() * sizeof(uint32_t)};
    slot->img        = sg_make_image(&img);

    sg_view_desc vd{};
    vd.texture.image = slot->img;
    slot->view       = sg_make_view(&vd);

    const FontGlyph* sp = font_find_glyph(slot, ' ');
    slot->space_adv = sp ? sp->adv : static_cast<float>(base) * 0.5f;
    slot->valid     = true;
    return slot;
}

void draw_text_ttf(const char* text, int64_t len, float x, float y,
                   float font_size, F1uxColor color) {
    FontData* f = g_font_active;
    if (!f || !f->valid || !text || len <= 0) {
        return;
    }
    const float sz = (font_size > 1.0f) ? font_size : static_cast<float>(f->base_px);
    const float sc = sz / static_cast<float>(f->base_px);
    const float line_adv = (f->ascent - f->descent + f->line_gap) * sc;

    float pen_x = x;
    float base_y = y + f->ascent * sc;

    int64_t i = 0;
    while (i < len) {
        const char* p = text + i;
        const uint32_t ch = next_utf8_cp(p);
        i = static_cast<int64_t>(p - text);
        if (ch == '\n') {
            pen_x = x;
            base_y += line_adv;
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '\t') {
            pen_x += f->space_adv * 4.0f * sc;
            continue;
        }
        if (ch == ' ') {
            pen_x += f->space_adv * sc;
            continue;
        }
        const FontGlyph* g = font_find_glyph(f, ch);
        if (!g) {
            pen_x += f->space_adv * sc;
            continue;
        }
        const float gx = pen_x + g->xoff * sc;
        const float gy = base_y + g->yoff * sc;
        const float gw = g->w * sc;
        const float gh = g->h * sc;
        if (gw > 0.0f && gh > 0.0f) {
            push_quad(
                {gx,      gy,      0.0f, 0.0f, g->u0, g->v0, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {gx + gw, gy,      0.0f, 0.0f, g->u1, g->v0, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {gx + gw, gy + gh, 0.0f, 0.0f, g->u1, g->v1, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {gx,      gy + gh, 0.0f, 0.0f, g->u0, g->v1, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a}
            );
        }
        pen_x += g->adv * sc;
    }
}

float measure_text_ttf(const char* text, int64_t len, float font_size) {
    FontData* f = g_font_active;
    if (!f || !f->valid || !text || len <= 0) {
        return 0.0f;
    }
    const float sz = (font_size > 1.0f) ? font_size : static_cast<float>(f->base_px);
    const float sc = sz / static_cast<float>(f->base_px);
    float pen = 0.0f, max_w = 0.0f;
    int64_t i = 0;
    while (i < len) {
        const char* p = text + i;
        const uint32_t ch = next_utf8_cp(p);
        i = static_cast<int64_t>(p - text);
        if (ch == '\n') {
            max_w = std::max(max_w, pen);
            pen = 0.0f;
            continue;
        }
        if (ch == '\r') {
            continue;
        }
        if (ch == '\t') {
            pen += f->space_adv * 4.0f * sc;
            continue;
        }
        const FontGlyph* g = font_find_glyph(f, ch);
        pen += (g ? g->adv : f->space_adv) * sc;
    }
    return std::max(max_w, pen);
}


} // namespace

extern "C" {

void f1ux_gfx_run(const F1uxGfxConfig* config) {
    if (!config) {
        return;
    }
    g_gfx = GfxState{};
    g_gfx.config = *config;

#if F1UX_USE_GLFW
    if (!glfwInit()) {
        std::fprintf(stderr, "f1ux_gfx_run: glfwInit() failed\n");
        return;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    const int w = (config->width > 0) ? config->width : 1280;
    const int h = (config->height > 0) ? config->height : 720;
    const char* title = config->title ? config->title : "F1ux Application";
    g_glfw_win = glfwCreateWindow(w, h, title, nullptr, nullptr);
    if (!g_glfw_win) {
        std::fprintf(stderr, "f1ux_gfx_run: glfwCreateWindow() failed\n");
        glfwTerminate();
        return;
    }
    glfwMakeContextCurrent(g_glfw_win);
    glfwSwapInterval(config->vsync ? 1 : 0);
    glfwSetKeyCallback(g_glfw_win, glfw_key_cb);
    glfwSetMouseButtonCallback(g_glfw_win, glfw_mouse_btn_cb);
    glfwSetCursorPosCallback(g_glfw_win, glfw_cursor_pos_cb);
    glfwSetScrollCallback(g_glfw_win, glfw_scroll_cb);

    glfwSetCharCallback(g_glfw_win, glfw_char_cb);
    sokol_init_cb();
    while (!glfwWindowShouldClose(g_glfw_win)) {
        glfwPollEvents();
        sokol_frame_cb();
        glfwSwapBuffers(g_glfw_win);
    }
    sokol_cleanup_cb();
    glfwDestroyWindow(g_glfw_win);
    g_glfw_win = nullptr;
    glfwTerminate();
#else
    sapp_desc desc{};
    desc.init_cb       = sokol_init_cb;
    desc.frame_cb      = sokol_frame_cb;
    desc.cleanup_cb    = sokol_cleanup_cb;
    desc.event_cb      = sokol_event_cb;
    desc.width         = (config->width > 0) ? config->width : 1280;
    desc.height        = (config->height > 0) ? config->height : 720;
    desc.sample_count  = (config->sample_count > 0) ? config->sample_count : 1;
    desc.high_dpi      = config->high_dpi;
    desc.swap_interval = config->vsync ? 1 : 0;
    desc.enable_clipboard = true;
    desc.clipboard_size   = 64 * 1024;
    desc.window_title  = config->title ? config->title : "F1ux Application";
    sapp_run(&desc);
#endif
}

void f1ux_gfx_run_loop(int32_t width, int32_t height, const char* title,
                       F1uxGfxCallback frame_cb, void* user_data) {
    F1uxGfxConfig cfg{};
    cfg.width        = width;
    cfg.height       = height;
    cfg.title        = title;
    cfg.sample_count = 4;
    cfg.high_dpi     = true;
    cfg.vsync        = true;
    cfg.frame_cb     = frame_cb;
    cfg.user_data    = user_data;
    f1ux_gfx_run(&cfg);
}

static bool g_vsync_enabled = true;

void f1ux_gfx_set_vsync(bool enabled) {
    g_vsync_enabled = enabled;
#if F1UX_USE_GLFW
    if (g_glfw_win) {
        glfwSwapInterval(enabled ? 1 : 0);
    }
#endif
}

void f1ux_gfx_quit(void) {
    if (g_gfx.initialized) {
#if F1UX_USE_GLFW
        if (g_glfw_win) glfwSetWindowShouldClose(g_glfw_win, GLFW_TRUE);
#else
        sapp_request_quit();
#endif
    }
}

#if !F1UX_USE_GLFW
static sapp_desc make_win_sapp_desc(const char* title, int32_t width, int32_t height) {
    sapp_desc desc{};
    desc.init_cb       = sokol_init_cb;
    desc.frame_cb      = sokol_frame_cb;
    desc.cleanup_cb    = sokol_cleanup_cb;
    desc.event_cb      = sokol_event_cb;
    desc.width         = (width > 0) ? width : 1280;
    desc.height        = (height > 0) ? height : 720;
    desc.sample_count  = 1;
    desc.high_dpi      = true;
    desc.swap_interval = g_vsync_enabled ? 1 : 0;
    desc.enable_clipboard = true;
    desc.clipboard_size   = 64 * 1024;
    desc.window_title  = title ? title : "F1ux Application";
    return desc;
}
#if defined(_WIN32)
static VOID CALLBACK sokol_fiber_proc(PVOID) {
    sapp_desc d = make_win_sapp_desc(g_gfx.config.title, g_gfx.config.width, g_gfx.config.height);
    sapp_run(&d);
    g_win_closed = true;
    SwitchToFiber(g_caller_fiber);
}
#else
static void sokol_ucontext_proc() {
    sapp_desc d = make_win_sapp_desc(g_gfx.config.title, g_gfx.config.width, g_gfx.config.height);
    sapp_run(&d);
    g_win_closed = true;
    swapcontext(&g_sapp_ctx, &g_caller_ctx);
}
#endif
#endif

void* f1ux_window_open(const char* title, int32_t width, int32_t height) {
    g_gfx = GfxState{};
    g_gfx.config.width  = (width > 0) ? width : 1280;
    g_gfx.config.height = (height > 0) ? height : 720;
    g_gfx.config.title  = title ? title : "F1ux Application";
    g_gfx.config.vsync  = true;

#if F1UX_USE_GLFW
    if (!glfwInit()) {
        std::fprintf(stderr, "f1ux_window_open: glfwInit() failed\n");
        return nullptr;
    }
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
    g_glfw_win = glfwCreateWindow(g_gfx.config.width, g_gfx.config.height, g_gfx.config.title, nullptr, nullptr);
    if (!g_glfw_win) {
        std::fprintf(stderr, "f1ux_window_open: glfwCreateWindow() failed\n");
        glfwTerminate();
        return nullptr;
    }
    glfwMakeContextCurrent(g_glfw_win);
    glfwSwapInterval(g_vsync_enabled ? 1 : 0);
    glfwSetKeyCallback(g_glfw_win, glfw_key_cb);
    glfwSetMouseButtonCallback(g_glfw_win, glfw_mouse_btn_cb);
    glfwSetCursorPosCallback(g_glfw_win, glfw_cursor_pos_cb);
    glfwSetScrollCallback(g_glfw_win, glfw_scroll_cb);
    glfwSetCharCallback(g_glfw_win, glfw_char_cb);
    sokol_init_cb();
    return static_cast<void*>(g_glfw_win);
#elif defined(_WIN32)
    g_win_mode   = true;
    g_win_closed = false;
    g_caller_fiber = IsThreadAFiber() ? GetCurrentFiber() : ConvertThreadToFiber(nullptr);
    g_sapp_fiber   = CreateFiber(0, sokol_fiber_proc, nullptr);
    SwitchToFiber(g_sapp_fiber);
    return reinterpret_cast<void*>(1);
#else
    g_win_mode   = true;
    g_win_closed = false;
    g_sapp_stack.resize(1 << 20);
    getcontext(&g_sapp_ctx);
    g_sapp_ctx.uc_stack.ss_sp   = g_sapp_stack.data();
    g_sapp_ctx.uc_stack.ss_size = g_sapp_stack.size();
    g_sapp_ctx.uc_link          = &g_caller_ctx;
    makecontext(&g_sapp_ctx, sokol_ucontext_proc, 0);
    swapcontext(&g_caller_ctx, &g_sapp_ctx);
    return reinterpret_cast<void*>(1);
#endif
}

bool f1ux_window_is_open(void* win) {
    if (!win) return false;
#if F1UX_USE_GLFW
    if (!g_glfw_win) return false;
    glfwPollEvents();
    if (glfwWindowShouldClose(g_glfw_win)) {
        sokol_cleanup_cb();
        glfwDestroyWindow(g_glfw_win);
        g_glfw_win = nullptr;
        glfwTerminate();
        return false;
    }
    sokol_frame_begin_step();
    return true;
#else
    /* В fiber-режиме единственная точка синхронизации с sapp — present().
       Переключение здесь запускало лишний пустой кадр (и чистило ввод). */
    return !g_win_closed;
#endif
}

void f1ux_window_present(void* win) {
    if (!win) return;
    text_input_clear();
#if F1UX_USE_GLFW
    if (g_gfx.in_frame) f1ux_end_frame();
    if (g_glfw_win) glfwSwapBuffers(g_glfw_win);
    sokol_frame_end_step();
#elif defined(_WIN32)
    if (!g_win_closed) SwitchToFiber(g_sapp_fiber);
#else
    if (!g_win_closed) swapcontext(&g_caller_ctx, &g_sapp_ctx);
#endif
}

void f1ux_window_close(void* win) {
    if (!win) return;
    f1ux_gfx_quit();
}

void f1ux_begin_frame(F1uxColor clear_color) {
    g_gfx.clear_color      = clear_color;
    g_gfx.in_frame         = true;
    g_gfx.used_3d_in_frame = false;
    g_gfx.vertices.clear();
    g_gfx.indices.clear();
    g_gfx.cmds.clear();
    g_gfx.cam_2d_active    = false;
    ensure_ui_style_init();
}

void f1ux_end_frame(void) {
    if (!g_gfx.initialized) {
        return;
    }

    if (!g_gfx.indices.empty()) {
        sg_write_buffer_desc wv{};
        wv.src.data   = {g_gfx.vertices.data(), g_gfx.vertices.size() * sizeof(Batch2DVertex)};
        wv.dst.buffer = g_gfx.vbuf_2d;
        sg_write_buffer_transient(&wv);

        sg_write_buffer_desc wi{};
        wi.src.data   = {g_gfx.indices.data(), g_gfx.indices.size() * sizeof(uint32_t)};
        wi.dst.buffer = g_gfx.ibuf_2d;
        sg_write_buffer_transient(&wi);
    }

    sg_pass pass{};
    pass.action.colors[0].load_action = SG_LOADACTION_CLEAR;
    pass.action.colors[0].clear_value = {
        g_gfx.clear_color.r, g_gfx.clear_color.g,
        g_gfx.clear_color.b, g_gfx.clear_color.a
    };
    pass.swapchain = query_sg_swapchain();
    sg_begin_pass(&pass);

    int32_t draw_calls = 0;

    if (g_gfx.used_3d_in_frame) {
        sgl_draw();
        draw_calls += 1;
    }

    f1ux_gfx3d_render_pass();

    if (!g_gfx.indices.empty()) {
        sg_apply_pipeline(g_gfx.pip_2d);
        const float sw = static_cast<float>(f1ux_screen_width());
        const float sh = static_cast<float>(f1ux_screen_height());
        for (const auto& cmd : g_gfx.cmds) {
            if (cmd.index_count == 0) continue;
            sg_bindings bind{};
            bind.vertex_buffers[0] = g_gfx.vbuf_2d;
            bind.index_buffer      = g_gfx.ibuf_2d;
            bind.views[0].id       = cmd.view_id;
            bind.samplers[0]       = cmd.linear_smp ? g_gfx.font_smp_linear : g_gfx.font_smp;

            Batch2DUniforms uniforms{
                sw,
                sh,
                cmd.use_cam ? cmd.cam.zoom : 0.0f,
                cmd.use_cam ? cmd.cam.rotation : 0.0f,
                cmd.use_cam ? cmd.cam.target.x : 0.0f,
                cmd.use_cam ? cmd.cam.target.y : 0.0f,
                cmd.use_cam ? cmd.cam.offset.x : 0.0f,
                cmd.use_cam ? cmd.cam.offset.y : 0.0f
            };
            sg_range u_range{&uniforms, sizeof(uniforms)};
            sg_apply_bindings(&bind);
            sg_apply_uniforms(0, &u_range);
            sg_draw(static_cast<int>(cmd.index_offset), static_cast<int>(cmd.index_count), 1);
            draw_calls += 1;
        }
    }

    sg_end_pass();
    sg_commit();
    g_gfx.last_draw_calls = draw_calls;
    g_gfx.in_frame        = false;
}

int32_t f1ux_screen_width(void) {
#if F1UX_USE_GLFW
    int w = 1280, h = 720;
    if (g_glfw_win) glfwGetWindowSize(g_glfw_win, &w, &h);
    return w;
#else
    const float dpi = f1ux_dpi_scale();
    return static_cast<int32_t>(static_cast<float>(sapp_width()) / dpi + 0.5f);
#endif
}

int32_t f1ux_screen_height(void) {
#if F1UX_USE_GLFW
    int w = 1280, h = 720;
    if (g_glfw_win) glfwGetWindowSize(g_glfw_win, &w, &h);
    return h;
#else
    const float dpi = f1ux_dpi_scale();
    return static_cast<int32_t>(static_cast<float>(sapp_height()) / dpi + 0.5f);
#endif
}

float f1ux_dpi_scale(void) {
#if F1UX_USE_GLFW
    if (g_glfw_win) {
        float sx = 1.0f, sy = 1.0f;
        glfwGetWindowContentScale(g_glfw_win, &sx, &sy);
        return (sx > 0.0f) ? sx : 1.0f;
    }
    return 1.0f;
#else
    const float s = sapp_dpi_scale();
    return (s > 0.0f) ? s : 1.0f;
#endif
}

int32_t f1ux_gfx_draw_calls(void) {
    return g_gfx.last_draw_calls;
}

F1uxColor f1ux_color(float r, float g, float b, float a) {
    return {r, g, b, a};
}

F1uxColor f1ux_color_rgb8(uint8_t r, uint8_t g, uint8_t b, uint8_t a) {
    constexpr float inv = 1.0f / 255.0f;
    return {r * inv, g * inv, b * inv, a * inv};
}

F1uxColor f1ux_color_hex(uint32_t rgba_hex) {
    return f1ux_color_rgb8(
        static_cast<uint8_t>((rgba_hex >> 24) & 0xFFu),
        static_cast<uint8_t>((rgba_hex >> 16) & 0xFFu),
        static_cast<uint8_t>((rgba_hex >> 8)  & 0xFFu),
        static_cast<uint8_t>(rgba_hex & 0xFFu)
    );
}

F1uxMat4 f1ux_mat4_identity(void) {
    F1uxMat4 r{};
    r.m[0] = 1.0f; r.m[5] = 1.0f; r.m[10] = 1.0f; r.m[15] = 1.0f;
    return r;
}

F1uxMat4 f1ux_mat4_mul(const F1uxMat4* a, const F1uxMat4* b) {
    F1uxMat4 r{};
    if (!a || !b) {
        return f1ux_mat4_identity();
    }
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += a->m[k * 4 + row] * b->m[col * 4 + k];
            }
            r.m[col * 4 + row] = sum;
        }
    }
    return r;
}

F1uxMat4 f1ux_mat4_perspective(float fovy_deg, float aspect, float near_z, float far_z) {
    F1uxMat4 r{};
    const float f      = 1.0f / std::tan(0.5f * fovy_deg * (kPi / 180.0f));
    const float safe_a = (aspect > 1e-5f) ? aspect : 1.0f;

    r.m[0]  = f / safe_a;
    r.m[5]  = f;
    r.m[11] = -1.0f;

    bool zero_to_one = false;
    if (g_gfx.initialized) {
        const sg_backend bk = sg_query_backend();
        zero_to_one = (bk == SG_BACKEND_D3D11 || bk == SG_BACKEND_METAL_MACOS);
    }

    if (zero_to_one) {
        r.m[10] = far_z / (near_z - far_z);
        r.m[14] = (near_z * far_z) / (near_z - far_z);
    } else {
        r.m[10] = (far_z + near_z) / (near_z - far_z);
        r.m[14] = (2.0f * far_z * near_z) / (near_z - far_z);
    }
    return r;
}

F1uxMat4 f1ux_mat4_look_at(F1uxVec3 eye, F1uxVec3 target, F1uxVec3 up) {
    const F1uxVec3 f = vec3_norm(vec3_sub(target, eye));
    const F1uxVec3 s = vec3_norm(vec3_cross(f, up));
    const F1uxVec3 u = vec3_cross(s, f);

    F1uxMat4 r = f1ux_mat4_identity();
    r.m[0] = s.x;  r.m[4] = s.y;  r.m[8]  = s.z;
    r.m[1] = u.x;  r.m[5] = u.y;  r.m[9]  = u.z;
    r.m[2] = -f.x; r.m[6] = -f.y; r.m[10] = -f.z;

    r.m[12] = -vec3_dot(s, eye);
    r.m[13] = -vec3_dot(u, eye);
    r.m[14] =  vec3_dot(f, eye);
    return r;
}

void f1ux_draw_rect(float x, float y, float w, float h, F1uxColor color) {
    push_sdf_box(x, y, w, h, 0.0f, 0.0f, 1.0f, color);
}

void f1ux_draw_rect_rounded(float x, float y, float w, float h, float radius, F1uxColor color) {
    push_sdf_box(x, y, w, h, std::max(0.0f, radius), 0.0f, 1.0f, color);
}

void f1ux_draw_rect_outline(float x, float y, float w, float h,
                            float thickness, float radius, F1uxColor color) {
    push_sdf_box(x, y, w, h, std::max(0.0f, radius), std::max(0.5f, thickness), 3.0f, color);
}

void f1ux_draw_circle(float cx, float cy, float radius, F1uxColor color) {
    if (radius <= 0.0f) {
        return;
    }
    const float pad = 1.0f;
    const float r   = radius + pad;
    push_quad(
        {cx - r, cy - r, 2.0f, 0.0f, -r, -r, radius, radius, radius, 0.0f, color.r, color.g, color.b, color.a},
        {cx + r, cy - r, 2.0f, 0.0f,  r, -r, radius, radius, radius, 0.0f, color.r, color.g, color.b, color.a},
        {cx + r, cy + r, 2.0f, 0.0f,  r,  r, radius, radius, radius, 0.0f, color.r, color.g, color.b, color.a},
        {cx - r, cy + r, 2.0f, 0.0f, -r,  r, radius, radius, radius, 0.0f, color.r, color.g, color.b, color.a}
    );
}

void f1ux_draw_line(float x1, float y1, float x2, float y2, float thickness, F1uxColor color) {
    const float dx  = x2 - x1;
    const float dy  = y2 - y1;
    const float len = std::sqrt(dx * dx + dy * dy);
    const float th  = std::max(1.0f, thickness);
    if (len < 1e-4f) {
        f1ux_draw_circle(x1, y1, th * 0.5f, color);
        return;
    }

    const float tx  = dx / len;
    const float ty  = dy / len;
    const float nx  = -ty;
    const float ny  = tx;
    const float hw  = len * 0.5f + th * 0.5f;
    const float hh  = th * 0.5f;
    const float pad = 1.0f;
    const float mx  = (x1 + x2) * 0.5f;
    const float my  = (y1 + y2) * 0.5f;
    const float ext_w = hw + pad;
    const float ext_h = hh + pad;

    auto corner = [&](float sx, float sy) -> Batch2DVertex {
        return {
            mx + tx * sx + nx * sy,
            my + ty * sx + ny * sy,
            1.0f, 0.0f,
            sx, sy,
            hw, hh, hh, 0.0f,
            color.r, color.g, color.b, color.a
        };
    };

    push_quad(
        corner(-ext_w, -ext_h),
        corner(+ext_w, -ext_h),
        corner(+ext_w, +ext_h),
        corner(-ext_w, +ext_h)
    );
}

void f1ux_gfx_load_texture_out(const char* path, F1uxTexture2D* out) {
    if (!out) return;
    out->id = 0;
    out->view_id = 0;
    out->width = 0;
    out->height = 0;
    if (!g_gfx.initialized || !path || !*path) {
        return;
    }
    int w = 0, h = 0;
    unsigned char* pixels = f1ux_stbi_load_rgba(path, &w, &h);
    if (!pixels || w <= 0 || h <= 0) {
        if (pixels) f1ux_stbi_image_free(pixels);
        f1ux_set_last_error("gfx.load_texture: failed to load image");
        return;
    }
    sg_image_desc idesc{};
    idesc.width        = w;
    idesc.height       = h;
    idesc.pixel_format = SG_PIXELFORMAT_RGBA8;
    idesc.data.ptr     = pixels;
    idesc.data.size    = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
    sg_image img = sg_make_image(&idesc);
    f1ux_stbi_image_free(pixels);
    if (img.id == 0) return;

    sg_view_desc vdesc{};
    vdesc.texture.image = img;
    sg_view view = sg_make_view(&vdesc);
    if (view.id == 0) {
        sg_destroy_image(img);
        return;
    }
    out->id      = img.id;
    out->view_id = view.id;
    out->width   = w;
    out->height  = h;
}

void f1ux_gfx_texture_destroy(F1uxTexture2D* tex) {
    if (!tex) return;
    if (g_gfx.initialized) {
        if (tex->view_id != 0) sg_destroy_view(sg_view{tex->view_id});
        if (tex->id != 0)      sg_destroy_image(sg_image{tex->id});
    }
    tex->id      = 0;
    tex->view_id = 0;
    tex->width   = 0;
    tex->height  = 0;
}

void f1ux_gfx_begin_2d(const F1uxCamera2D* cam) {
    if (!cam) return;
    g_gfx.cam_2d        = *cam;
    g_gfx.cam_2d_active = true;
}

void f1ux_gfx_end_2d(void) {
    g_gfx.cam_2d_active = false;
}

void f1ux_draw_sprite(const F1uxTexture2D* tex,
                      float src_x, float src_y, float src_w, float src_h,
                      float dst_x, float dst_y, float dst_w, float dst_h,
                      float rot, F1uxColor tint) {
    if (!tex || tex->view_id == 0 || tex->width <= 0 || tex->height <= 0) {
        return;
    }
    const float tw = static_cast<float>(tex->width);
    const float th = static_cast<float>(tex->height);
    const float sw = (src_w > 0.0f) ? src_w : tw;
    const float sh = (src_h > 0.0f) ? src_h : th;
    const float u0 = src_x / tw;
    const float v0 = src_y / th;
    const float u1 = (src_x + sw) / tw;
    const float v1 = (src_y + sh) / th;

    const float cx = dst_x + dst_w * 0.5f;
    const float cy = dst_y + dst_h * 0.5f;
    const float hw = dst_w * 0.5f;
    const float hh = dst_h * 0.5f;
    const float c  = (rot != 0.0f) ? std::cos(rot) : 1.0f;
    const float s  = (rot != 0.0f) ? std::sin(rot) : 0.0f;

    auto vx = [&](float lx, float ly, float u, float v) -> Batch2DVertex {
        const float px = cx + lx * c - ly * s;
        const float py = cy + lx * s + ly * c;
        return {px, py, 4.0f, 0.0f, u, v, 0.0f, 0.0f, 0.0f, 0.0f, tint.r, tint.g, tint.b, tint.a};
    };

    push_quad_tex(
        vx(-hw, -hh, u0, v0),
        vx(+hw, -hh, u1, v0),
        vx(+hw, +hh, u1, v1),
        vx(-hw, +hh, u0, v1),
        tex->view_id, true
    );
}

void f1ux_draw_texture(const F1uxTexture2D* tex, float x, float y, float w, float h, F1uxColor tint) {
    if (!tex) return;
    f1ux_draw_sprite(tex, 0.0f, 0.0f,
                     static_cast<float>(tex->width), static_cast<float>(tex->height),
                     x, y, w, h, 0.0f, tint);
}

} // extern "C"

uint32_t f1ux_internal_default_2d_view_id(bool* out_linear) {
    if (g_font_active && g_font_active->valid) {
        if (out_linear) *out_linear = true;
        return g_font_active->view.id;
    }
    if (out_linear) *out_linear = false;
    return g_gfx.font_view.id;
}

extern "C" {
void f1ux_draw_text_n(const char* text, int64_t len, float x, float y,
                      float font_size, F1uxColor color) {
    if (!text || len <= 0) {
        return;
    }
    if (g_font_active && g_font_active->valid) {
        draw_text_ttf(text, len, x, y, font_size, color);
        return;
    }
    const float sz      = (font_size > 1.0f) ? font_size : 16.0f;
    const float scale   = sz / 7.0f;
    const float glyph_w = 5.0f * scale;
    const float glyph_h = 7.0f * scale;
    const float adv_x   = 6.0f * scale;
    const float line_h  = 9.0f * scale;

    float pen_x = x;
    float pen_y = y;

    int64_t i = 0;
    while (i < len) {
        const char* p = text + i;
        const uint32_t ch = next_utf8_ascii_fallback(p);
        i = static_cast<int64_t>(p - text);
        if (ch == '\n') {
            pen_x = x;
            pen_y += line_h;
            continue;
        }
        if (ch == '\t') {
            pen_x += adv_x * 4.0f;
            continue;
        }

        const int idx = (ch >= 32 && ch <= 126) ? static_cast<int>(ch - 32) : 95;
        const int gx  = (idx % kAtlasCols) * kCellW + 1;
        const int gy  = (idx / kAtlasCols) * kCellH + 1;

        const float u0 = static_cast<float>(gx) / static_cast<float>(kAtlasWidth);
        const float v0 = static_cast<float>(gy) / static_cast<float>(kAtlasHeight);
        const float u1 = static_cast<float>(gx + 5) / static_cast<float>(kAtlasWidth);
        const float v1 = static_cast<float>(gy + 7) / static_cast<float>(kAtlasHeight);

        if (ch != ' ') {
            push_quad(
                {pen_x,           pen_y,           0.0f, 0.0f, u0, v0, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {pen_x + glyph_w, pen_y,           0.0f, 0.0f, u1, v0, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {pen_x + glyph_w, pen_y + glyph_h, 0.0f, 0.0f, u1, v1, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a},
                {pen_x,           pen_y + glyph_h, 0.0f, 0.0f, u0, v1, 0.0f, 0.0f, 0.0f, 0.0f, color.r, color.g, color.b, color.a}
            );
        }
        pen_x += adv_x;
    }
}

void f1ux_draw_text(const char* text, float x, float y, float font_size, F1uxColor color) {
    if (!text) {
        return;
    }
    f1ux_draw_text_n(text, static_cast<int64_t>(std::strlen(text)), x, y, font_size, color);
}

void f1ux_draw_text_range(const char* text, int64_t start, int64_t len,
                          float x, float y, float font_size, F1uxColor color) {
    if (!text || start < 0 || len <= 0) {
        return;
    }
    f1ux_draw_text_n(text + start, len, x, y, font_size, color);
}

float f1ux_measure_text_n(const char* text, int64_t len, float font_size) {
    if (!text || len <= 0) {
        return 0.0f;
    }
    if (g_font_active && g_font_active->valid) {
        return measure_text_ttf(text, len, font_size);
    }
    const float sz    = (font_size > 1.0f) ? font_size : 16.0f;
    const float adv_x = 6.0f * (sz / 7.0f);

    float max_w = 0.0f;
    float cur_w = 0.0f;
    int64_t i = 0;
    while (i < len) {
        const char* p = text + i;
        const uint32_t ch = next_utf8_ascii_fallback(p);
        i = static_cast<int64_t>(p - text);
        if (ch == '\n') {
            max_w = std::max(max_w, cur_w);
            cur_w = 0.0f;
        } else if (ch == '\t') {
            cur_w += adv_x * 4.0f;
        } else {
            cur_w += adv_x;
        }
    }
    return std::max(max_w, cur_w);
}

float f1ux_measure_text(const char* text, float font_size) {
    if (!text) {
        return 0.0f;
    }
    return f1ux_measure_text_n(text, static_cast<int64_t>(std::strlen(text)), font_size);
}

void f1ux_draw_number(int64_t value, float x, float y, float font_size, F1uxColor color) {
    char buf[32];
    const int n = std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(value));
    if (n > 0) {
        f1ux_draw_text_n(buf, static_cast<int64_t>(n), x, y, font_size, color);
    }
}

F1uxStyle f1ux_style_default(void) {
    F1uxStyle s{};
    s.bg_color            = f1ux_color(0.08f, 0.09f, 0.12f, 1.00f);
    s.panel_color         = f1ux_color(0.13f, 0.15f, 0.20f, 0.94f);
    s.border_color        = f1ux_color(0.27f, 0.31f, 0.40f, 1.00f);
    s.button_color        = f1ux_color(0.21f, 0.25f, 0.34f, 1.00f);
    s.button_hover_color  = f1ux_color(0.28f, 0.35f, 0.48f, 1.00f);
    s.button_active_color = f1ux_color(0.18f, 0.45f, 0.85f, 1.00f);
    s.slider_track_color  = f1ux_color(0.09f, 0.10f, 0.14f, 1.00f);
    s.slider_fill_color   = f1ux_color(0.24f, 0.56f, 0.96f, 1.00f);
    s.slider_knob_color   = f1ux_color(0.92f, 0.95f, 1.00f, 1.00f);
    s.text_color          = f1ux_color(0.93f, 0.95f, 0.98f, 1.00f);
    s.text_muted_color    = f1ux_color(0.62f, 0.67f, 0.76f, 1.00f);
    s.border_radius       = 6.0f;
    s.border_thickness    = 1.5f;
    s.padding             = 12.0f;
    s.item_spacing        = 8.0f;
    s.font_size           = 15.0f;
    return s;
}

void f1ux_ui_set_style(const F1uxStyle* style) {
    if (style) {
        g_gfx.ui.style             = *style;
        g_gfx.ui.style_initialized = true;
    }
}

F1uxStyle f1ux_ui_get_style(void) {
    ensure_ui_style_init();
    return g_gfx.ui.style;
}

void f1ux_ui_begin_panel(const char* title, float x, float y, float w, float h) {
    ensure_ui_style_init();
    const F1uxStyle& st = g_gfx.ui.style;

    f1ux_draw_rect_rounded(x, y, w, h, st.border_radius, st.panel_color);
    f1ux_draw_rect_outline(x, y, w, h, st.border_thickness, st.border_radius, st.border_color);

    float header_h = 0.0f;
    if (title && *title) {
        header_h = st.font_size + st.padding * 1.2f;
        f1ux_draw_rect_rounded(x, y, w, header_h, st.border_radius,
                               scale_rgb(st.panel_color, 1.25f));
        f1ux_draw_text(title, x + st.padding, y + (header_h - st.font_size) * 0.5f,
                       st.font_size, st.text_color);
        f1ux_draw_line(x + 1.0f, y + header_h, x + w - 1.0f, y + header_h, 1.0f, st.border_color);
    }

    g_gfx.ui.in_panel  = true;
    g_gfx.ui.panel_x   = x;
    g_gfx.ui.panel_y   = y;
    g_gfx.ui.panel_w   = w;
    g_gfx.ui.panel_h   = h;
    g_gfx.ui.cursor_x  = x + st.padding;
    g_gfx.ui.cursor_y  = y + header_h + st.padding;
    g_gfx.ui.content_w = std::max(40.0f, w - 2.0f * st.padding);
}

void f1ux_ui_end_panel(void) {
    g_gfx.ui.in_panel = false;
}

bool f1ux_ui_button(const char* label) {
    ensure_ui_style_init();
    const F1uxStyle& st = g_gfx.ui.style;
    const char* txt = label ? label : "Button";

    const float text_w = f1ux_measure_text(txt, st.font_size);
    const float bx     = g_gfx.ui.cursor_x;
    const float by     = g_gfx.ui.cursor_y;
    const float bw     = g_gfx.ui.in_panel ? g_gfx.ui.content_w : std::max(140.0f, text_w + 2.0f * st.padding);
    const float bh     = st.font_size + st.padding * 1.3f;

    const F1uxVec2 mp   = f1ux_mouse_pos();
    const bool hovered  = (mp.x >= bx && mp.x <= bx + bw && mp.y >= by && mp.y <= by + bh);
    const bool down     = hovered && f1ux_mouse_button_down(F1UX_MOUSE_LEFT);
    const bool clicked  = hovered && f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT);

    F1uxColor bg = st.button_color;
    if (down) {
        bg = st.button_active_color;
    } else if (hovered) {
        bg = st.button_hover_color;
    }

    f1ux_draw_rect_rounded(bx, by, bw, bh, st.border_radius, bg);
    f1ux_draw_rect_outline(bx, by, bw, bh, 1.0f, st.border_radius, st.border_color);

    const float tx = bx + (bw - text_w) * 0.5f;
    const float ty = by + (bh - st.font_size) * 0.5f;
    f1ux_draw_text(txt, tx, ty, st.font_size, st.text_color);

    g_gfx.ui.cursor_y += bh + st.item_spacing;
    return clicked;
}

bool f1ux_ui_slider(const char* label, float* value, float min_val, float max_val) {
    ensure_ui_style_init();
    if (!value || max_val <= min_val) {
        return false;
    }

    const F1uxStyle& st = g_gfx.ui.style;
    const float bx = g_gfx.ui.cursor_x;
    const float by = g_gfx.ui.cursor_y;
    const float bw = g_gfx.ui.in_panel ? g_gfx.ui.content_w : 220.0f;

    char caption[160];
    std::snprintf(caption, sizeof(caption), "%s: %.2f", label ? label : "Value", *value);
    f1ux_draw_text(caption, bx, by, st.font_size * 0.9f, st.text_color);

    const float track_y = by + st.font_size * 1.15f + 4.0f;
    const float track_h = 8.0f;
    const float knob_r  = 7.0f;
    const float hit_h   = 20.0f;

    const uint64_t id   = fnv1a_hash(label ? label : "slider");
    const F1uxVec2 mp   = f1ux_mouse_pos();
    const bool hovered  = (mp.x >= bx - knob_r && mp.x <= bx + bw + knob_r &&
                           mp.y >= track_y - 6.0f && mp.y <= track_y + hit_h);

    if (hovered && f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT)) {
        g_gfx.ui.active_slider_id = id;
    }
    if (!f1ux_mouse_button_down(F1UX_MOUSE_LEFT) && g_gfx.ui.active_slider_id == id) {
        g_gfx.ui.active_slider_id = 0;
    }

    bool changed = false;
    if (g_gfx.ui.active_slider_id == id && f1ux_mouse_button_down(F1UX_MOUSE_LEFT)) {
        const float t_new   = std::clamp((mp.x - bx) / std::max(bw, 1.0f), 0.0f, 1.0f);
        const float new_val = min_val + t_new * (max_val - min_val);
        if (std::fabs(new_val - *value) > 1e-6f) {
            *value  = new_val;
            changed = true;
        }
    }

    const float t      = std::clamp((*value - min_val) / (max_val - min_val), 0.0f, 1.0f);
    const float fill_w = std::max(track_h, bw * t);
    const float knob_x = bx + bw * t;
    const float knob_y = track_y + track_h * 0.5f;

    f1ux_draw_rect_rounded(bx, track_y, bw, track_h, track_h * 0.5f, st.slider_track_color);
    if (t > 0.0f) {
        f1ux_draw_rect_rounded(bx, track_y, fill_w, track_h, track_h * 0.5f, st.slider_fill_color);
    }
    f1ux_draw_circle(knob_x, knob_y, knob_r, st.slider_knob_color);

    g_gfx.ui.cursor_y = track_y + track_h + knob_r + st.item_spacing;
    return changed;
}

void f1ux_ui_text(const char* text) {
    ensure_ui_style_init();
    const F1uxStyle& st = g_gfx.ui.style;
    f1ux_draw_text(text ? text : "", g_gfx.ui.cursor_x, g_gfx.ui.cursor_y,
                   st.font_size, st.text_color);
    g_gfx.ui.cursor_y += st.font_size + st.item_spacing;
}

void f1ux_begin_3d(const Camera3D* camera) {
    if (!g_gfx.initialized || !camera) {
        return;
    }
    const float aspect = static_cast<float>(f1ux_screen_width()) /
                         std::max(1.0f, static_cast<float>(f1ux_screen_height()));
    const float fovy   = (camera->fovy > 1.0f) ? camera->fovy : 60.0f;
    const float znear  = (camera->near_plane > 1e-4f) ? camera->near_plane : 0.1f;
    const float zfar   = (camera->far_plane > znear) ? camera->far_plane : 1000.0f;

    const F1uxMat4 proj = f1ux_mat4_perspective(fovy, aspect, znear, zfar);
    const F1uxMat4 view = f1ux_mat4_look_at(camera->position, camera->target, camera->up);

    sgl_defaults();
    sgl_push_pipeline();
    sgl_load_pipeline(g_gfx.pip_3d);
    sgl_matrix_mode_projection();
    sgl_load_matrix(proj.m);
    sgl_matrix_mode_modelview();
    sgl_load_matrix(view.m);

    g_gfx.in_3d            = true;
    g_gfx.used_3d_in_frame = true;
}

void f1ux_end_3d(void) {
    if (g_gfx.in_3d) {
        sgl_pop_pipeline();
        g_gfx.in_3d = false;
    }
}

void f1ux_draw_cube(F1uxVec3 position, F1uxVec3 size, F1uxColor color) {
    if (!g_gfx.in_3d) {
        return;
    }
    sgl_push_matrix();
    sgl_translate(position.x, position.y, position.z);
    sgl_scale(size.x * 0.5f, size.y * 0.5f, size.z * 0.5f);
    sgl_begin_triangles();
    emit_cube_face(-1,-1, 1,  1,-1, 1,  1, 1, 1, -1, 1, 1, scale_rgb(color, 0.95f));
    emit_cube_face( 1,-1,-1, -1,-1,-1, -1, 1,-1,  1, 1,-1, scale_rgb(color, 0.65f));
    emit_cube_face(-1, 1, 1,  1, 1, 1,  1, 1,-1, -1, 1,-1, scale_rgb(color, 1.00f));
    emit_cube_face(-1,-1,-1,  1,-1,-1,  1,-1, 1, -1,-1, 1, scale_rgb(color, 0.55f));
    emit_cube_face( 1,-1, 1,  1,-1,-1,  1, 1,-1,  1, 1, 1, scale_rgb(color, 0.85f));
    emit_cube_face(-1,-1,-1, -1,-1, 1, -1, 1, 1, -1, 1,-1, scale_rgb(color, 0.75f));
    sgl_end();
    sgl_pop_matrix();
}

void f1ux_draw_cube_wires(F1uxVec3 position, F1uxVec3 size, F1uxColor color) {
    if (!g_gfx.in_3d) {
        return;
    }
    sgl_push_matrix();
    sgl_translate(position.x, position.y, position.z);
    sgl_scale(size.x * 0.5f, size.y * 0.5f, size.z * 0.5f);
    sgl_begin_lines();
    sgl_c4f(color.r, color.g, color.b, color.a);
    const float edges[12][6] = {
        {-1,-1,-1,  1,-1,-1}, { 1,-1,-1,  1, 1,-1}, { 1, 1,-1, -1, 1,-1}, {-1, 1,-1, -1,-1,-1},
        {-1,-1, 1,  1,-1, 1}, { 1,-1, 1,  1, 1, 1}, { 1, 1, 1, -1, 1, 1}, {-1, 1, 1, -1,-1, 1},
        {-1,-1,-1, -1,-1, 1}, { 1,-1,-1,  1,-1, 1}, { 1, 1,-1,  1, 1, 1}, {-1, 1,-1, -1, 1, 1}
    };
    for (int i = 0; i < 12; ++i) {
        sgl_v3f(edges[i][0], edges[i][1], edges[i][2]);
        sgl_v3f(edges[i][3], edges[i][4], edges[i][5]);
    }
    sgl_end();
    sgl_pop_matrix();
}

void f1ux_draw_grid(int32_t slices, float spacing, F1uxColor color) {
    if (!g_gfx.in_3d || slices <= 0) {
        return;
    }
    const int32_t half   = slices / 2;
    const float   extent = static_cast<float>(half) * spacing;
    sgl_begin_lines();
    sgl_c4f(color.r, color.g, color.b, color.a);
    for (int32_t i = -half; i <= half; ++i) {
        const float p = static_cast<float>(i) * spacing;
        sgl_v3f(p, 0.0f, -extent); sgl_v3f(p, 0.0f, extent);
        sgl_v3f(-extent, 0.0f, p); sgl_v3f(extent, 0.0f, p);
    }
    sgl_end();
}

F1uxMesh* f1ux_load_obj(const char* path) {
    if (!path || !*path) {
        return nullptr;
    }
    std::ifstream file(path);
    if (!file.is_open()) {
        return nullptr;
    }

    std::vector<F1uxVec3> positions;
    std::vector<F1uxVec3> normals;
    std::vector<F1uxVec2> uvs;
    std::vector<F1uxMeshVertex> out_verts;
    std::vector<uint32_t>       out_indices;

    std::string line;
    while (std::getline(file, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;

        if (tag == "v") {
            F1uxVec3 v{};
            if (iss >> v.x >> v.y >> v.z) {
                positions.push_back(v);
            }
        } else if (tag == "vn") {
            F1uxVec3 n{};
            if (iss >> n.x >> n.y >> n.z) {
                normals.push_back(vec3_norm(n));
            }
        } else if (tag == "vt") {
            F1uxVec2 t{};
            if (iss >> t.x >> t.y) {
                uvs.push_back(t);
            }
        } else if (tag == "f") {
            std::vector<F1uxMeshVertex> poly;
            bool had_normals = true;
            std::string tok;
            while (iss >> tok) {
                const size_t s1 = tok.find('/');
                const size_t s2 = (s1 == std::string::npos) ? std::string::npos : tok.find('/', s1 + 1);

                const std::string p_str = (s1 == std::string::npos) ? tok : tok.substr(0, s1);
                const std::string t_str = (s1 == std::string::npos) ? ""
                    : ((s2 == std::string::npos) ? tok.substr(s1 + 1) : tok.substr(s1 + 1, s2 - s1 - 1));
                const std::string n_str = (s2 == std::string::npos) ? "" : tok.substr(s2 + 1);

                const int pi = parse_obj_index(p_str, static_cast<int>(positions.size()));
                const int ti = parse_obj_index(t_str, static_cast<int>(uvs.size()));
                const int ni = parse_obj_index(n_str, static_cast<int>(normals.size()));
                if (pi < 0 || pi >= static_cast<int>(positions.size())) {
                    continue;
                }

                F1uxMeshVertex mv{};
                mv.position = positions[static_cast<size_t>(pi)];
                if (ti >= 0 && ti < static_cast<int>(uvs.size())) {
                    mv.uv = uvs[static_cast<size_t>(ti)];
                }
                if (ni >= 0 && ni < static_cast<int>(normals.size())) {
                    mv.normal = normals[static_cast<size_t>(ni)];
                } else {
                    had_normals = false;
                }
                poly.push_back(mv);
            }

            if (poly.size() >= 3) {
                F1uxVec3 flat_n{0.0f, 1.0f, 0.0f};
                if (!had_normals) {
                    const F1uxVec3 e1 = vec3_sub(poly[1].position, poly[0].position);
                    const F1uxVec3 e2 = vec3_sub(poly[2].position, poly[0].position);
                    flat_n = vec3_norm(vec3_cross(e1, e2));
                    for (auto& mv : poly) {
                        mv.normal = flat_n;
                    }
                }
                for (size_t k = 1; k + 1 < poly.size(); ++k) {
                    const uint32_t base = static_cast<uint32_t>(out_verts.size());
                    out_verts.push_back(poly[0]);
                    out_verts.push_back(poly[k]);
                    out_verts.push_back(poly[k + 1]);
                    out_indices.push_back(base + 0);
                    out_indices.push_back(base + 1);
                    out_indices.push_back(base + 2);
                }
            }
        }
    }

    if (out_verts.empty()) {
        return nullptr;
    }

    auto* mesh = static_cast<F1uxMesh*>(std::malloc(sizeof(F1uxMesh)));
    if (!mesh) {
        return nullptr;
    }
    mesh->vertex_count = static_cast<int32_t>(out_verts.size());
    mesh->index_count  = static_cast<int32_t>(out_indices.size());
    mesh->vertices     = static_cast<F1uxMeshVertex*>(
        std::malloc(out_verts.size() * sizeof(F1uxMeshVertex)));
    mesh->indices      = static_cast<uint32_t*>(
        std::malloc(out_indices.size() * sizeof(uint32_t)));
    mesh->gpu_vb       = 0;
    mesh->gpu_ib       = 0;

    if (!mesh->vertices || !mesh->indices) {
        std::free(mesh->vertices);
        std::free(mesh->indices);
        std::free(mesh);
        return nullptr;
    }

    std::memcpy(mesh->vertices, out_verts.data(),   out_verts.size() * sizeof(F1uxMeshVertex));
    std::memcpy(mesh->indices,  out_indices.data(), out_indices.size() * sizeof(uint32_t));
    return mesh;
}

void f1ux_unload_mesh(F1uxMesh* mesh) {
    if (!mesh) {
        return;
    }
    std::free(mesh->vertices);
    std::free(mesh->indices);
    std::free(mesh);
}

void f1ux_draw_mesh(const F1uxMesh* mesh, F1uxVec3 position,
                    F1uxVec3 rotation_deg, F1uxVec3 scale, F1uxColor tint) {
    if (!g_gfx.in_3d || !mesh || !mesh->vertices || !mesh->indices || mesh->index_count <= 0) {
        return;
    }
    constexpr float kDegToRad = kPi / 180.0f;
    const F1uxVec3 light_dir  = vec3_norm({0.45f, 0.80f, 0.55f});

    sgl_push_matrix();
    sgl_translate(position.x, position.y, position.z);
    sgl_rotate(rotation_deg.y * kDegToRad, 0.0f, 1.0f, 0.0f);
    sgl_rotate(rotation_deg.x * kDegToRad, 1.0f, 0.0f, 0.0f);
    sgl_rotate(rotation_deg.z * kDegToRad, 0.0f, 0.0f, 1.0f);
    sgl_scale(scale.x, scale.y, scale.z);

    sgl_begin_triangles();
    for (int32_t i = 0; i < mesh->index_count; ++i) {
        const uint32_t idx = mesh->indices[i];
        if (idx >= static_cast<uint32_t>(mesh->vertex_count)) {
            continue;
        }
        const F1uxMeshVertex& v = mesh->vertices[idx];
        const float ndl = std::max(0.25f, vec3_dot(v.normal, light_dir) * 0.75f + 0.25f);
        const F1uxColor shaded = scale_rgb(tint, ndl);
        sgl_c4f(shaded.r, shaded.g, shaded.b, shaded.a);
        sgl_v3f(v.position.x, v.position.y, v.position.z);
    }
    sgl_end();
    sgl_pop_matrix();
}

float f1ux_delta_time(void) { return g_gfx.delta_time; }
double f1ux_elapsed_time(void) { return g_gfx.elapsed_time; }
int32_t f1ux_fps(void) { return g_gfx.current_fps; }

bool f1ux_key_down(int32_t key) {
    return (key >= 0 && key < kMaxKeys) ? g_gfx.keys_curr[key] : false;
}

bool f1ux_key_pressed(int32_t key) {
    return (key >= 0 && key < kMaxKeys) ? g_gfx.keys_pulse[key] : false;
}

bool f1ux_key_released(int32_t key) {
    return (key >= 0 && key < kMaxKeys) ? (!g_gfx.keys_curr[key] && g_gfx.keys_prev[key]) : false;
}

F1uxStr f1ux_input_text(void) {
    return {g_gfx.text_buf, g_gfx.text_len};
}

/* ---------------- шрифты ---------------- */

void* f1ux_font_load(const char* path, int32_t pixel_size) {
    return static_cast<void*>(font_load_file(path, pixel_size));
}

void f1ux_font_set(void* font) {
    if (!font) {
        g_font_active = nullptr;
        return;
    }
    FontData* f = font_slot_from_ptr(font);
    if (f && f->valid) {
        g_font_active = f;
    }
}

bool f1ux_font_ready(void* font) {
    FontData* f = font_slot_from_ptr(font);
    return f && f->valid;
}

float f1ux_font_space_width(float font_size) {
    FontData* f = g_font_active;
    if (!f || !f->valid) {
        return 0.0f;
    }
    const float sz = (font_size > 1.0f) ? font_size : static_cast<float>(f->base_px);
    return f->space_adv * sz / static_cast<float>(f->base_px);
}

/* ---------------- буфер обмена ---------------- */

void f1ux_clipboard_set(const char* text, int64_t len) {
    if (!text) {
        return;
    }
    const size_t n = (len >= 0) ? static_cast<size_t>(len) : std::strlen(text);
    const std::string s(text, n);
#if F1UX_USE_GLFW
    if (g_glfw_win) {
        glfwSetClipboardString(g_glfw_win, s.c_str());
    }
#else
    sapp_set_clipboard_string(s.c_str());
#endif
}

F1uxStr f1ux_clipboard_get(void) {
    static char buf[65536];
    const char* s = nullptr;
#if F1UX_USE_GLFW
    if (g_glfw_win) {
        s = glfwGetClipboardString(g_glfw_win);
    }
#else
    s = sapp_get_clipboard_string();
#endif
    if (!s) {
        buf[0] = '\0';
        return {buf, 0};
    }
    size_t n = std::strlen(s);
    if (n > sizeof(buf) - 1) {
        n = sizeof(buf) - 1;
    }
    std::memcpy(buf, s, n);
    buf[n] = '\0';
    return {buf, static_cast<int64_t>(n)};
}

bool f1ux_mouse_button_down(int32_t button) {    return (button >= 0 && button < kMaxMouseButtons) ? g_gfx.mouse_curr[button] : false;
}

bool f1ux_mouse_button_pressed(int32_t button) {
    return (button >= 0 && button < kMaxMouseButtons)
        ? (g_gfx.mouse_curr[button] && !g_gfx.mouse_prev[button])
        : false;
}

F1uxVec2 f1ux_mouse_pos(void) {
    return {g_gfx.mouse_x, g_gfx.mouse_y};
}

F1uxVec2 f1ux_mouse_delta(void) {
    return {g_gfx.mouse_dx, g_gfx.mouse_dy};
}

float f1ux_mouse_wheel(void) {
    return g_gfx.mouse_wheel;
}

bool f1ux_gamepad_connected(int32_t pad_id) {
#if F1UX_USE_GLFW
    return pad_id >= 0 && glfwJoystickPresent(pad_id) == GLFW_TRUE;
#elif defined(_WIN32)
    if (pad_id < 0 || pad_id >= 4) return false;
    XINPUT_STATE st{};
    return f1ux_xinput_get_state(static_cast<DWORD>(pad_id), &st) == ERROR_SUCCESS;
#else
    (void)pad_id;
    return false;
#endif
}

bool f1ux_gamepad_button(int32_t pad_id, int32_t btn) {
#if F1UX_USE_GLFW
    if (pad_id < 0 || btn < 0 || btn > GLFW_GAMEPAD_BUTTON_LAST) return false;
    GLFWgamepadstate gs{};
    if (glfwGetGamepadState(pad_id, &gs)) {
        return gs.buttons[btn] == GLFW_PRESS;
    }
    return false;
#elif defined(_WIN32)
    if (pad_id < 0 || pad_id >= 4 || btn < 0) return false;
    XINPUT_STATE st{};
    if (f1ux_xinput_get_state(static_cast<DWORD>(pad_id), &st) != ERROR_SUCCESS) return false;
    const WORD mask = (btn < 16) ? static_cast<WORD>(1u << btn) : static_cast<WORD>(btn);
    return (st.Gamepad.wButtons & mask) != 0;
#else
    (void)pad_id;
    (void)btn;
    return false;
#endif
}

float f1ux_gamepad_axis(int32_t pad_id, int32_t axis) {
#if F1UX_USE_GLFW
    if (pad_id < 0 || axis < 0 || axis > GLFW_GAMEPAD_AXIS_LAST) return 0.0f;
    GLFWgamepadstate gs{};
    if (glfwGetGamepadState(pad_id, &gs)) {
        return gs.axes[axis];
    }
    return 0.0f;
#elif defined(_WIN32)
    if (pad_id < 0 || pad_id >= 4) return 0.0f;
    XINPUT_STATE st{};
    if (f1ux_xinput_get_state(static_cast<DWORD>(pad_id), &st) != ERROR_SUCCESS) return 0.0f;
    auto norm_s16 = [](SHORT v) -> float {
        const float f = static_cast<float>(v) / 32767.0f;
        return (f < -1.0f) ? -1.0f : ((f > 1.0f) ? 1.0f : f);
    };
    switch (axis) {
        case 0: return norm_s16(st.Gamepad.sThumbLX);
        case 1: return norm_s16(st.Gamepad.sThumbLY);
        case 2: return norm_s16(st.Gamepad.sThumbRX);
        case 3: return norm_s16(st.Gamepad.sThumbRY);
        case 4: return static_cast<float>(st.Gamepad.bLeftTrigger) / 255.0f;
        case 5: return static_cast<float>(st.Gamepad.bRightTrigger) / 255.0f;
        default: return 0.0f;
    }
#else
    (void)pad_id;
    (void)axis;
    return 0.0f;
#endif
}

void f1ux_set_cursor_locked(bool locked) {
#if F1UX_USE_GLFW
    g_cursor_locked = locked;
    if (g_glfw_win) {
        glfwSetInputMode(g_glfw_win, GLFW_CURSOR, locked ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
    }
#else
    sapp_lock_mouse(locked);
#endif
}

bool f1ux_is_cursor_locked(void) {
#if F1UX_USE_GLFW
    return g_cursor_locked;
#else
    return sapp_mouse_locked();
#endif
}

} // extern "C"

uint32_t f1ux_internal_default_2d_view_id(bool* out_linear);

namespace {

enum class LayoutKind : int {
    Row = 0,
    Col = 1,
    Label = 2,
    Button = 3,
    SliderFloat = 4,
    SliderInt = 5,
    Checkbox = 6,
    ProgressBar = 7
};

struct LayoutRect {
    float x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
};

struct LayoutNode {
    LayoutKind kind = LayoutKind::Col;
    uint64_t   id_hash = 0;
    std::string text;
    std::string label;
    float      padding = 0.0f;
    float      gap = 0.0f;
    float      pref_w = 0.0f;
    float      pref_h = 0.0f;
    float      min_w = 0.0f;
    float      min_h = 0.0f;
    float      x = 0.0f, y = 0.0f, w = 0.0f, h = 0.0f;
    F1uxColor  color{};
    float      f_val = 0.0f;
    float      f_min = 0.0f;
    float      f_max = 1.0f;
    int32_t    i_val = 0;
    int32_t    i_min = 0;
    int32_t    i_max = 1;
    bool       b_val = false;
    bool       hovered = false;
    bool       active = false;
    std::vector<int> children;
};

struct LayoutPrevEntry {
    uint64_t   id_hash = 0;
    LayoutRect rect{};
};

struct LayoutEngineState {
    std::vector<LayoutNode>      nodes;
    std::vector<int>             stack;
    std::vector<LayoutPrevEntry> prev_rects;
    std::vector<uint64_t>        id_stack;
    uint64_t                     hot_id = 0;
    uint64_t                     active_id = 0;
};

LayoutEngineState g_layout;

uint64_t layout_hash_id(const char* s) {
    uint64_t h = fnv1a_hash(s);
    for (uint64_t v : g_layout.id_stack) {
        h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

float layout_measure_text(const char* txt, float size) {
    if (!txt || !*txt) return 0.0f;
    if (g_gfx.initialized) {
        return f1ux_measure_text(txt, size);
    }
    return static_cast<float>(std::strlen(txt)) * size * 0.55f;
}

bool layout_find_prev_rect(uint64_t id_hash, LayoutRect& out) {
    for (const auto& e : g_layout.prev_rects) {
        if (e.id_hash == id_hash) {
            out = e.rect;
            return true;
        }
    }
    return false;
}

void layout_store_prev_rect(uint64_t id_hash, float x, float y, float w, float h) {
    for (auto& e : g_layout.prev_rects) {
        if (e.id_hash == id_hash) {
            e.rect = {x, y, w, h};
            return;
        }
    }
    g_layout.prev_rects.push_back({id_hash, {x, y, w, h}});
}

/* Pass 1: Bottom-up minimum size calculation */
void layout_pass1_measure(int idx) {
    LayoutNode& n = g_layout.nodes[static_cast<size_t>(idx)];
    if (n.kind != LayoutKind::Row && n.kind != LayoutKind::Col) {
        return;
    }
    float total_w = 0.0f;
    float total_h = 0.0f;
    const size_t cnt = n.children.size();
    for (size_t i = 0; i < cnt; ++i) {
        const int ch_idx = n.children[i];
        layout_pass1_measure(ch_idx);
        const LayoutNode& ch = g_layout.nodes[static_cast<size_t>(ch_idx)];
        if (n.kind == LayoutKind::Row) {
            total_w += ch.min_w;
            if (i + 1 < cnt) total_w += n.gap;
            if (ch.min_h > total_h) total_h = ch.min_h;
        } else {
            total_h += ch.min_h;
            if (i + 1 < cnt) total_h += n.gap;
            if (ch.min_w > total_w) total_w = ch.min_w;
        }
    }
    const float calc_w = total_w + 2.0f * n.padding;
    const float calc_h = total_h + 2.0f * n.padding;
    n.min_w = (n.pref_w > 0.0f) ? std::max(n.pref_w, calc_w) : calc_w;
    n.min_h = (n.pref_h > 0.0f) ? std::max(n.pref_h, calc_h) : calc_h;
}

/* Pass 2: Top-down position assignment and rendering */
void layout_pass2_arrange_and_draw(int idx, float x, float y, float avail_w, float avail_h) {
    LayoutNode& n = g_layout.nodes[static_cast<size_t>(idx)];
    n.x = x;
    n.y = y;
    n.w = (n.pref_w > 0.0f) ? n.pref_w : std::max(n.min_w, avail_w);
    n.h = (n.pref_h > 0.0f) ? n.pref_h : n.min_h;

    if (n.kind == LayoutKind::Row || n.kind == LayoutKind::Col) {
        if (n.color.a > 0.001f) {
            const F1uxStyle& st = g_gfx.ui.style;
            f1ux_draw_rect_rounded(n.x, n.y, n.w, n.h, st.border_radius, n.color);
        }
        float cx = n.x + n.padding;
        float cy = n.y + n.padding;
        const float inner_w = std::max(0.0f, n.w - 2.0f * n.padding);
        const float inner_h = std::max(0.0f, n.h - 2.0f * n.padding);

        for (size_t i = 0; i < n.children.size(); ++i) {
            const int ch_idx = n.children[i];
            const LayoutNode& ch = g_layout.nodes[static_cast<size_t>(ch_idx)];
            if (n.kind == LayoutKind::Row) {
                const float cw = (ch.pref_w > 0.0f) ? ch.pref_w : ch.min_w;
                const float ch_h = (ch.pref_h > 0.0f) ? ch.pref_h : std::max(ch.min_h, inner_h);
                layout_pass2_arrange_and_draw(ch_idx, cx, cy, cw, ch_h);
                cx += g_layout.nodes[static_cast<size_t>(ch_idx)].w + n.gap;
            } else {
                const float cw = (ch.pref_w > 0.0f) ? ch.pref_w : std::max(ch.min_w, inner_w);
                const float ch_h = (ch.pref_h > 0.0f) ? ch.pref_h : ch.min_h;
                layout_pass2_arrange_and_draw(ch_idx, cx, cy, cw, ch_h);
                cy += g_layout.nodes[static_cast<size_t>(ch_idx)].h + n.gap;
            }
        }
        return;
    }

    ensure_ui_style_init();
    const F1uxStyle& st = g_gfx.ui.style;
    if (n.id_hash != 0) {
        layout_store_prev_rect(n.id_hash, n.x, n.y, n.w, n.h);
    }

    switch (n.kind) {
        case LayoutKind::Label: {
            const float fsz = (n.f_val > 0.0f) ? n.f_val : st.font_size;
            f1ux_draw_text(n.text.c_str(), n.x, n.y, fsz, n.color);
            break;
        }
        case LayoutKind::Button: {
            F1uxColor bg = st.button_color;
            if (n.active) bg = st.button_active_color;
            else if (n.hovered) bg = st.button_hover_color;
            f1ux_draw_rect_rounded(n.x, n.y, n.w, n.h, st.border_radius, bg);
            f1ux_draw_rect_outline(n.x, n.y, n.w, n.h, 1.0f, st.border_radius, st.border_color);
            const float tw = layout_measure_text(n.text.c_str(), st.font_size);
            const float tx = n.x + (n.w - tw) * 0.5f;
            const float ty = n.y + (n.h - st.font_size) * 0.5f;
            f1ux_draw_text(n.text.c_str(), tx, ty, st.font_size, st.text_color);
            break;
        }
        case LayoutKind::SliderFloat:
        case LayoutKind::SliderInt: {
            char caption[192];
            if (n.kind == LayoutKind::SliderFloat) {
                std::snprintf(caption, sizeof(caption), "%s: %.2f", n.label.c_str(), n.f_val);
            } else {
                std::snprintf(caption, sizeof(caption), "%s: %d", n.label.c_str(), static_cast<int>(n.i_val));
            }
            f1ux_draw_text(caption, n.x, n.y, st.font_size * 0.9f, st.text_color);
            const float track_y = n.y + st.font_size * 1.1f + 4.0f;
            const float track_h = 8.0f;
            const float knob_r  = 7.0f;
            float t = 0.0f;
            if (n.kind == LayoutKind::SliderFloat) {
                const float span = std::max(1e-6f, n.f_max - n.f_min);
                t = std::clamp((n.f_val - n.f_min) / span, 0.0f, 1.0f);
            } else {
                const float span = static_cast<float>(std::max<int32_t>(1, n.i_max - n.i_min));
                t = std::clamp(static_cast<float>(n.i_val - n.i_min) / span, 0.0f, 1.0f);
            }
            const float fill_w = std::max(track_h, n.w * t);
            const float knob_x = n.x + n.w * t;
            const float knob_y = track_y + track_h * 0.5f;
            f1ux_draw_rect_rounded(n.x, track_y, n.w, track_h, track_h * 0.5f, st.slider_track_color);
            if (t > 0.0f) {
                f1ux_draw_rect_rounded(n.x, track_y, fill_w, track_h, track_h * 0.5f, st.slider_fill_color);
            }
            f1ux_draw_circle(knob_x, knob_y, knob_r, n.active ? st.button_active_color : st.slider_knob_color);
            break;
        }
        case LayoutKind::Checkbox: {
            const float box_sz = st.font_size + 4.0f;
            const float by = n.y + (n.h - box_sz) * 0.5f;
            F1uxColor bg = n.b_val ? st.slider_fill_color : st.button_color;
            if (n.hovered && !n.b_val) bg = st.button_hover_color;
            f1ux_draw_rect_rounded(n.x, by, box_sz, box_sz, 4.0f, bg);
            f1ux_draw_rect_outline(n.x, by, box_sz, box_sz, 1.0f, 4.0f, st.border_color);
            if (n.b_val) {
                f1ux_draw_rect_rounded(n.x + 4.0f, by + 4.0f, box_sz - 8.0f, box_sz - 8.0f, 2.0f, st.slider_knob_color);
            }
            f1ux_draw_text(n.label.c_str(), n.x + box_sz + 8.0f, n.y + (n.h - st.font_size) * 0.5f,
                           st.font_size, st.text_color);
            break;
        }
        case LayoutKind::ProgressBar: {
            const float p = std::clamp(n.f_val, 0.0f, 1.0f);
            const float rad = std::min(st.border_radius, n.h * 0.5f);
            f1ux_draw_rect_rounded(n.x, n.y, n.w, n.h, rad, st.slider_track_color);
            if (p > 0.0f) {
                const float fw = std::max(n.h, n.w * p);
                f1ux_draw_rect_rounded(n.x, n.y, std::min(n.w, fw), n.h, rad, st.slider_fill_color);
            }
            break;
        }
        default: break;
    }
}

void layout_begin_container(LayoutKind kind, float padding, float gap, float width, float height, F1uxColor bg_color) {
    ensure_ui_style_init();
    if (g_layout.stack.empty()) {
        g_layout.nodes.clear();
    }
    LayoutNode node;
    node.kind    = kind;
    node.padding = std::max(0.0f, padding);
    node.gap     = std::max(0.0f, gap);
    node.pref_w  = width;
    node.pref_h  = height;
    node.color   = bg_color;
    const int idx = static_cast<int>(g_layout.nodes.size());
    g_layout.nodes.push_back(std::move(node));
    if (!g_layout.stack.empty()) {
        g_layout.nodes[static_cast<size_t>(g_layout.stack.back())].children.push_back(idx);
    }
    g_layout.stack.push_back(idx);
}

void layout_end_container() {
    if (g_layout.stack.empty()) return;
    g_layout.stack.pop_back();
    if (g_layout.stack.empty() && !g_layout.nodes.empty()) {
        layout_pass1_measure(0);
        const float root_x = g_gfx.ui.in_panel ? g_gfx.ui.cursor_x : 16.0f;
        const float root_y = g_gfx.ui.in_panel ? g_gfx.ui.cursor_y : 16.0f;
        const float root_w = (g_layout.nodes[0].pref_w > 0.0f)
            ? g_layout.nodes[0].pref_w
            : g_layout.nodes[0].min_w;
        const float root_h = (g_layout.nodes[0].pref_h > 0.0f)
            ? g_layout.nodes[0].pref_h
            : g_layout.nodes[0].min_h;
        layout_pass2_arrange_and_draw(0, root_x, root_y, root_w, root_h);
        if (g_gfx.ui.in_panel) {
            g_gfx.ui.cursor_y += g_layout.nodes[0].h + g_gfx.ui.style.item_spacing;
        }
    }
}

void layout_push_leaf(LayoutNode node) {
    if (g_layout.stack.empty()) {
        /* Standalone fallback: measure & draw immediately */
        g_layout.nodes.clear();
        g_layout.nodes.push_back(std::move(node));
        const float x = g_gfx.ui.in_panel ? g_gfx.ui.cursor_x : 16.0f;
        const float y = g_gfx.ui.in_panel ? g_gfx.ui.cursor_y : 16.0f;
        const float w = g_gfx.ui.in_panel ? g_gfx.ui.content_w : g_layout.nodes[0].min_w;
        layout_pass2_arrange_and_draw(0, x, y, w, g_layout.nodes[0].min_h);
        if (g_gfx.ui.in_panel) {
            g_gfx.ui.cursor_y += g_layout.nodes[0].h + g_gfx.ui.style.item_spacing;
        }
        return;
    }
    const int idx = static_cast<int>(g_layout.nodes.size());
    g_layout.nodes.push_back(std::move(node));
    g_layout.nodes[static_cast<size_t>(g_layout.stack.back())].children.push_back(idx);
}

} // namespace

extern "C" {

void gfx_begin_row(float padding, float gap, float width, float height, F1uxColor bg_color) {
    layout_begin_container(LayoutKind::Row, padding, gap, width, height, bg_color);
}

void gfx_end_row(void) {
    layout_end_container();
}

void gfx_begin_col(float padding, float gap, float width, float height, F1uxColor bg_color) {
    layout_begin_container(LayoutKind::Col, padding, gap, width, height, bg_color);
}

void gfx_end_col(void) {
    layout_end_container();
}

void gfx_label(const char* text, float size, F1uxColor color) {
    ensure_ui_style_init();
    const float fsz = (size > 0.0f) ? size : g_gfx.ui.style.font_size;
    const char* txt = text ? text : "";
    LayoutNode n;
    n.kind  = LayoutKind::Label;
    n.text  = txt;
    n.f_val = fsz;
    n.color = color;
    n.min_w = layout_measure_text(txt, fsz);
    n.min_h = fsz + 4.0f;
    layout_push_leaf(std::move(n));
}

bool gfx_button(const char* id, const char* text) {
    ensure_ui_style_init();
    const F1uxStyle& st = g_gfx.ui.style;
    const char* id_str = id ? id : (text ? text : "btn");
    const char* txt    = text ? text : "Button";
    const uint64_t hid = layout_hash_id(id_str);

    LayoutRect prev;
    bool hovered = false;
    bool clicked = false;
    bool active  = false;
    if (layout_find_prev_rect(hid, prev)) {
        const F1uxVec2 mp = f1ux_mouse_pos();
        hovered = (mp.x >= prev.x && mp.x <= prev.x + prev.w && mp.y >= prev.y && mp.y <= prev.y + prev.h);
        if (hovered) {
            g_layout.hot_id = hid;
            if (f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT)) {
                g_layout.active_id = hid;
            }
        }
        active = (g_layout.active_id == hid) && f1ux_mouse_button_down(F1UX_MOUSE_LEFT);
        if (g_layout.active_id == hid && !f1ux_mouse_button_down(F1UX_MOUSE_LEFT)) {
            if (hovered) clicked = true;
            g_layout.active_id = 0;
        }
    }

    LayoutNode n;
    n.kind    = LayoutKind::Button;
    n.id_hash = hid;
    n.text    = txt;
    n.hovered = hovered;
    n.active  = active;
    n.min_w   = std::max(80.0f, layout_measure_text(txt, st.font_size) + 2.0f * st.padding);
    n.min_h   = st.font_size + st.padding * 1.3f;
    layout_push_leaf(std::move(n));
    return clicked;
}

bool gfx_slider_float(const char* id, const char* label, float* value_ptr, float min_val, float max_val) {
    ensure_ui_style_init();
    if (!value_ptr || max_val <= min_val) return false;
    const F1uxStyle& st = g_gfx.ui.style;
    const char* id_str = id ? id : (label ? label : "slider_f");
    const char* lbl    = label ? label : "Value";
    const uint64_t hid = layout_hash_id(id_str);

    LayoutRect prev;
    bool hovered = false;
    bool active  = false;
    bool changed = false;
    if (layout_find_prev_rect(hid, prev)) {
        const F1uxVec2 mp = f1ux_mouse_pos();
        hovered = (mp.x >= prev.x - 7.0f && mp.x <= prev.x + prev.w + 7.0f &&
                   mp.y >= prev.y && mp.y <= prev.y + prev.h);
        if (hovered && f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT)) {
            g_layout.active_id = hid;
        }
        if (g_layout.active_id == hid && !f1ux_mouse_button_down(F1UX_MOUSE_LEFT)) {
            g_layout.active_id = 0;
        }
        active = (g_layout.active_id == hid && f1ux_mouse_button_down(F1UX_MOUSE_LEFT));
        if (active) {
            const float t_new = std::clamp((mp.x - prev.x) / std::max(prev.w, 1.0f), 0.0f, 1.0f);
            const float nv    = min_val + t_new * (max_val - min_val);
            if (std::fabs(nv - *value_ptr) > 1e-6f) {
                *value_ptr = nv;
                changed = true;
            }
        }
    }

    LayoutNode n;
    n.kind    = LayoutKind::SliderFloat;
    n.id_hash = hid;
    n.label   = lbl;
    n.f_val   = *value_ptr;
    n.f_min   = min_val;
    n.f_max   = max_val;
    n.hovered = hovered;
    n.active  = active;
    n.min_w   = std::max(180.0f, layout_measure_text(lbl, st.font_size * 0.9f) + 60.0f);
    n.min_h   = st.font_size * 1.1f + 22.0f;
    layout_push_leaf(std::move(n));
    return changed;
}

bool gfx_slider_int(const char* id, const char* label, int32_t* value_ptr, int32_t min_val, int32_t max_val) {
    ensure_ui_style_init();
    if (!value_ptr || max_val <= min_val) return false;
    const F1uxStyle& st = g_gfx.ui.style;
    const char* id_str = id ? id : (label ? label : "slider_i");
    const char* lbl    = label ? label : "Value";
    const uint64_t hid = layout_hash_id(id_str);

    LayoutRect prev;
    bool hovered = false;
    bool active  = false;
    bool changed = false;
    if (layout_find_prev_rect(hid, prev)) {
        const F1uxVec2 mp = f1ux_mouse_pos();
        hovered = (mp.x >= prev.x - 7.0f && mp.x <= prev.x + prev.w + 7.0f &&
                   mp.y >= prev.y && mp.y <= prev.y + prev.h);
        if (hovered && f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT)) {
            g_layout.active_id = hid;
        }
        if (g_layout.active_id == hid && !f1ux_mouse_button_down(F1UX_MOUSE_LEFT)) {
            g_layout.active_id = 0;
        }
        active = (g_layout.active_id == hid && f1ux_mouse_button_down(F1UX_MOUSE_LEFT));
        if (active) {
            const float t_new = std::clamp((mp.x - prev.x) / std::max(prev.w, 1.0f), 0.0f, 1.0f);
            const int32_t nv  = min_val + static_cast<int32_t>(std::round(t_new * static_cast<float>(max_val - min_val)));
            if (nv != *value_ptr) {
                *value_ptr = nv;
                changed = true;
            }
        }
    }

    LayoutNode n;
    n.kind    = LayoutKind::SliderInt;
    n.id_hash = hid;
    n.label   = lbl;
    n.i_val   = *value_ptr;
    n.i_min   = min_val;
    n.i_max   = max_val;
    n.hovered = hovered;
    n.active  = active;
    n.min_w   = std::max(180.0f, layout_measure_text(lbl, st.font_size * 0.9f) + 60.0f);
    n.min_h   = st.font_size * 1.1f + 22.0f;
    layout_push_leaf(std::move(n));
    return changed;
}

bool gfx_checkbox(const char* id, const char* label, bool* checked_ptr) {
    ensure_ui_style_init();
    if (!checked_ptr) return false;
    const F1uxStyle& st = g_gfx.ui.style;
    const char* id_str = id ? id : (label ? label : "checkbox");
    const char* lbl    = label ? label : "";
    const uint64_t hid = layout_hash_id(id_str);

    LayoutRect prev;
    bool hovered = false;
    bool changed = false;
    if (layout_find_prev_rect(hid, prev)) {
        const F1uxVec2 mp = f1ux_mouse_pos();
        hovered = (mp.x >= prev.x && mp.x <= prev.x + prev.w && mp.y >= prev.y && mp.y <= prev.y + prev.h);
        if (hovered && f1ux_mouse_button_pressed(F1UX_MOUSE_LEFT)) {
            *checked_ptr = !(*checked_ptr);
            changed = true;
        }
    }

    LayoutNode n;
    n.kind    = LayoutKind::Checkbox;
    n.id_hash = hid;
    n.label   = lbl;
    n.b_val   = *checked_ptr;
    n.hovered = hovered;
    n.min_w   = st.font_size + 12.0f + layout_measure_text(lbl, st.font_size);
    n.min_h   = st.font_size + 8.0f;
    layout_push_leaf(std::move(n));
    return changed;
}

void gfx_progressbar(float progress, float height) {
    ensure_ui_style_init();
    LayoutNode n;
    n.kind  = LayoutKind::ProgressBar;
    n.f_val = progress;
    n.min_w = 180.0f;
    n.min_h = (height > 0.0f) ? height : 14.0f;
    layout_push_leaf(std::move(n));
}

void gfx_push_id(int64_t id) {
    g_layout.id_stack.push_back(static_cast<uint64_t>(id));
}

void gfx_pop_id(void) {
    if (!g_layout.id_stack.empty()) {
        g_layout.id_stack.pop_back();
    }
}

} // extern "C"
