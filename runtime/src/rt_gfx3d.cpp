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
#include <unordered_map>
#include <vector>

#if defined(_WIN32) && !defined(SOKOL_D3D11)
    #define SOKOL_D3D11
#elif defined(__APPLE__) && !defined(SOKOL_GLCORE)
    #define SOKOL_GLCORE
#elif !defined(_WIN32) && !defined(__APPLE__) && !defined(SOKOL_GLCORE)
    #define SOKOL_GLCORE
#endif

#include "sokol_gfx.h"

#if defined(SOKOL_GLCORE)
    #if defined(__APPLE__)
        #define GL_SILENCE_DEPRECATION
        #include <OpenGL/gl3.h>
    #else
        #include <GL/gl.h>
    #endif
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_STATIC
#include "third_party/stb_image.h"

#include "third_party/ufbx.h"

namespace {

constexpr int32_t kMaxPointLights = 8;
constexpr int32_t kMaxLineVerts   = 32768;

/* ============================================================================
 * Math Helpers (Column-Major 4x4 Matrices)
 * ============================================================================ */

struct Mat4f {
    float m[16];
};

static Mat4f mat4_id() {
    Mat4f r{};
    r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
    return r;
}

static Mat4f mat4_mul(const Mat4f& a, const Mat4f& b) {
    Mat4f r{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float s = 0.0f;
            for (int k = 0; k < 4; ++k) {
                s += a.m[k * 4 + row] * b.m[col * 4 + k];
            }
            r.m[col * 4 + row] = s;
        }
    }
    return r;
}

static Mat4f mat4_translate(float x, float y, float z) {
    Mat4f r = mat4_id();
    r.m[12] = x;
    r.m[13] = y;
    r.m[14] = z;
    return r;
}

static Mat4f mat4_scale(float x, float y, float z) {
    Mat4f r{};
    r.m[0]  = x;
    r.m[5]  = y;
    r.m[10] = z;
    r.m[15] = 1.0f;
    return r;
}

static Mat4f mat4_rotate_x(float a) {
    Mat4f r = mat4_id();
    float c = std::cos(a), s = std::sin(a);
    r.m[5] = c;  r.m[9]  = -s;
    r.m[6] = s;  r.m[10] = c;
    return r;
}

static Mat4f mat4_rotate_y(float a) {
    Mat4f r = mat4_id();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c;  r.m[8]  = s;
    r.m[2] = -s; r.m[10] = c;
    return r;
}

static Mat4f mat4_rotate_z(float a) {
    Mat4f r = mat4_id();
    float c = std::cos(a), s = std::sin(a);
    r.m[0] = c; r.m[4] = -s;
    r.m[1] = s; r.m[5] = c;
    return r;
}

static Mat4f mat4_trs(F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale) {
    Mat4f t  = mat4_translate(pos.x, pos.y, pos.z);
    Mat4f ry = mat4_rotate_y(rot.y);
    Mat4f rx = mat4_rotate_x(rot.x);
    Mat4f rz = mat4_rotate_z(rot.z);
    Mat4f s  = mat4_scale(scale.x, scale.y, scale.z);
    return mat4_mul(t, mat4_mul(ry, mat4_mul(rx, mat4_mul(rz, s))));
}

static Mat4f mat4_perspective_fov(float fov_deg, float aspect, float near_z, float far_z) {
    float rad = fov_deg * 3.14159265358979323846f / 180.0f;
    float f = 1.0f / std::tan(rad * 0.5f);
    Mat4f r{};
    r.m[0]  = f / (aspect > 0.0001f ? aspect : 1.0f);
    r.m[5]  = f;
    r.m[10] = (far_z + near_z) / (near_z - far_z);
    r.m[11] = -1.0f;
    r.m[14] = (2.0f * far_z * near_z) / (near_z - far_z);
    return r;
}

static Mat4f mat4_look_at(F1uxVec3 eye, F1uxVec3 target, F1uxVec3 up) {
    float fx = target.x - eye.x, fy = target.y - eye.y, fz = target.z - eye.z;
    float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
    if (fl < 1e-6f) fl = 1.0f;
    fx /= fl; fy /= fl; fz /= fl;

    float sx = fy * up.z - fz * up.y;
    float sy = fz * up.x - fx * up.z;
    float sz = fx * up.y - fy * up.x;
    float sl = std::sqrt(sx * sx + sy * sy + sz * sz);
    if (sl < 1e-6f) sl = 1.0f;
    sx /= sl; sy /= sl; sz /= sl;

    float ux = sy * fz - sz * fy;
    float uy = sz * fx - sx * fz;
    float uz = sx * fy - sy * fx;

    Mat4f r = mat4_id();
    r.m[0] = sx;  r.m[4] = sy;  r.m[8]  = sz;
    r.m[1] = ux;  r.m[5] = uy;  r.m[9]  = uz;
    r.m[2] = -fx; r.m[6] = -fy; r.m[10] = -fz;
    r.m[12] = -(sx * eye.x + sy * eye.y + sz * eye.z);
    r.m[13] = -(ux * eye.x + uy * eye.y + uz * eye.z);
    r.m[14] =  (fx * eye.x + fy * eye.y + fz * eye.z);
    return r;
}

static Mat4f mat4_normal_from_model(const Mat4f& m) {
    // Inverse-transpose of upper 3x3
    float a00 = m.m[0], a01 = m.m[4], a02 = m.m[8];
    float a10 = m.m[1], a11 = m.m[5], a12 = m.m[9];
    float a20 = m.m[2], a21 = m.m[6], a22 = m.m[10];

    float c00 = a11 * a22 - a12 * a21;
    float c01 = a12 * a20 - a10 * a22;
    float c02 = a10 * a21 - a11 * a20;
    float c10 = a02 * a21 - a01 * a22;
    float c11 = a00 * a22 - a02 * a20;
    float c12 = a01 * a20 - a00 * a21;
    float c20 = a01 * a12 - a02 * a11;
    float c21 = a02 * a10 - a00 * a12;
    float c22 = a00 * a11 - a01 * a10;

    float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::fabs(det) < 1e-8f) return mat4_id();
    float inv_det = 1.0f / det;

    Mat4f r = mat4_id();
    // Transpose of cofactor matrix * inv_det -> already column-major!
    r.m[0] = c00 * inv_det; r.m[4] = c10 * inv_det; r.m[8]  = c20 * inv_det;
    r.m[1] = c01 * inv_det; r.m[5] = c11 * inv_det; r.m[9]  = c21 * inv_det;
    r.m[2] = c02 * inv_det; r.m[6] = c12 * inv_det; r.m[10] = c22 * inv_det;
    return r;
}

/* ============================================================================
 * Shaders (HLSL SM 5.0 for D3D11 / GLSL 330 Core for OpenGL)
 * ============================================================================ */

struct VsUniforms3D {
    Mat4f u_model;
    Mat4f u_view;
    Mat4f u_proj;
    Mat4f u_normal_mat;
};

constexpr int32_t kMaxBones       = 64;

struct VsUniformsSkinned3D {
    Mat4f u_model;
    Mat4f u_view;
    Mat4f u_proj;
    Mat4f u_normal_mat;
    Mat4f u_bones[kMaxBones];
};

struct FsUniforms3D {
    float u_color[4];
    float u_cam_pos[4];
    float u_ambient_color[4];      /* rgb + intensity */
    float u_dir_light_dir[4];      /* xyz + intensity */
    float u_dir_light_color[4];    /* rgba */
    float u_flags[4];              /* x: u_use_texture, y: u_num_point_lights, z: unlit */
    float u_point_pos[kMaxPointLights][4]; /* xyz + radius */
    float u_point_col[kMaxPointLights][4]; /* rgb + intensity */
};

#if defined(SOKOL_D3D11)
static const char* kHlslVs3D = R"(
cbuffer VsUniforms : register(b0) {
    float4x4 u_model;
    float4x4 u_view;
    float4x4 u_proj;
    float4x4 u_normal_mat;
};
struct VsIn {
    float3 pos    : ATTR0;
    float3 normal : ATTR1;
    float2 uv     : ATTR2;
};
struct VsOut {
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float2 uv        : TEXCOORD2;
};
VsOut main(VsIn inp) {
    VsOut o;
    float4 wp = mul(u_model, float4(inp.pos, 1.0));
    o.world_pos = wp.xyz;
    o.pos       = mul(u_proj, mul(u_view, wp));
    o.normal    = normalize(mul((float3x3)u_normal_mat, inp.normal));
    o.uv        = inp.uv;
    return o;
}
)";

static const char* kHlslVsSkinned3D = R"(
cbuffer VsUniforms : register(b0) {
    float4x4 u_model;
    float4x4 u_view;
    float4x4 u_proj;
    float4x4 u_normal_mat;
    float4x4 u_bones[64];
};
struct VsIn {
    float3 pos     : ATTR0;
    float3 normal  : ATTR1;
    float2 uv      : ATTR2;
    float4 joints  : ATTR3;
    float4 weights : ATTR4;
};
struct VsOut {
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float2 uv        : TEXCOORD2;
};
VsOut main(VsIn inp) {
    VsOut o;
    float4x4 skin = inp.weights.x * u_bones[(int)inp.joints.x]
                  + inp.weights.y * u_bones[(int)inp.joints.y]
                  + inp.weights.z * u_bones[(int)inp.joints.z]
                  + inp.weights.w * u_bones[(int)inp.joints.w];
    float4 lp = mul(skin, float4(inp.pos, 1.0));
    float3 ln = mul((float3x3)skin, inp.normal);
    float4 wp = mul(u_model, lp);
    o.world_pos = wp.xyz;
    o.pos       = mul(u_proj, mul(u_view, wp));
    o.normal    = normalize(mul((float3x3)u_normal_mat, ln));
    o.uv        = inp.uv;
    return o;
}
)";

static const char* kHlslFs3D = R"(
cbuffer FsUniforms : register(b1) {
    float4 u_color;
    float4 u_cam_pos;
    float4 u_ambient_color;
    float4 u_dir_light_dir;
    float4 u_dir_light_color;
    float4 u_flags;
    float4 u_point_pos[8];
    float4 u_point_col[8];
};
Texture2D<float4> u_albedo_tex : register(t0);
SamplerState      u_albedo_smp : register(s0);
struct FsIn {
    float4 pos       : SV_Position;
    float3 world_pos : TEXCOORD0;
    float3 normal    : TEXCOORD1;
    float2 uv        : TEXCOORD2;
};
float4 main(FsIn inp) : SV_Target0 {
    float4 base = u_color;
    if (u_flags.x > 0.5) {
        base *= u_albedo_tex.Sample(u_albedo_smp, inp.uv);
    }
    if (u_flags.z > 0.5) {
        return base;
    }
    float3 N = normalize(inp.normal);
    float3 V = normalize(u_cam_pos.xyz - inp.world_pos);
    float3 lit = u_ambient_color.rgb * u_ambient_color.w;

    /* Directional Light */
    if (u_dir_light_dir.w > 0.0001) {
        float3 L = normalize(-u_dir_light_dir.xyz);
        float diff = max(dot(N, L), 0.0);
        float3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.25;
        lit += (diff + spec) * u_dir_light_color.rgb * u_dir_light_dir.w;
    }

    /* Point Lights */
    int n_pts = (int)(u_flags.y + 0.5);
    [unroll]
    for (int i = 0; i < 8; ++i) {
        if (i >= n_pts) break;
        float3 to_l = u_point_pos[i].xyz - inp.world_pos;
        float dist = length(to_l);
        float rad = max(u_point_pos[i].w, 0.001);
        if (dist < rad) {
            float3 L = to_l / max(dist, 0.0001);
            float att = 1.0 - (dist / rad);
            att = att * att;
            float diff = max(dot(N, L), 0.0);
            float3 H = normalize(L + V);
            float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.25;
            lit += (diff + spec) * u_point_col[i].rgb * u_point_col[i].w * att;
        }
    }
    return float4(base.rgb * lit, base.a);
}
)";
#else
static const char* kGlslVs3D = R"(#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_normal_mat;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec4 wp = u_model * vec4(a_pos, 1.0);
    v_world_pos = wp.xyz;
    v_normal    = normalize(mat3(u_normal_mat) * a_normal);
    v_uv        = a_uv;
    gl_Position = u_proj * u_view * wp;
}
)";

static const char* kGlslVsSkinned3D = R"(#version 330 core
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_joints;
layout(location = 4) in vec4 a_weights;

uniform mat4 u_model;
uniform mat4 u_view;
uniform mat4 u_proj;
uniform mat4 u_normal_mat;
uniform mat4 u_bones[64];

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    mat4 skin = a_weights.x * u_bones[int(a_joints.x)]
              + a_weights.y * u_bones[int(a_joints.y)]
              + a_weights.z * u_bones[int(a_joints.z)]
              + a_weights.w * u_bones[int(a_joints.w)];
    vec4 lp = skin * vec4(a_pos, 1.0);
    vec3 ln = mat3(skin) * a_normal;
    vec4 wp = u_model * lp;
    v_world_pos = wp.xyz;
    v_normal    = normalize(mat3(u_normal_mat) * ln);
    v_uv        = a_uv;
    gl_Position = u_proj * u_view * wp;
}
)";

static const char* kGlslFs3D = R"(#version 330 core
in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;

uniform vec4 u_color;
uniform vec4 u_cam_pos;
uniform vec4 u_ambient_color;
uniform vec4 u_dir_light_dir;
uniform vec4 u_dir_light_color;
uniform vec4 u_flags;
uniform vec4 u_point_pos[8];
uniform vec4 u_point_col[8];
uniform sampler2D u_albedo;

out vec4 frag_color;

void main() {
    vec4 base = u_color;
    if (u_flags.x > 0.5) {
        base *= texture(u_albedo, v_uv);
    }
    if (u_flags.z > 0.5) {
        frag_color = base;
        return;
    }
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos.xyz - v_world_pos);
    vec3 lit = u_ambient_color.rgb * u_ambient_color.w;

    if (u_dir_light_dir.w > 0.0001) {
        vec3 L = normalize(-u_dir_light_dir.xyz);
        float diff = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.25;
        lit += (diff + spec) * u_dir_light_color.rgb * u_dir_light_dir.w;
    }

    int n_pts = int(u_flags.y + 0.5);
    for (int i = 0; i < 8; ++i) {
        if (i >= n_pts) break;
        vec3 to_l = u_point_pos[i].xyz - v_world_pos;
        float dist = length(to_l);
        float rad = max(u_point_pos[i].w, 0.001);
        if (dist < rad) {
            vec3 L = to_l / max(dist, 0.0001);
            float att = 1.0 - (dist / rad);
            att = att * att;
            float diff = max(dot(N, L), 0.0);
            vec3 H = normalize(L + V);
            float spec = pow(max(dot(N, H), 0.0), 32.0) * 0.25;
            lit += (diff + spec) * u_point_col[i].rgb * u_point_col[i].w * att;
        }
    }
    frag_color = vec4(base.rgb * lit, base.a);
}
)";
#endif

/* ============================================================================
 * GPU Resource Pools & Frame Command Queue
 * ============================================================================ */

struct TexSlot {
    sg_image   img{};
    sg_view    view{};
    sg_sampler smp{};
    int32_t    width  = 0;
    int32_t    height = 0;
    bool       alive  = false;
};

struct ShaderSlot {
    sg_shader   shd{};
    sg_pipeline pip{};
    bool        alive = false;
    bool        is_custom = false;
    std::unordered_map<std::string, float>    u_f32;
    std::unordered_map<std::string, int32_t>  u_i32;
    std::unordered_map<std::string, F1uxVec2> u_vec2;
    std::unordered_map<std::string, F1uxVec3> u_vec3;
    std::unordered_map<std::string, F1uxColor> u_vec4;
    std::unordered_map<std::string, Mat4f>    u_mat4;
};

struct DrawMeshCmd {
    F1uxMesh3D  mesh{};
    Mat4f       model{};
    F1uxColor   color{1, 1, 1, 1};
    uint32_t    tex_id    = 0;
    uint32_t    shader_id = 0;
    bool        wireframe = false;
};

struct DrawSkinnedCmd {
    F1uxSkinnedMesh mesh{};
    Mat4f           model{};
    F1uxColor       color{1, 1, 1, 1};
    bool            wireframe = false;
};

struct Gfx3DState {
    bool        gpu_ready    = false;
    sg_shader   default_shd{};
    sg_shader   skinned_shd{};
    sg_pipeline pip_solid{};
    sg_pipeline pip_lines{};
    sg_pipeline pip_skinned{};
    sg_buffer   line_vb{};
    uint32_t    white_tex_id = 0;

    bool        in_begin     = false;
    bool        wireframe    = false;
    uint32_t    active_shd   = 0;

    Mat4f       view{};
    Mat4f       proj{};
    F1uxVec3    cam_pos{};

    F1uxColor   ambient_col{1, 1, 1, 1};
    float       ambient_int  = 0.2f;

    F1uxVec3    dir_dir{-1, -2, -1};
    F1uxColor   dir_col{1, 1, 1, 1};
    float       dir_int      = 1.0f;

    int32_t     num_pts      = 0;
    float       pt_pos[kMaxPointLights][4]{};
    float       pt_col[kMaxPointLights][4]{};

    std::vector<TexSlot>      textures;
    std::vector<ShaderSlot>   shaders;
    std::vector<DrawMeshCmd>    mesh_cmds;
    std::vector<DrawSkinnedCmd> skinned_cmds;
    std::vector<F1uxVertex3D>   line_verts;
};

static Gfx3DState g_3d;

static uint32_t register_texture_from_rgba(const uint8_t* rgba, int32_t w, int32_t h) {
    sg_image_desc img_desc{};
    img_desc.width        = w;
    img_desc.height       = h;
    img_desc.pixel_format = SG_PIXELFORMAT_RGBA8;
    img_desc.data.ptr  = rgba;
    img_desc.data.size = static_cast<size_t>(w) * static_cast<size_t>(h) * 4;
    sg_image img = sg_make_image(&img_desc);

    sg_view_desc vd{};
    vd.texture.image = img;
    sg_view view = sg_make_view(&vd);

    sg_sampler_desc sd{};
    sd.min_filter     = SG_FILTER_LINEAR;
    sd.mag_filter     = SG_FILTER_LINEAR;
    sd.mipmap_filter  = SG_FILTER_LINEAR;
    sd.max_anisotropy = 8;
    sg_sampler smp = sg_make_sampler(&sd);

    TexSlot slot{};
    slot.img    = img;
    slot.view   = view;
    slot.smp    = smp;
    slot.width  = w;
    slot.height = h;
    slot.alive  = true;

    for (size_t i = 0; i < g_3d.textures.size(); ++i) {
        if (!g_3d.textures[i].alive) {
            g_3d.textures[i] = slot;
            return static_cast<uint32_t>(i + 1);
        }
    }
    g_3d.textures.push_back(slot);
    return static_cast<uint32_t>(g_3d.textures.size());
}

static sg_pipeline make_3d_pipeline(sg_shader shd, sg_primitive_type prim, sg_cull_mode cull) {
    sg_pipeline_desc p{};
    p.shader                   = shd;
    p.primitive_type           = prim;
    p.index_type               = (prim == SG_PRIMITIVETYPE_TRIANGLES) ? SG_INDEXTYPE_UINT32 : SG_INDEXTYPE_NONE;
    p.cull_mode                = cull;
    p.face_winding             = SG_FACEWINDING_CCW;
    p.depth.compare            = SG_COMPAREFUNC_LESS_EQUAL;
    p.depth.write_enabled      = true;
    p.layout.buffers[0].stride = sizeof(F1uxVertex3D);
    p.layout.attrs[0].format   = SG_VERTEXFORMAT_FLOAT3;
    p.layout.attrs[0].offset   = offsetof(F1uxVertex3D, pos);
    p.layout.attrs[1].format   = SG_VERTEXFORMAT_FLOAT3;
    p.layout.attrs[1].offset   = offsetof(F1uxVertex3D, normal);
    p.layout.attrs[2].format   = SG_VERTEXFORMAT_FLOAT2;
    p.layout.attrs[2].offset   = offsetof(F1uxVertex3D, uv);
    p.colors[0].blend.enabled           = true;
    p.colors[0].blend.src_factor_rgb    = SG_BLENDFACTOR_SRC_ALPHA;
    p.colors[0].blend.dst_factor_rgb    = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    p.colors[0].blend.src_factor_alpha  = SG_BLENDFACTOR_ONE;
    p.colors[0].blend.dst_factor_alpha  = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    return sg_make_pipeline(&p);
}

static void fill_default_shader_desc(sg_shader_desc& sd, const char* vs_src, const char* fs_src) {
    sd.attrs[0].glsl_name = "a_pos";    sd.attrs[0].hlsl_sem_name = "ATTR"; sd.attrs[0].hlsl_sem_index = 0;
    sd.attrs[1].glsl_name = "a_normal"; sd.attrs[1].hlsl_sem_name = "ATTR"; sd.attrs[1].hlsl_sem_index = 1;
    sd.attrs[2].glsl_name = "a_uv";     sd.attrs[2].hlsl_sem_name = "ATTR"; sd.attrs[2].hlsl_sem_index = 2;

    sd.uniform_blocks[0].stage              = SG_SHADERSTAGE_VERTEX;
    sd.uniform_blocks[0].size               = sizeof(VsUniforms3D);
    sd.uniform_blocks[0].hlsl_register_b_n  = 0;
    sd.uniform_blocks[0].glsl_uniforms[0]   = { SG_UNIFORMTYPE_MAT4, 1, "u_model" };
    sd.uniform_blocks[0].glsl_uniforms[1]   = { SG_UNIFORMTYPE_MAT4, 1, "u_view" };
    sd.uniform_blocks[0].glsl_uniforms[2]   = { SG_UNIFORMTYPE_MAT4, 1, "u_proj" };
    sd.uniform_blocks[0].glsl_uniforms[3]   = { SG_UNIFORMTYPE_MAT4, 1, "u_normal_mat" };

    sd.uniform_blocks[1].stage              = SG_SHADERSTAGE_FRAGMENT;
    sd.uniform_blocks[1].size               = sizeof(FsUniforms3D);
    sd.uniform_blocks[1].hlsl_register_b_n  = 1;
    sd.uniform_blocks[1].glsl_uniforms[0]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_color" };
    sd.uniform_blocks[1].glsl_uniforms[1]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_cam_pos" };
    sd.uniform_blocks[1].glsl_uniforms[2]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_ambient_color" };
    sd.uniform_blocks[1].glsl_uniforms[3]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_dir_light_dir" };
    sd.uniform_blocks[1].glsl_uniforms[4]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_dir_light_color" };
    sd.uniform_blocks[1].glsl_uniforms[5]   = { SG_UNIFORMTYPE_FLOAT4, 1, "u_flags" };
    sd.uniform_blocks[1].glsl_uniforms[6]   = { SG_UNIFORMTYPE_FLOAT4, kMaxPointLights, "u_point_pos" };
    sd.uniform_blocks[1].glsl_uniforms[7]   = { SG_UNIFORMTYPE_FLOAT4, kMaxPointLights, "u_point_col" };

    sd.views[0].texture.stage               = SG_SHADERSTAGE_FRAGMENT;
    sd.views[0].texture.hlsl_register_t_n   = 0;
    sd.samplers[0].stage                    = SG_SHADERSTAGE_FRAGMENT;
    sd.samplers[0].hlsl_register_s_n        = 0;
    sd.texture_sampler_pairs[0].stage        = SG_SHADERSTAGE_FRAGMENT;
    sd.texture_sampler_pairs[0].view_slot    = 0;
    sd.texture_sampler_pairs[0].sampler_slot = 0;
    sd.texture_sampler_pairs[0].glsl_name    = "u_albedo";

#if defined(SOKOL_D3D11)
    sd.vertex_func.source         = vs_src;
    sd.vertex_func.d3d11_target   = "vs_5_0";
    sd.fragment_func.source       = fs_src;
    sd.fragment_func.d3d11_target = "ps_5_0";
#else
    sd.vertex_func.source         = vs_src;
    sd.fragment_func.source       = fs_src;
#endif
}

static void ensure_3d_gpu_init() {
    if (g_3d.gpu_ready) return;
    if (!sg_isvalid()) return;

    sg_shader_desc sd{};
#if defined(SOKOL_D3D11)
    fill_default_shader_desc(sd, kHlslVs3D, kHlslFs3D);
#else
    fill_default_shader_desc(sd, kGlslVs3D, kGlslFs3D);
#endif
    g_3d.default_shd = sg_make_shader(&sd);
    g_3d.pip_solid   = make_3d_pipeline(g_3d.default_shd, SG_PRIMITIVETYPE_TRIANGLES, SG_CULLMODE_BACK);
    g_3d.pip_lines   = make_3d_pipeline(g_3d.default_shd, SG_PRIMITIVETYPE_LINES, SG_CULLMODE_NONE);

    sg_shader_desc ssd{};
#if defined(SOKOL_D3D11)
    fill_default_shader_desc(ssd, kHlslVsSkinned3D, kHlslFs3D);
#else
    fill_default_shader_desc(ssd, kGlslVsSkinned3D, kGlslFs3D);
#endif
    ssd.attrs[3].glsl_name = "a_joints";  ssd.attrs[3].hlsl_sem_name = "ATTR"; ssd.attrs[3].hlsl_sem_index = 3;
    ssd.attrs[4].glsl_name = "a_weights"; ssd.attrs[4].hlsl_sem_name = "ATTR"; ssd.attrs[4].hlsl_sem_index = 4;
    ssd.uniform_blocks[0].size = sizeof(VsUniformsSkinned3D);
    ssd.uniform_blocks[0].glsl_uniforms[4] = { SG_UNIFORMTYPE_MAT4, kMaxBones, "u_bones" };
    g_3d.skinned_shd = sg_make_shader(&ssd);

    sg_pipeline_desc sp{};
    sp.shader                   = g_3d.skinned_shd;
    sp.primitive_type           = SG_PRIMITIVETYPE_TRIANGLES;
    sp.index_type               = SG_INDEXTYPE_UINT32;
    sp.cull_mode                = SG_CULLMODE_BACK;
    sp.face_winding             = SG_FACEWINDING_CCW;
    sp.depth.compare            = SG_COMPAREFUNC_LESS_EQUAL;
    sp.depth.write_enabled      = true;
    sp.layout.buffers[0].stride = sizeof(F1uxVertexSkinned);
    sp.layout.attrs[0].format   = SG_VERTEXFORMAT_FLOAT3; sp.layout.attrs[0].offset = offsetof(F1uxVertexSkinned, pos);
    sp.layout.attrs[1].format   = SG_VERTEXFORMAT_FLOAT3; sp.layout.attrs[1].offset = offsetof(F1uxVertexSkinned, normal);
    sp.layout.attrs[2].format   = SG_VERTEXFORMAT_FLOAT2; sp.layout.attrs[2].offset = offsetof(F1uxVertexSkinned, uv);
    sp.layout.attrs[3].format   = SG_VERTEXFORMAT_FLOAT4; sp.layout.attrs[3].offset = offsetof(F1uxVertexSkinned, joints);
    sp.layout.attrs[4].format   = SG_VERTEXFORMAT_FLOAT4; sp.layout.attrs[4].offset = offsetof(F1uxVertexSkinned, weights);
    sp.colors[0].blend.enabled           = true;
    sp.colors[0].blend.src_factor_rgb    = SG_BLENDFACTOR_SRC_ALPHA;
    sp.colors[0].blend.dst_factor_rgb    = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    sp.colors[0].blend.src_factor_alpha  = SG_BLENDFACTOR_ONE;
    sp.colors[0].blend.dst_factor_alpha  = SG_BLENDFACTOR_ONE_MINUS_SRC_ALPHA;
    g_3d.pip_skinned = sg_make_pipeline(&sp);

    sg_buffer_desc lbd{};
    lbd.size                  = static_cast<size_t>(kMaxLineVerts) * sizeof(F1uxVertex3D);
    lbd.usage.vertex_buffer   = true;
    lbd.usage.write_transient = true;
    g_3d.line_vb = sg_make_buffer(&lbd);

    const uint8_t white[4] = {255, 255, 255, 255};
    g_3d.white_tex_id = register_texture_from_rgba(white, 1, 1);

    g_3d.gpu_ready = true;
}

static F1uxMesh3D upload_mesh_buffers(const std::vector<F1uxVertex3D>& verts,
                                      const std::vector<uint32_t>& indices) {
    F1uxMesh3D out{};
    if (verts.empty() || indices.empty() || !sg_isvalid()) return out;

    sg_buffer_desc vbd{};
    vbd.data.ptr            = verts.data();
    vbd.data.size           = verts.size() * sizeof(F1uxVertex3D);
    vbd.usage.vertex_buffer = true;
    sg_buffer vb            = sg_make_buffer(&vbd);

    sg_buffer_desc ibd{};
    ibd.data.ptr           = indices.data();
    ibd.data.size          = indices.size() * sizeof(uint32_t);
    ibd.usage.index_buffer = true;
    sg_buffer ib           = sg_make_buffer(&ibd);

    out.vao         = 1;
    out.vbo         = vb.id;
    out.ebo         = ib.id;
    out.index_count = static_cast<int32_t>(indices.size());
    return out;
}

static std::string read_text_file(const char* path) {
    if (!path) return {};
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return {};
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

} // namespace

/* ============================================================================
 * Public C ABI Implementation (f1ux_gfx3d_*)
 * ============================================================================ */

extern "C" {

F1UX_API unsigned char* f1ux_stbi_load_rgba(const char* path, int* out_w, int* out_h) {
    if (!path || !out_w || !out_h) return nullptr;
    int ch = 0;
    return stbi_load(path, out_w, out_h, &ch, 4);
}

F1UX_API void f1ux_stbi_image_free(void* pixels) {
    if (pixels) stbi_image_free(pixels);
}

void f1ux_gfx3d_begin(void* /*win*/, const F1uxCamera3D_V2* cam) {
    ensure_3d_gpu_init();
    g_3d.in_begin   = true;
    g_3d.num_pts    = 0;
    g_3d.active_shd = 0;
    g_3d.mesh_cmds.clear();
    g_3d.skinned_cmds.clear();
    g_3d.line_verts.clear();

    int32_t w = f1ux_screen_width();
    int32_t h = f1ux_screen_height();
    float aspect = (h > 0) ? (static_cast<float>(w) / static_cast<float>(h)) : (16.0f / 9.0f);
#if defined(SOKOL_GLCORE)
    GLint vp[4] = {0, 0, 0, 0};
    glGetIntegerv(GL_VIEWPORT, vp);
    if (vp[2] > 0 && vp[3] > 0) {
        aspect = static_cast<float>(vp[2]) / static_cast<float>(vp[3]);
    }
#endif

    if (cam) {
        g_3d.cam_pos = cam->pos;
        g_3d.view    = mat4_look_at(cam->pos, cam->target, cam->up);
        g_3d.proj    = mat4_perspective_fov(cam->fov > 1.0f ? cam->fov : 60.0f,
                                            aspect,
                                            cam->near_plane > 0.0001f ? cam->near_plane : 0.1f,
                                            cam->far_plane > 1.0f ? cam->far_plane : 1000.0f);
    } else {
        g_3d.cam_pos = {0, 2, 5};
        g_3d.view    = mat4_look_at({0, 2, 5}, {0, 0, 0}, {0, 1, 0});
        g_3d.proj    = mat4_perspective_fov(60.0f, aspect, 0.1f, 1000.0f);
    }
}

void f1ux_gfx3d_end(void) {
    g_3d.in_begin = false;
}

void f1ux_gfx3d_wireframe(bool enabled) {
    g_3d.wireframe = enabled;
}

void f1ux_gfx3d_ambient(F1uxColor color, float intensity) {
    g_3d.ambient_col = color;
    g_3d.ambient_int = intensity;
}

void f1ux_gfx3d_light_dir(F1uxVec3 dir, F1uxColor color, float intensity) {
    g_3d.dir_dir = dir;
    g_3d.dir_col = color;
    g_3d.dir_int = intensity;
}

void f1ux_gfx3d_light_point(F1uxVec3 pos, F1uxColor color, float radius, float intensity) {
    if (g_3d.num_pts >= kMaxPointLights) return;
    int idx = g_3d.num_pts++;
    g_3d.pt_pos[idx][0] = pos.x;
    g_3d.pt_pos[idx][1] = pos.y;
    g_3d.pt_pos[idx][2] = pos.z;
    g_3d.pt_pos[idx][3] = radius;
    g_3d.pt_col[idx][0] = color.r;
    g_3d.pt_col[idx][1] = color.g;
    g_3d.pt_col[idx][2] = color.b;
    g_3d.pt_col[idx][3] = intensity;
}

F1uxShader3D f1ux_gfx3d_shader_from_source(const char* vert_src, const char* frag_src) {
    ensure_3d_gpu_init();
    F1uxShader3D out{};
    if (!vert_src || !frag_src || !sg_isvalid()) return out;

#if defined(SOKOL_D3D11)
    if (std::strstr(vert_src, "#version") != nullptr || std::strstr(frag_src, "#version") != nullptr) {
        std::fprintf(stderr,
            "[gfx3d] Warning: GLSL shader passed on D3D11 backend; using built-in Uber-Shader fallback.\n");
        ShaderSlot slot{};
        slot.shd       = g_3d.default_shd;
        slot.pip       = g_3d.pip_solid;
        slot.alive     = true;
        slot.is_custom = false;
        g_3d.shaders.push_back(slot);
        out.program_id = static_cast<uint32_t>(g_3d.shaders.size());
        return out;
    }
#endif

    sg_shader_desc sd{};
    fill_default_shader_desc(sd, vert_src, frag_src);
    sg_shader shd = sg_make_shader(&sd);
    if (sg_query_shader_state(shd) != SG_RESOURCESTATE_VALID) {
        std::fprintf(stderr, "[gfx3d] Error: failed to compile custom shader from source.\n");
        return out;
    }

    ShaderSlot slot{};
    slot.shd       = shd;
    slot.pip       = make_3d_pipeline(shd, SG_PRIMITIVETYPE_TRIANGLES, SG_CULLMODE_BACK);
    slot.alive     = true;
    slot.is_custom = true;
    g_3d.shaders.push_back(slot);
    out.program_id = static_cast<uint32_t>(g_3d.shaders.size());
    return out;
}

F1uxShader3D f1ux_gfx3d_shader_load(const char* vert_path, const char* frag_path) {
    std::string vs = read_text_file(vert_path);
    std::string fs = read_text_file(frag_path);
    if (vs.empty() || fs.empty()) {
        std::fprintf(stderr, "[gfx3d] Error: cannot open shader files '%s' / '%s'\n",
                     vert_path ? vert_path : "(null)", frag_path ? frag_path : "(null)");
        return F1uxShader3D{};
    }
    F1uxShader3D sh = f1ux_gfx3d_shader_from_source(vs.c_str(), fs.c_str());
    if (sh.program_id == 0) {
        std::fprintf(stderr, "[gfx3d] Error in shader '%s' + '%s'\n",
                     vert_path ? vert_path : "", frag_path ? frag_path : "");
    }
    return sh;
}

void f1ux_gfx3d_use_shader(F1uxShader3D sh) {
    g_3d.active_shd = sh.program_id;
}

void f1ux_gfx3d_use_shader_default(void) {
    g_3d.active_shd = 0;
}

static ShaderSlot* get_shader_slot(const F1uxShader3D* sh) {
    if (!sh || sh->program_id == 0 || sh->program_id > g_3d.shaders.size()) return nullptr;
    ShaderSlot& s = g_3d.shaders[sh->program_id - 1];
    return s.alive ? &s : nullptr;
}

void f1ux_gfx3d_shader_set_i32(F1uxShader3D* sh, const char* name, int32_t val) {
    if (auto* s = get_shader_slot(sh); s && name) s->u_i32[name] = val;
}
void f1ux_gfx3d_shader_set_f32(F1uxShader3D* sh, const char* name, float val) {
    if (auto* s = get_shader_slot(sh); s && name) s->u_f32[name] = val;
}
void f1ux_gfx3d_shader_set_vec2(F1uxShader3D* sh, const char* name, F1uxVec2 val) {
    if (auto* s = get_shader_slot(sh); s && name) s->u_vec2[name] = val;
}
void f1ux_gfx3d_shader_set_vec3(F1uxShader3D* sh, const char* name, F1uxVec3 val) {
    if (auto* s = get_shader_slot(sh); s && name) s->u_vec3[name] = val;
}
void f1ux_gfx3d_shader_set_vec4(F1uxShader3D* sh, const char* name, F1uxColor val) {
    if (auto* s = get_shader_slot(sh); s && name) s->u_vec4[name] = val;
}
void f1ux_gfx3d_shader_set_mat4(F1uxShader3D* sh, const char* name, const F1uxMat4* val) {
    if (auto* s = get_shader_slot(sh); s && name && val) {
        Mat4f m{};
        std::memcpy(m.m, val->m, sizeof(m.m));
        s->u_mat4[name] = m;
    }
}
void f1ux_gfx3d_shader_set_texture(F1uxShader3D* sh, const char* name, int32_t slot_idx, F1uxTexture3D tex) {
    if (auto* s = get_shader_slot(sh); s && name) {
        s->u_i32[name] = static_cast<int32_t>(tex.id);
        (void)slot_idx;
    }
}
void f1ux_gfx3d_shader_destroy(F1uxShader3D* sh) {
    if (auto* s = get_shader_slot(sh)) {
        if (s->is_custom) {
            sg_destroy_pipeline(s->pip);
            sg_destroy_shader(s->shd);
        }
        s->alive = false;
        sh->program_id = 0;
    }
}

F1uxMesh3D f1ux_gfx3d_mesh_create(const F1uxVec3* verts, int64_t n_verts,
                                  const F1uxVec3* normals, int64_t n_normals,
                                  const F1uxVec2* uvs, int64_t n_uvs,
                                  const uint32_t* indices, int64_t n_indices) {
    if (!verts || n_verts <= 0 || !indices || n_indices <= 0) return F1uxMesh3D{};
    std::vector<F1uxVertex3D> vbuf(static_cast<size_t>(n_verts));
    for (int64_t i = 0; i < n_verts; ++i) {
        vbuf[i].pos[0] = verts[i].x;
        vbuf[i].pos[1] = verts[i].y;
        vbuf[i].pos[2] = verts[i].z;
        if (normals && i < n_normals) {
            vbuf[i].normal[0] = normals[i].x;
            vbuf[i].normal[1] = normals[i].y;
            vbuf[i].normal[2] = normals[i].z;
        } else {
            vbuf[i].normal[0] = 0.0f; vbuf[i].normal[1] = 1.0f; vbuf[i].normal[2] = 0.0f;
        }
        if (uvs && i < n_uvs) {
            vbuf[i].uv[0] = uvs[i].x;
            vbuf[i].uv[1] = uvs[i].y;
        }
    }
    std::vector<uint32_t> ibuf(indices, indices + n_indices);
    return upload_mesh_buffers(vbuf, ibuf);
}

F1uxMesh3D f1ux_gfx3d_mesh_cube(float size) {
    float h = size * 0.5f;
    std::vector<F1uxVertex3D> v = {
        // +Z
        {{-h,-h, h},{0,0,1},{0,0}}, {{ h,-h, h},{0,0,1},{1,0}}, {{ h, h, h},{0,0,1},{1,1}}, {{-h, h, h},{0,0,1},{0,1}},
        // -Z
        {{ h,-h,-h},{0,0,-1},{0,0}}, {{-h,-h,-h},{0,0,-1},{1,0}}, {{-h, h,-h},{0,0,-1},{1,1}}, {{ h, h,-h},{0,0,-1},{0,1}},
        // +X
        {{ h,-h, h},{1,0,0},{0,0}}, {{ h,-h,-h},{1,0,0},{1,0}}, {{ h, h,-h},{1,0,0},{1,1}}, {{ h, h, h},{1,0,0},{0,1}},
        // -X
        {{-h,-h,-h},{-1,0,0},{0,0}}, {{-h,-h, h},{-1,0,0},{1,0}}, {{-h, h, h},{-1,0,0},{1,1}}, {{-h, h,-h},{-1,0,0},{0,1}},
        // +Y
        {{-h, h, h},{0,1,0},{0,0}}, {{ h, h, h},{0,1,0},{1,0}}, {{ h, h,-h},{0,1,0},{1,1}}, {{-h, h,-h},{0,1,0},{0,1}},
        // -Y
        {{-h,-h,-h},{0,-1,0},{0,0}}, {{ h,-h,-h},{0,-1,0},{1,0}}, {{ h,-h, h},{0,-1,0},{1,1}}, {{-h,-h, h},{0,-1,0},{0,1}},
    };
    std::vector<uint32_t> idx;
    idx.reserve(36);
    for (uint32_t f = 0; f < 6; ++f) {
        uint32_t b = f * 4;
        idx.push_back(b + 0); idx.push_back(b + 1); idx.push_back(b + 2);
        idx.push_back(b + 0); idx.push_back(b + 2); idx.push_back(b + 3);
    }
    return upload_mesh_buffers(v, idx);
}

F1uxMesh3D f1ux_gfx3d_mesh_plane(float width, float depth) {
    float hw = width * 0.5f;
    float hd = depth * 0.5f;
    std::vector<F1uxVertex3D> v = {
        {{-hw, 0.0f,  hd}, {0, 1, 0}, {0, 0}},
        {{ hw, 0.0f,  hd}, {0, 1, 0}, {1, 0}},
        {{ hw, 0.0f, -hd}, {0, 1, 0}, {1, 1}},
        {{-hw, 0.0f, -hd}, {0, 1, 0}, {0, 1}},
    };
    std::vector<uint32_t> idx = {0, 1, 2, 0, 2, 3};
    return upload_mesh_buffers(v, idx);
}

F1uxMesh3D f1ux_gfx3d_mesh_sphere(float radius, int32_t rings) {
    if (rings < 4) rings = 4;
    int32_t sectors = rings * 2;
    const float kPi = 3.14159265358979323846f;
    std::vector<F1uxVertex3D> verts;
    std::vector<uint32_t> indices;

    for (int32_t r = 0; r <= rings; ++r) {
        float v = static_cast<float>(r) / static_cast<float>(rings);
        float phi = v * kPi;
        for (int32_t s = 0; s <= sectors; ++s) {
            float u = static_cast<float>(s) / static_cast<float>(sectors);
            float theta = u * 2.0f * kPi;
            float nx = std::sin(phi) * std::cos(theta);
            float ny = std::cos(phi);
            float nz = std::sin(phi) * std::sin(theta);
            F1uxVertex3D vert{};
            vert.pos[0]    = nx * radius;
            vert.pos[1]    = ny * radius;
            vert.pos[2]    = nz * radius;
            vert.normal[0] = nx;
            vert.normal[1] = ny;
            vert.normal[2] = nz;
            vert.uv[0]     = u;
            vert.uv[1]     = 1.0f - v;
            verts.push_back(vert);
        }
    }
    for (int32_t r = 0; r < rings; ++r) {
        for (int32_t s = 0; s < sectors; ++s) {
            uint32_t i0 = static_cast<uint32_t>(r * (sectors + 1) + s);
            uint32_t i1 = i0 + 1;
            uint32_t i2 = i0 + static_cast<uint32_t>(sectors + 1);
            uint32_t i3 = i2 + 1;
            indices.push_back(i0); indices.push_back(i2); indices.push_back(i1);
            indices.push_back(i1); indices.push_back(i2); indices.push_back(i3);
        }
    }
    return upload_mesh_buffers(verts, indices);
}

/* ============================================================================
 * Wavefront OBJ Parser (Arena-backed)
 * ============================================================================ */

F1uxMesh3D f1ux_gfx3d_load_obj(const char* path, F1uxArena* ar) {
    std::string text = read_text_file(path);
    if (text.empty()) {
        std::fprintf(stderr, "[gfx3d] Error: cannot open OBJ '%s'\n", path ? path : "(null)");
        return F1uxMesh3D{};
    }

    // Count elements for arena allocation
    size_t n_v = 0, n_vn = 0, n_vt = 0, n_f = 0;
    {
        std::istringstream ss(text);
        std::string line;
        while (std::getline(ss, line)) {
            if (line.size() < 2) continue;
            if (line[0] == 'v' && line[1] == ' ') ++n_v;
            else if (line[0] == 'v' && line[1] == 'n') ++n_vn;
            else if (line[0] == 'v' && line[1] == 't') ++n_vt;
            else if (line[0] == 'f' && line[1] == ' ') ++n_f;
        }
    }

    auto alloc_arr = [&](size_t bytes) -> void* {
        if (ar) return f1ux_arena_alloc_aligned(ar, static_cast<int64_t>(bytes), 16);
        return std::malloc(bytes);
    };

    F1uxVec3* pos_arr  = static_cast<F1uxVec3*>(alloc_arr((n_v + 1) * sizeof(F1uxVec3)));
    F1uxVec3* norm_arr = static_cast<F1uxVec3*>(alloc_arr((n_vn + 1) * sizeof(F1uxVec3)));
    F1uxVec2* uv_arr   = static_cast<F1uxVec2*>(alloc_arr((n_vt + 1) * sizeof(F1uxVec2)));
    size_t iv = 0, ivn = 0, ivt = 0;

    std::vector<F1uxVertex3D> out_verts;
    std::vector<uint32_t>     out_indices;
    out_verts.reserve(n_f * 3);
    out_indices.reserve(n_f * 3);
    std::unordered_map<uint64_t, uint32_t> dedup;

    auto resolve_idx = [](int idx, size_t count) -> int {
        if (idx > 0) return idx - 1;
        if (idx < 0) return static_cast<int>(count) + idx;
        return -1;
    };

    std::istringstream ss(text);
    std::string line;
    bool has_normals = false;
    while (std::getline(ss, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        std::string tag;
        ls >> tag;
        if (tag == "v") {
            F1uxVec3 p{};
            ls >> p.x >> p.y >> p.z;
            if (iv < n_v) pos_arr[iv++] = p;
        } else if (tag == "vn") {
            F1uxVec3 n{};
            ls >> n.x >> n.y >> n.z;
            if (ivn < n_vn) norm_arr[ivn++] = n;
        } else if (tag == "vt") {
            F1uxVec2 t{};
            ls >> t.x >> t.y;
            if (ivt < n_vt) uv_arr[ivt++] = t;
        } else if (tag == "f") {
            std::vector<uint32_t> poly;
            std::string tok;
            while (ls >> tok) {
                int vi = 0, ti = 0, ni = 0;
                const char* p = tok.c_str();
                vi = std::atoi(p);
                const char* s1 = std::strchr(p, '/');
                if (s1) {
                    if (s1[1] != '/' && s1[1] != '\0') ti = std::atoi(s1 + 1);
                    const char* s2 = std::strchr(s1 + 1, '/');
                    if (s2 && s2[1] != '\0') ni = std::atoi(s2 + 1);
                }
                int rvi = resolve_idx(vi, iv);
                int rti = resolve_idx(ti, ivt);
                int rni = resolve_idx(ni, ivn);
                if (rvi < 0 || static_cast<size_t>(rvi) >= iv) continue;

                uint64_t key = (static_cast<uint64_t>(rvi & 0xFFFFF) << 40) |
                               (static_cast<uint64_t>((rti + 1) & 0xFFFFF) << 20) |
                               static_cast<uint64_t>((rni + 1) & 0xFFFFF);
                auto it = dedup.find(key);
                if (it != dedup.end()) {
                    poly.push_back(it->second);
                } else {
                    F1uxVertex3D vert{};
                    vert.pos[0] = pos_arr[rvi].x;
                    vert.pos[1] = pos_arr[rvi].y;
                    vert.pos[2] = pos_arr[rvi].z;
                    if (rti >= 0 && static_cast<size_t>(rti) < ivt) {
                        vert.uv[0] = uv_arr[rti].x;
                        vert.uv[1] = uv_arr[rti].y;
                    }
                    if (rni >= 0 && static_cast<size_t>(rni) < ivn) {
                        vert.normal[0] = norm_arr[rni].x;
                        vert.normal[1] = norm_arr[rni].y;
                        vert.normal[2] = norm_arr[rni].z;
                        has_normals = true;
                    }
                    uint32_t idx = static_cast<uint32_t>(out_verts.size());
                    out_verts.push_back(vert);
                    dedup[key] = idx;
                    poly.push_back(idx);
                }
            }
            for (size_t k = 1; k + 1 < poly.size(); ++k) {
                out_indices.push_back(poly[0]);
                out_indices.push_back(poly[k]);
                out_indices.push_back(poly[k + 1]);
            }
        }
    }

    if (!ar) {
        std::free(pos_arr);
        std::free(norm_arr);
        std::free(uv_arr);
    }

    if (!has_normals) {
        for (size_t i = 0; i + 2 < out_indices.size(); i += 3) {
            F1uxVertex3D& v0 = out_verts[out_indices[i]];
            F1uxVertex3D& v1 = out_verts[out_indices[i + 1]];
            F1uxVertex3D& v2 = out_verts[out_indices[i + 2]];
            float ux = v1.pos[0] - v0.pos[0], uy = v1.pos[1] - v0.pos[1], uz = v1.pos[2] - v0.pos[2];
            float vx = v2.pos[0] - v0.pos[0], vy = v2.pos[1] - v0.pos[1], vz = v2.pos[2] - v0.pos[2];
            float nx = uy * vz - uz * vy;
            float ny = uz * vx - ux * vz;
            float nz = ux * vy - uy * vx;
            for (int k = 0; k < 3; ++k) {
                F1uxVertex3D& vt = out_verts[out_indices[i + k]];
                vt.normal[0] += nx; vt.normal[1] += ny; vt.normal[2] += nz;
            }
        }
        for (auto& vt : out_verts) {
            float l = std::sqrt(vt.normal[0]*vt.normal[0] + vt.normal[1]*vt.normal[1] + vt.normal[2]*vt.normal[2]);
            if (l > 1e-6f) {
                vt.normal[0] /= l; vt.normal[1] /= l; vt.normal[2] /= l;
            } else {
                vt.normal[1] = 1.0f;
            }
        }
    }

    return upload_mesh_buffers(out_verts, out_indices);
}

/* ============================================================================
 * Autodesk FBX Parser (via ufbx with F1uxArena allocator)
 * ============================================================================ */

static void* ufbx_arena_alloc_fn(void* user, size_t size) {
    F1uxArena* ar = static_cast<F1uxArena*>(user);
    return f1ux_arena_alloc_aligned(ar, static_cast<int64_t>(size), 16);
}
static void* ufbx_arena_realloc_fn(void* user, void* old_ptr, size_t old_size, size_t new_size) {
    if (!old_ptr) return ufbx_arena_alloc_fn(user, new_size);
    if (new_size <= old_size) return old_ptr;
    void* p = ufbx_arena_alloc_fn(user, new_size);
    if (p && old_size > 0) std::memcpy(p, old_ptr, old_size);
    return p;
}
static void ufbx_arena_free_fn(void*, void*, size_t) {}

F1uxMesh3D f1ux_gfx3d_load_fbx(const char* path, F1uxArena* ar) {
    if (!path) return F1uxMesh3D{};
    ufbx_load_opts opts{};
    if (ar) {
        opts.temp_allocator.allocator.alloc_fn   = ufbx_arena_alloc_fn;
        opts.temp_allocator.allocator.realloc_fn = ufbx_arena_realloc_fn;
        opts.temp_allocator.allocator.free_fn    = ufbx_arena_free_fn;
        opts.temp_allocator.allocator.user       = ar;
        opts.result_allocator.allocator          = opts.temp_allocator.allocator;
    }

    ufbx_error error{};
    ufbx_scene* scene = ufbx_load_file(path, &opts, &error);
    if (!scene) {
        std::fprintf(stderr, "[gfx3d] Error loading FBX '%s': %s\n", path, error.description.data);
        return F1uxMesh3D{};
    }

    std::vector<F1uxVertex3D> out_verts;
    std::vector<uint32_t>     out_indices;
    std::vector<uint32_t>     tri_buf(64);

    for (size_t ni = 0; ni < scene->nodes.count; ++ni) {
        ufbx_node* node = scene->nodes.data[ni];
        if (!node->mesh) continue;
        ufbx_mesh* mesh = node->mesh;
        ufbx_matrix m = node->geometry_to_world;
        ufbx_matrix nm = ufbx_matrix_for_normals(&m);

        for (size_t fi = 0; fi < mesh->faces.count; ++fi) {
            ufbx_face face = mesh->faces.data[fi];
            size_t max_tris = face.num_indices >= 3 ? (face.num_indices - 2) * 3 : 0;
            if (max_tris == 0) continue;
            if (tri_buf.size() < max_tris) tri_buf.resize(max_tris);

            uint32_t num_tris = ufbx_triangulate_face(tri_buf.data(), tri_buf.size(), mesh, face);
            for (uint32_t ti = 0; ti < num_tris * 3; ++ti) {
                uint32_t idx = tri_buf[ti];
                ufbx_vec3 wp = ufbx_transform_position(&m, ufbx_get_vertex_vec3(&mesh->vertex_position, idx));
                ufbx_vec3 wn{0, 1, 0};
                if (mesh->vertex_normal.exists) {
                    wn = ufbx_transform_direction(&nm, ufbx_get_vertex_vec3(&mesh->vertex_normal, idx));
                    float nl = static_cast<float>(std::sqrt(wn.x*wn.x + wn.y*wn.y + wn.z*wn.z));
                    if (nl > 1e-6f) { wn.x /= nl; wn.y /= nl; wn.z /= nl; }
                }
                ufbx_vec2 uv{0, 0};
                if (mesh->vertex_uv.exists) {
                    uv = ufbx_get_vertex_vec2(&mesh->vertex_uv, idx);
                }
                F1uxVertex3D v{};
                v.pos[0]    = static_cast<float>(wp.x);
                v.pos[1]    = static_cast<float>(wp.y);
                v.pos[2]    = static_cast<float>(wp.z);
                v.normal[0] = static_cast<float>(wn.x);
                v.normal[1] = static_cast<float>(wn.y);
                v.normal[2] = static_cast<float>(wn.z);
                v.uv[0]     = static_cast<float>(uv.x);
                v.uv[1]     = static_cast<float>(uv.y);

                out_indices.push_back(static_cast<uint32_t>(out_verts.size()));
                out_verts.push_back(v);
            }
        }
    }

    if (!ar) ufbx_free_scene(scene);
    return upload_mesh_buffers(out_verts, out_indices);
}

void f1ux_gfx3d_mesh_destroy(F1uxMesh3D* m) {
    if (!m) return;
    if (m->vbo && sg_isvalid()) sg_destroy_buffer(sg_buffer{m->vbo});
    if (m->ebo && sg_isvalid()) sg_destroy_buffer(sg_buffer{m->ebo});
    m->vao = m->vbo = m->ebo = 0;
    m->index_count = 0;
}

/* ============================================================================
 * Texture Loading (stb_image)
 * ============================================================================ */

F1uxTexture3D f1ux_gfx3d_load_texture(const char* path) {
    ensure_3d_gpu_init();
    F1uxTexture3D out{};
    if (!path || !sg_isvalid()) return out;

    stbi_set_flip_vertically_on_load(1);
    int w = 0, h = 0, ch = 0;
    uint8_t* pixels = stbi_load(path, &w, &h, &ch, 4);
    if (!pixels) {
        std::fprintf(stderr, "[gfx3d] Error loading texture '%s'\n", path);
        return out;
    }

    out.id     = register_texture_from_rgba(pixels, w, h);
    out.width  = w;
    out.height = h;
    stbi_image_free(pixels);
    return out;
}

void f1ux_gfx3d_texture_destroy(F1uxTexture3D* tex) {
    if (!tex || tex->id == 0 || tex->id > g_3d.textures.size()) return;
    TexSlot& s = g_3d.textures[tex->id - 1];
    if (s.alive && sg_isvalid()) {
        sg_destroy_view(s.view);
        sg_destroy_sampler(s.smp);
        sg_destroy_image(s.img);
    }
    s.alive = false;
    tex->id = 0;
    tex->width = tex->height = 0;
}

/* ============================================================================
 * Draw Submission & Render Pass
 * ============================================================================ */

void f1ux_gfx3d_draw_mesh(F1uxMesh3D m, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor color) {
    if (!m.vbo || !m.ebo || m.index_count <= 0) return;
    DrawMeshCmd cmd{};
    cmd.mesh      = m;
    cmd.model     = mat4_trs(pos, rot, scale);
    cmd.color     = color;
    cmd.tex_id    = 0;
    cmd.shader_id = g_3d.active_shd;
    cmd.wireframe = g_3d.wireframe;
    g_3d.mesh_cmds.push_back(cmd);
}

void f1ux_gfx3d_draw_mesh_tex(F1uxMesh3D m, F1uxTexture3D tex, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor tint) {
    if (!m.vbo || !m.ebo || m.index_count <= 0) return;
    DrawMeshCmd cmd{};
    cmd.mesh      = m;
    cmd.model     = mat4_trs(pos, rot, scale);
    cmd.color     = tint;
    cmd.tex_id    = tex.id;
    cmd.shader_id = g_3d.active_shd;
    cmd.wireframe = g_3d.wireframe;
    g_3d.mesh_cmds.push_back(cmd);
}

void f1ux_gfx3d_draw_mesh_mat(F1uxMesh3D m, const F1uxMat4* transform, F1uxColor color) {
    if (!m.vbo || !m.ebo || m.index_count <= 0) return;
    DrawMeshCmd cmd{};
    cmd.mesh = m;
    if (transform) std::memcpy(cmd.model.m, transform->m, sizeof(cmd.model.m));
    else cmd.model = mat4_id();
    cmd.color     = color;
    cmd.tex_id    = 0;
    cmd.shader_id = g_3d.active_shd;
    cmd.wireframe = g_3d.wireframe;
    g_3d.mesh_cmds.push_back(cmd);
}

void f1ux_gfx3d_draw_line_3d(F1uxVec3 p1, F1uxVec3 p2, F1uxColor color) {
    if (g_3d.line_verts.size() + 2 > static_cast<size_t>(kMaxLineVerts)) return;
    F1uxVertex3D v1{};
    v1.pos[0] = p1.x; v1.pos[1] = p1.y; v1.pos[2] = p1.z;
    v1.normal[0] = color.r; v1.normal[1] = color.g; v1.normal[2] = color.b;
    v1.uv[0] = color.a;
    F1uxVertex3D v2 = v1;
    v2.pos[0] = p2.x; v2.pos[1] = p2.y; v2.pos[2] = p2.z;
    g_3d.line_verts.push_back(v1);
    g_3d.line_verts.push_back(v2);
}

void f1ux_gfx3d_draw_grid(int32_t slices, float spacing) {
    if (slices < 1) slices = 1;
    float half = static_cast<float>(slices) * spacing * 0.5f;
    F1uxColor major{0.35f, 0.38f, 0.45f, 0.7f};
    F1uxColor axis_x{0.75f, 0.25f, 0.25f, 0.85f};
    F1uxColor axis_z{0.25f, 0.45f, 0.85f, 0.85f};
    for (int32_t i = 0; i <= slices; ++i) {
        float offset = -half + static_cast<float>(i) * spacing;
        bool is_center = (std::fabs(offset) < 1e-4f);
        f1ux_gfx3d_draw_line_3d({offset, 0.0f, -half}, {offset, 0.0f, half}, is_center ? axis_z : major);
        f1ux_gfx3d_draw_line_3d({-half, 0.0f, offset}, {half, 0.0f, offset}, is_center ? axis_x : major);
    }
}

void f1ux_gfx3d_render_pass(void) {
    if (!g_3d.gpu_ready) return;
    if (g_3d.mesh_cmds.empty() && g_3d.line_verts.empty()) return;

    FsUniforms3D fs_base{};
    fs_base.u_cam_pos[0] = g_3d.cam_pos.x;
    fs_base.u_cam_pos[1] = g_3d.cam_pos.y;
    fs_base.u_cam_pos[2] = g_3d.cam_pos.z;
    fs_base.u_ambient_color[0] = g_3d.ambient_col.r;
    fs_base.u_ambient_color[1] = g_3d.ambient_col.g;
    fs_base.u_ambient_color[2] = g_3d.ambient_col.b;
    fs_base.u_ambient_color[3] = g_3d.ambient_int;
    fs_base.u_dir_light_dir[0] = g_3d.dir_dir.x;
    fs_base.u_dir_light_dir[1] = g_3d.dir_dir.y;
    fs_base.u_dir_light_dir[2] = g_3d.dir_dir.z;
    fs_base.u_dir_light_dir[3] = g_3d.dir_int;
    fs_base.u_dir_light_color[0] = g_3d.dir_col.r;
    fs_base.u_dir_light_color[1] = g_3d.dir_col.g;
    fs_base.u_dir_light_color[2] = g_3d.dir_col.b;
    fs_base.u_dir_light_color[3] = g_3d.dir_col.a;
    fs_base.u_flags[1] = static_cast<float>(g_3d.num_pts);
    std::memcpy(fs_base.u_point_pos, g_3d.pt_pos, sizeof(g_3d.pt_pos));
    std::memcpy(fs_base.u_point_col, g_3d.pt_col, sizeof(g_3d.pt_col));

    const TexSlot& white_slot = g_3d.textures[g_3d.white_tex_id - 1];

    // 1. Draw 3D meshes
    for (const auto& cmd : g_3d.mesh_cmds) {
#if defined(SOKOL_GLCORE)
        glPolygonMode(GL_FRONT_AND_BACK, cmd.wireframe ? GL_LINE : GL_FILL);
#endif
        sg_pipeline pip = g_3d.pip_solid;
        if (cmd.shader_id > 0 && cmd.shader_id <= g_3d.shaders.size() && g_3d.shaders[cmd.shader_id - 1].alive) {
            pip = g_3d.shaders[cmd.shader_id - 1].pip;
        }
        sg_apply_pipeline(pip);

        const TexSlot* tslot = &white_slot;
        bool use_tex = false;
        if (cmd.tex_id > 0 && cmd.tex_id <= g_3d.textures.size() && g_3d.textures[cmd.tex_id - 1].alive) {
            tslot = &g_3d.textures[cmd.tex_id - 1];
            use_tex = true;
        }

        sg_bindings bind{};
        bind.vertex_buffers[0] = sg_buffer{cmd.mesh.vbo};
        bind.index_buffer      = sg_buffer{cmd.mesh.ebo};
        bind.views[0]          = tslot->view;
        bind.samplers[0]       = tslot->smp;
        sg_apply_bindings(&bind);

        VsUniforms3D vsu{};
        vsu.u_model      = cmd.model;
        vsu.u_view       = g_3d.view;
        vsu.u_proj       = g_3d.proj;
        vsu.u_normal_mat = mat4_normal_from_model(cmd.model);
        sg_apply_uniforms(0, SG_RANGE(vsu));

        FsUniforms3D fsu = fs_base;
        fsu.u_color[0] = cmd.color.r;
        fsu.u_color[1] = cmd.color.g;
        fsu.u_color[2] = cmd.color.b;
        fsu.u_color[3] = cmd.color.a;
        fsu.u_flags[0] = use_tex ? 1.0f : 0.0f;
        fsu.u_flags[2] = 0.0f;
        sg_apply_uniforms(1, SG_RANGE(fsu));

        sg_draw(0, cmd.mesh.index_count, 1);
    }
#if defined(SOKOL_GLCORE)
    glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
#endif

    // 2. Draw 3D lines & grid (unlit)
    if (!g_3d.line_verts.empty()) {
        sg_write_buffer_desc wb{};
        wb.src.data   = {g_3d.line_verts.data(), g_3d.line_verts.size() * sizeof(F1uxVertex3D)};
        wb.dst.buffer = g_3d.line_vb;
        sg_write_buffer_transient(&wb);

        sg_apply_pipeline(g_3d.pip_lines);
        sg_bindings bind{};
        bind.vertex_buffers[0] = g_3d.line_vb;
        bind.views[0]          = white_slot.view;
        bind.samplers[0]       = white_slot.smp;
        sg_apply_bindings(&bind);

        VsUniforms3D vsu{};
        vsu.u_model      = mat4_id();
        vsu.u_view       = g_3d.view;
        vsu.u_proj       = g_3d.proj;
        vsu.u_normal_mat = mat4_id();
        sg_apply_uniforms(0, SG_RANGE(vsu));

        FsUniforms3D fsu = fs_base;
        fsu.u_color[0] = 0.4f; fsu.u_color[1] = 0.45f; fsu.u_color[2] = 0.55f; fsu.u_color[3] = 0.8f;
        fsu.u_flags[0] = 0.0f;
        fsu.u_flags[2] = 1.0f; /* unlit */
        sg_apply_uniforms(1, SG_RANGE(fsu));

        sg_draw(0, static_cast<int>(g_3d.line_verts.size()), 1);
    }

    g_3d.mesh_cmds.clear();

    // 1b. Draw skinned meshes
    for (const auto& cmd : g_3d.skinned_cmds) {
        if (cmd.mesh.vbo == 0 || cmd.mesh.ebo == 0 || cmd.mesh.index_count <= 0) continue;
        sg_apply_pipeline(g_3d.pip_skinned);
        sg_bindings bind{};
        bind.vertex_buffers[0] = sg_buffer{cmd.mesh.vbo};
        bind.index_buffer      = sg_buffer{cmd.mesh.ebo};
        bind.views[0]          = white_slot.view;
        bind.samplers[0]       = white_slot.smp;
        sg_apply_bindings(&bind);

        VsUniformsSkinned3D vsu{};
        vsu.u_model      = cmd.model;
        vsu.u_view       = g_3d.view;
        vsu.u_proj       = g_3d.proj;
        vsu.u_normal_mat = mat4_normal_from_model(cmd.model);
        for (int i = 0; i < kMaxBones; ++i) vsu.u_bones[i] = mat4_id();
        if (cmd.mesh.handle) {
            struct SkinnedBoneView { Mat4f bones[kMaxBones]; };
            const auto* bv = static_cast<const SkinnedBoneView*>(cmd.mesh.handle);
            std::memcpy(vsu.u_bones, bv->bones, sizeof(vsu.u_bones));
        }
        sg_apply_uniforms(0, SG_RANGE(vsu));

        FsUniforms3D fsu = fs_base;
        fsu.u_color[0] = cmd.color.r;
        fsu.u_color[1] = cmd.color.g;
        fsu.u_color[2] = cmd.color.b;
        fsu.u_color[3] = cmd.color.a;
        fsu.u_flags[0] = 0.0f;
        fsu.u_flags[2] = 0.0f;
        sg_apply_uniforms(1, SG_RANGE(fsu));

        sg_draw(0, cmd.mesh.index_count, 1);
    }
    g_3d.skinned_cmds.clear();

    g_3d.line_verts.clear();
}

/* Pointer/out-param ABI wrappers for cross-platform Win64/SysV struct calls */
void f1ux_gfx3d_shader_load_out(const char* vs, const char* fs, F1uxShader3D* out) {
    if (out) *out = f1ux_gfx3d_shader_load(vs, fs);
}
void f1ux_gfx3d_shader_from_source_out(const char* vs, const char* fs, F1uxShader3D* out) {
    if (out) *out = f1ux_gfx3d_shader_from_source(vs, fs);
}
void f1ux_gfx3d_use_shader_ptr(const F1uxShader3D* sh) {
    if (sh) f1ux_gfx3d_use_shader(*sh);
}
void f1ux_gfx3d_shader_set_texture_ptr(F1uxShader3D* sh, const char* name, int32_t slot, const F1uxTexture3D* tex) {
    if (tex) f1ux_gfx3d_shader_set_texture(sh, name, slot, *tex);
}
void f1ux_gfx3d_mesh_create_out(const F1uxVec3* verts, int64_t n_verts,
                                const F1uxVec3* normals, int64_t n_normals,
                                const F1uxVec2* uvs, int64_t n_uvs,
                                const uint32_t* indices, int64_t n_indices,
                                F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_mesh_create(verts, n_verts, normals, n_normals, uvs, n_uvs, indices, n_indices);
}
void f1ux_gfx3d_mesh_cube_out(float size, F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_mesh_cube(size);
}
void f1ux_gfx3d_mesh_sphere_out(float radius, int32_t rings, F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_mesh_sphere(radius, rings);
}
void f1ux_gfx3d_mesh_plane_out(float width, float depth, F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_mesh_plane(width, depth);
}
void f1ux_gfx3d_load_obj_out(const char* path, F1uxArena* ar, F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_load_obj(path, ar);
}
void f1ux_gfx3d_load_fbx_out(const char* path, F1uxArena* ar, F1uxMesh3D* out) {
    if (out) *out = f1ux_gfx3d_load_fbx(path, ar);
}
void f1ux_gfx3d_load_texture_out(const char* path, F1uxTexture3D* out) {
    if (out) *out = f1ux_gfx3d_load_texture(path);
}
void f1ux_gfx3d_draw_mesh_ptr(const F1uxMesh3D* m, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor color) {
    if (m) f1ux_gfx3d_draw_mesh(*m, pos, rot, scale, color);
}
void f1ux_gfx3d_draw_mesh_tex_ptr(const F1uxMesh3D* m, const F1uxTexture3D* tex, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor tint) {
    if (m && tex) f1ux_gfx3d_draw_mesh_tex(*m, *tex, pos, rot, scale, tint);
}
void f1ux_gfx3d_draw_mesh_mat_ptr(const F1uxMesh3D* m, const F1uxMat4* transform, F1uxColor color) {
    if (m) f1ux_gfx3d_draw_mesh_mat(*m, transform, color);
}

void f1ux_gfx3d_screen_to_ray_out(void* /*win*/, const F1uxCamera3D_V2* cam, F1uxVec2 screen_pos, F1uxRay* out) {
    if (!out) return;
    *out = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, -1.0f}};
    if (!cam) return;

    int32_t sw = f1ux_screen_width();
    int32_t sh = f1ux_screen_height();
    if (sw <= 1) sw = 1280;
    if (sh <= 1) sh = 720;

    const float w = static_cast<float>(sw);
    const float h = static_cast<float>(sh);
    const float ndc_x = (2.0f * screen_pos.x) / w - 1.0f;
    const float ndc_y = 1.0f - (2.0f * screen_pos.y) / h;

    auto norm3 = [](F1uxVec3 v) -> F1uxVec3 {
        const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
        if (l2 < 1e-12f) return {0.0f, 0.0f, -1.0f};
        const float inv = 1.0f / std::sqrt(l2);
        return {v.x * inv, v.y * inv, v.z * inv};
    };
    auto cross3 = [](F1uxVec3 a, F1uxVec3 b) -> F1uxVec3 {
        return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
    };

    const F1uxVec3 fwd = norm3({
        cam->target.x - cam->pos.x,
        cam->target.y - cam->pos.y,
        cam->target.z - cam->pos.z
    });
    const F1uxVec3 right  = norm3(cross3(fwd, cam->up));
    const F1uxVec3 cam_up = cross3(right, fwd);

    const float fov_rad = (cam->fov > 1.0f ? cam->fov : 60.0f) * (3.14159265358979323846f / 180.0f);
    const float half_h  = std::tan(fov_rad * 0.5f);
    const float half_w  = half_h * (w / h);

    out->origin = cam->pos;
    out->dir = norm3({
        fwd.x + right.x * (ndc_x * half_w) + cam_up.x * (ndc_y * half_h),
        fwd.y + right.y * (ndc_x * half_w) + cam_up.y * (ndc_y * half_h),
        fwd.z + right.z * (ndc_x * half_w) + cam_up.z * (ndc_y * half_h)
    });
}

struct SkinnedMeshImpl {
    Mat4f              bones[kMaxBones];
    ufbx_scene*        scene = nullptr;
    ufbx_skin_deformer* skin = nullptr;
};

static Mat4f ufbx_to_mat4(const ufbx_matrix& m) {
    Mat4f r{};
    r.m[0]  = static_cast<float>(m.m00); r.m[1]  = static_cast<float>(m.m10); r.m[2]  = static_cast<float>(m.m20); r.m[3]  = 0.0f;
    r.m[4]  = static_cast<float>(m.m01); r.m[5]  = static_cast<float>(m.m11); r.m[6]  = static_cast<float>(m.m21); r.m[7]  = 0.0f;
    r.m[8]  = static_cast<float>(m.m02); r.m[9]  = static_cast<float>(m.m12); r.m[10] = static_cast<float>(m.m22); r.m[11] = 0.0f;
    r.m[12] = static_cast<float>(m.m03); r.m[13] = static_cast<float>(m.m13); r.m[14] = static_cast<float>(m.m23); r.m[15] = 1.0f;
    return r;
}

void f1ux_gfx3d_load_skinned_fbx_out(const char* path, F1uxArena* ar, F1uxSkinnedMesh* out) {
    if (!out) return;
    *out = {};
    if (!path || !*path) return;

    ufbx_load_opts opts{};
    if (ar) {
        opts.temp_allocator.allocator.alloc_fn   = ufbx_arena_alloc_fn;
        opts.temp_allocator.allocator.realloc_fn = ufbx_arena_realloc_fn;
        opts.temp_allocator.allocator.free_fn    = ufbx_arena_free_fn;
        opts.temp_allocator.allocator.user       = ar;
    }

    ufbx_error error{};
    ufbx_scene* scene = ufbx_load_file(path, &opts, &error);
    if (!scene) {
        std::fprintf(stderr, "[gfx3d] Error loading skinned FBX '%s': %s\n", path, error.description.data);
        return;
    }

    auto* impl = new SkinnedMeshImpl();
    impl->scene = scene;
    for (int i = 0; i < kMaxBones; ++i) impl->bones[i] = mat4_id();

    std::vector<F1uxVertexSkinned> out_verts;
    std::vector<uint32_t>          out_indices;
    std::vector<uint32_t>          tri_buf(64);

    for (size_t ni = 0; ni < scene->nodes.count; ++ni) {
        ufbx_node* node = scene->nodes.data[ni];
        if (!node->mesh) continue;
        ufbx_mesh* mesh = node->mesh;
        ufbx_skin_deformer* skin = mesh->skin_deformers.count > 0 ? mesh->skin_deformers.data[0] : nullptr;
        if (!impl->skin && skin) impl->skin = skin;

        ufbx_matrix m  = node->geometry_to_world;
        ufbx_matrix nm = ufbx_matrix_for_normals(&m);

        for (size_t fi = 0; fi < mesh->faces.count; ++fi) {
            ufbx_face face = mesh->faces.data[fi];
            size_t max_tris = face.num_indices >= 3 ? (face.num_indices - 2) * 3 : 0;
            if (max_tris == 0) continue;
            if (tri_buf.size() < max_tris) tri_buf.resize(max_tris);

            uint32_t num_tris = ufbx_triangulate_face(tri_buf.data(), tri_buf.size(), mesh, face);
            for (uint32_t ti = 0; ti < num_tris * 3; ++ti) {
                uint32_t idx = tri_buf[ti];
                ufbx_vec3 wp = skin ? ufbx_get_vertex_vec3(&mesh->vertex_position, idx)
                                    : ufbx_transform_position(&m, ufbx_get_vertex_vec3(&mesh->vertex_position, idx));
                ufbx_vec3 wn{0, 1, 0};
                if (mesh->vertex_normal.exists) {
                    wn = skin ? ufbx_get_vertex_vec3(&mesh->vertex_normal, idx)
                              : ufbx_transform_direction(&nm, ufbx_get_vertex_vec3(&mesh->vertex_normal, idx));
                    float nl = static_cast<float>(std::sqrt(wn.x * wn.x + wn.y * wn.y + wn.z * wn.z));
                    if (nl > 1e-6f) { wn.x /= nl; wn.y /= nl; wn.z /= nl; }
                }
                ufbx_vec2 uv{0, 0};
                if (mesh->vertex_uv.exists) {
                    uv = ufbx_get_vertex_vec2(&mesh->vertex_uv, idx);
                }

                F1uxVertexSkinned v{};
                v.pos[0]    = static_cast<float>(wp.x);
                v.pos[1]    = static_cast<float>(wp.y);
                v.pos[2]    = static_cast<float>(wp.z);
                v.normal[0] = static_cast<float>(wn.x);
                v.normal[1] = static_cast<float>(wn.y);
                v.normal[2] = static_cast<float>(wn.z);
                v.uv[0]     = static_cast<float>(uv.x);
                v.uv[1]     = static_cast<float>(uv.y);

                if (skin && idx < mesh->vertex_indices.count) {
                    uint32_t vi = mesh->vertex_indices.data[idx];
                    if (vi < skin->vertices.count) {
                        ufbx_skin_vertex sv = skin->vertices.data[vi];
                        float wsum = 0.0f;
                        uint32_t cnt = sv.num_weights < 4 ? sv.num_weights : 4;
                        for (uint32_t wi = 0; wi < cnt; ++wi) {
                            ufbx_skin_weight sw = skin->weights.data[sv.weight_begin + wi];
                            uint32_t bi = sw.cluster_index < static_cast<uint32_t>(kMaxBones) ? sw.cluster_index : 0;
                            v.joints[wi]  = static_cast<float>(bi);
                            v.weights[wi] = static_cast<float>(sw.weight);
                            wsum += v.weights[wi];
                        }
                        if (wsum > 1e-6f) {
                            for (uint32_t wi = 0; wi < 4; ++wi) v.weights[wi] /= wsum;
                        } else {
                            v.weights[0] = 1.0f;
                        }
                    } else {
                        v.weights[0] = 1.0f;
                    }
                } else {
                    v.weights[0] = 1.0f;
                }

                out_indices.push_back(static_cast<uint32_t>(out_verts.size()));
                out_verts.push_back(v);
            }
        }
    }

    ensure_3d_gpu_init();
    if (sg_isvalid() && !out_verts.empty() && !out_indices.empty()) {
        sg_buffer_desc vbd{};
        vbd.usage.vertex_buffer = true;
        vbd.data.ptr  = out_verts.data();
        vbd.data.size = out_verts.size() * sizeof(F1uxVertexSkinned);
        sg_buffer vb = sg_make_buffer(&vbd);

        sg_buffer_desc ibd{};
        ibd.usage.index_buffer = true;
        ibd.data.ptr  = out_indices.data();
        ibd.data.size = out_indices.size() * sizeof(uint32_t);
        sg_buffer ib = sg_make_buffer(&ibd);

        out->vbo = vb.id;
        out->ebo = ib.id;
        out->index_count = static_cast<int32_t>(out_indices.size());
    }
    out->handle = impl;
}

void f1ux_gfx3d_skinned_mesh_update(F1uxSkinnedMesh* m, int32_t anim_index, float time) {
    if (!m || !m->handle) return;
    auto* impl = static_cast<SkinnedMeshImpl*>(m->handle);
    if (!impl->scene || !impl->skin) return;

    ufbx_anim* anim = nullptr;
    if (anim_index >= 0 && static_cast<size_t>(anim_index) < impl->scene->anim_stacks.count) {
        anim = impl->scene->anim_stacks.data[anim_index]->anim;
    } else if (impl->scene->anim_stacks.count > 0) {
        anim = impl->scene->anim_stacks.data[0]->anim;
    }
    if (!anim) return;

    ufbx_error err{};
    ufbx_scene* eval = ufbx_evaluate_scene(impl->scene, anim, static_cast<double>(time), nullptr, &err);
    if (!eval) return;

    size_t n_bones = impl->skin->clusters.count;
    if (n_bones > static_cast<size_t>(kMaxBones)) n_bones = static_cast<size_t>(kMaxBones);
    for (size_t i = 0; i < n_bones; ++i) {
        ufbx_skin_cluster* cl = impl->skin->clusters.data[i];
        if (!cl->bone_node) continue;
        ufbx_node* eval_node = eval->nodes.data[cl->bone_node->typed_id];
        ufbx_matrix bone_to_world = eval_node->node_to_world;
        ufbx_matrix m_bone = ufbx_matrix_mul(&bone_to_world, &cl->geometry_to_bone);
        impl->bones[i] = ufbx_to_mat4(m_bone);
    }
    ufbx_free_scene(eval);
}

void f1ux_gfx3d_skinned_mesh_destroy(F1uxSkinnedMesh* m) {
    if (!m) return;
    if (m->vbo && sg_isvalid()) sg_destroy_buffer(sg_buffer{m->vbo});
    if (m->ebo && sg_isvalid()) sg_destroy_buffer(sg_buffer{m->ebo});
    if (m->handle) {
        auto* impl = static_cast<SkinnedMeshImpl*>(m->handle);
        if (impl->scene) ufbx_free_scene(impl->scene);
        delete impl;
    }
    *m = {};
}

void f1ux_gfx3d_draw_skinned_mesh_ptr(const F1uxSkinnedMesh* m, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor color) {
    if (!m || m->index_count <= 0) return;
    DrawSkinnedCmd cmd{};
    cmd.mesh      = *m;
    cmd.model     = mat4_trs(pos, rot, scale);
    cmd.color     = color;
    cmd.wireframe = g_3d.wireframe;
    g_3d.skinned_cmds.push_back(cmd);
}

} // extern "C"
