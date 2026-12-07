#include "f1ux_runtime.h"

#include <cmath>

namespace {

inline float clamp_f32(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

inline F1uxVec3 vec3_norm(F1uxVec3 v) {
    const float len_sq = v.x * v.x + v.y * v.y + v.z * v.z;
    if (len_sq < 1e-12f) {
        return {0.0f, 1.0f, 0.0f};
    }
    const float inv = 1.0f / std::sqrt(len_sq);
    return {v.x * inv, v.y * inv, v.z * inv};
}

} // namespace

extern "C" {

F1UX_API bool f1ux_math_check_aabb(const F1uxAABB* a, const F1uxAABB* b) {
    if (!a || !b) return false;
    return (a->min.x <= b->max.x && a->max.x >= b->min.x) &&
           (a->min.y <= b->max.y && a->max.y >= b->min.y) &&
           (a->min.z <= b->max.z && a->max.z >= b->min.z);
}

F1UX_API bool f1ux_math_check_sphere(const F1uxSphere* a, const F1uxSphere* b) {
    if (!a || !b) return false;
    const float dx = a->center.x - b->center.x;
    const float dy = a->center.y - b->center.y;
    const float dz = a->center.z - b->center.z;
    const float r  = a->radius + b->radius;
    return (dx * dx + dy * dy + dz * dz) <= (r * r);
}

F1UX_API bool f1ux_math_check_aabb_sphere(const F1uxAABB* box, const F1uxSphere* s) {
    if (!box || !s) return false;
    const float cx = clamp_f32(s->center.x, box->min.x, box->max.x);
    const float cy = clamp_f32(s->center.y, box->min.y, box->max.y);
    const float cz = clamp_f32(s->center.z, box->min.z, box->max.z);
    const float dx = s->center.x - cx;
    const float dy = s->center.y - cy;
    const float dz = s->center.z - cz;
    return (dx * dx + dy * dy + dz * dz) <= (s->radius * s->radius);
}

F1UX_API void f1ux_math_raycast_aabb_out(const F1uxRay* ray, const F1uxAABB* box, F1uxRayHit* out) {
    if (!out) return;
    *out = {false, 0.0f, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    if (!ray || !box) return;

    const float o[3]    = {ray->origin.x, ray->origin.y, ray->origin.z};
    const float d[3]    = {ray->dir.x, ray->dir.y, ray->dir.z};
    const float bmin[3] = {box->min.x, box->min.y, box->min.z};
    const float bmax[3] = {box->max.x, box->max.y, box->max.z};

    float tmin = -1e30f;
    float tmax =  1e30f;
    int hit_axis = -1;
    float hit_sign = 0.0f;

    for (int i = 0; i < 3; ++i) {
        if (std::fabs(d[i]) < 1e-8f) {
            if (o[i] < bmin[i] || o[i] > bmax[i]) {
                return;
            }
        } else {
            const float inv = 1.0f / d[i];
            float t1 = (bmin[i] - o[i]) * inv;
            float t2 = (bmax[i] - o[i]) * inv;
            float s1 = -1.0f;
            if (t1 > t2) {
                const float tmp = t1;
                t1 = t2;
                t2 = tmp;
                s1 = 1.0f;
            }
            if (t1 > tmin) {
                tmin = t1;
                hit_axis = i;
                hit_sign = s1;
            }
            if (t2 < tmax) {
                tmax = t2;
            }
            if (tmin > tmax) {
                return;
            }
        }
    }

    if (tmax < 0.0f) {
        return;
    }
    const float t = (tmin >= 0.0f) ? tmin : tmax;
    const float dlen = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);

    out->hit      = true;
    out->distance = t * dlen;
    out->point    = {o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t};
    if (hit_axis == 0)      out->normal = {hit_sign, 0.0f, 0.0f};
    else if (hit_axis == 1) out->normal = {0.0f, hit_sign, 0.0f};
    else if (hit_axis == 2) out->normal = {0.0f, 0.0f, hit_sign};
}

F1UX_API void f1ux_math_raycast_sphere_out(const F1uxRay* ray, const F1uxSphere* s, F1uxRayHit* out) {
    if (!out) return;
    *out = {false, 0.0f, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    if (!ray || !s) return;

    const float ox = ray->origin.x - s->center.x;
    const float oy = ray->origin.y - s->center.y;
    const float oz = ray->origin.z - s->center.z;

    const float dx = ray->dir.x;
    const float dy = ray->dir.y;
    const float dz = ray->dir.z;

    const float a = dx * dx + dy * dy + dz * dz;
    if (a < 1e-12f) return;

    const float b = ox * dx + oy * dy + oz * dz;
    const float c = ox * ox + oy * oy + oz * oz - s->radius * s->radius;
    const float disc = b * b - a * c;
    if (disc < 0.0f) return;

    const float sq = std::sqrt(disc);
    float t = (-b - sq) / a;
    if (t < 0.0f) {
        t = (-b + sq) / a;
    }
    if (t < 0.0f) return;

    out->hit      = true;
    out->distance = t * std::sqrt(a);
    out->point    = {
        ray->origin.x + dx * t,
        ray->origin.y + dy * t,
        ray->origin.z + dz * t
    };
    out->normal = vec3_norm({
        out->point.x - s->center.x,
        out->point.y - s->center.y,
        out->point.z - s->center.z
    });
}

static uint64_t g_f1ux_rng_state = 0x9E3779B97F4A7C15ULL;

static uint64_t xorshift64_next(void) {
    uint64_t x = g_f1ux_rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    g_f1ux_rng_state = x;
    return x;
}

F1UX_API void f1ux_math_seed(int64_t s) {
    uint64_t z = static_cast<uint64_t>(s) + 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    g_f1ux_rng_state = (z != 0) ? z : 0x9E3779B97F4A7C15ULL;
}

F1UX_API float f1ux_math_rand_f32(void) {
    return static_cast<float>(xorshift64_next() >> 40) * (1.0f / 16777216.0f);
}

F1UX_API int32_t f1ux_math_rand_i32(int32_t min_val, int32_t max_val) {
    if (max_val <= min_val) return min_val;
    const uint64_t span = static_cast<uint64_t>(static_cast<int64_t>(max_val) - static_cast<int64_t>(min_val)) + 1ULL;
    return static_cast<int32_t>(static_cast<int64_t>(min_val) + static_cast<int64_t>(xorshift64_next() % span));
}

F1UX_API float f1ux_math_rand_range(float min_val, float max_val) {
    return min_val + (max_val - min_val) * f1ux_math_rand_f32();
}

} // extern "C"
