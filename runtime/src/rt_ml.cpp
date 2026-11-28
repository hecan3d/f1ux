#include "f1ux_runtime.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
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
    #include <dlfcn.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    #define F1UX_ARCH_X86 1
    #include <immintrin.h>
    #if defined(_MSC_VER)
        #include <intrin.h>
    #else
        #include <cpuid.h>
    #endif
#else
    #define F1UX_ARCH_X86 0
#endif

#if defined(_MSC_VER)
    #define F1UX_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    #define F1UX_NOINLINE __attribute__((noinline))
#else
    #define F1UX_NOINLINE
#endif

#if F1UX_ARCH_X86 && (defined(__GNUC__) || defined(__clang__))
    #define F1UX_TARGET_AVX2 __attribute__((target("avx2,fma"), noinline))
    #define F1UX_TARGET_SSE2 __attribute__((target("sse2"), noinline))
#else
    #define F1UX_TARGET_AVX2 F1UX_NOINLINE
    #define F1UX_TARGET_SSE2 F1UX_NOINLINE
#endif

namespace {

enum SimdTier : int {
    kSimdUninitialized = 0,
    kSimdScalar        = 1,
    kSimdSse2          = 2,
    kSimdAvx2Fma       = 3
};

std::atomic<int> g_simd_tier{kSimdUninitialized};

#if F1UX_ARCH_X86

void query_cpuid(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    out[0] = static_cast<uint32_t>(regs[0]);
    out[1] = static_cast<uint32_t>(regs[1]);
    out[2] = static_cast<uint32_t>(regs[2]);
    out[3] = static_cast<uint32_t>(regs[3]);
#else
    __cpuid_count(leaf, subleaf, out[0], out[1], out[2], out[3]);
#endif
}

uint64_t read_xcr0() {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0;
    uint32_t edx = 0;
    __asm__ volatile("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#endif
}

int detect_cpu_simd_tier() {
    uint32_t regs[4] = {0, 0, 0, 0};
    query_cpuid(0, 0, regs);
    const uint32_t max_leaf = regs[0];
    if (max_leaf < 1u) {
        return kSimdScalar;
    }

    query_cpuid(1, 0, regs);
    const bool has_sse2    = (regs[3] & (1u << 26)) != 0;
    const bool has_fma     = (regs[2] & (1u << 12)) != 0;
    const bool has_osxsave = (regs[2] & (1u << 27)) != 0;
    const bool has_avx     = (regs[2] & (1u << 28)) != 0;

    if (max_leaf >= 7u && has_osxsave && has_avx && has_fma) {
        const uint64_t xcr0       = read_xcr0();
        const bool os_avx_enabled = (xcr0 & 0x6ull) == 0x6ull;
        if (os_avx_enabled) {
            uint32_t ext[4] = {0, 0, 0, 0};
            query_cpuid(7, 0, ext);
            const bool has_avx2 = (ext[1] & (1u << 5)) != 0;
            if (has_avx2) {
                return kSimdAvx2Fma;
            }
        }
    }

    return has_sse2 ? kSimdSse2 : kSimdScalar;
}

#else

int detect_cpu_simd_tier() {
    return kSimdScalar;
}

#endif

int get_simd_tier() {
    int tier = g_simd_tier.load(std::memory_order_acquire);
    if (tier == kSimdUninitialized) {
        tier = detect_cpu_simd_tier();
        g_simd_tier.store(tier, std::memory_order_release);
    }
    return tier;
}

struct RngState {
    uint64_t s[4];
};

std::mutex g_rng_mutex;
RngState   g_rng_state = {{
    0x243F6A8885A308D3ULL,
    0x13198A2E03707344ULL,
    0xA4093822299F31D0ULL,
    0x082EFA98EC4E6C89ULL
}};

uint64_t splitmix64(uint64_t* state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

inline uint64_t rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

uint64_t next_u64_locked() {
    uint64_t* s = g_rng_state.s;
    const uint64_t result = rotl64(s[1] * 5ULL, 7) * 9ULL;
    const uint64_t t = s[1] << 17;

    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return result;
}

double next_uniform01_locked() {
    const uint64_t r = next_u64_locked() >> 11;
    return (static_cast<double>(r) + 1.0) * (1.0 / 9007199254740992.0);
}

bool compute_layout(int64_t ndim, const int64_t* shape,
                    int64_t out_shape[F1UX_TENSOR_MAX_DIMS],
                    int64_t out_strides[F1UX_TENSOR_MAX_DIMS],
                    int64_t* out_numel) {
    if (!shape || ndim <= 0 || ndim > F1UX_TENSOR_MAX_DIMS) {
        return false;
    }

    int64_t numel = 1;
    for (int64_t i = 0; i < ndim; ++i) {
        if (shape[i] <= 0) {
            return false;
        }
        if (numel > std::numeric_limits<int64_t>::max() / shape[i]) {
            return false;
        }
        out_shape[i] = shape[i];
        numel *= shape[i];
    }
    for (int64_t i = ndim; i < F1UX_TENSOR_MAX_DIMS; ++i) {
        out_shape[i]   = 0;
        out_strides[i] = 0;
    }

    int64_t stride = 1;
    for (int64_t i = ndim - 1; i >= 0; --i) {
        out_strides[i] = stride;
        stride *= out_shape[i];
    }

    if (static_cast<uint64_t>(numel) > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    *out_numel = numel;
    return true;
}

bool is_valid_f32_tensor(const F1uxTensor* t) {
    return t != nullptr && t->data != nullptr && t->dtype == F1UX_DTYPE_F32 &&
           t->ndim > 0 && t->ndim <= F1UX_TENSOR_MAX_DIMS && t->numel > 0;
}

bool shapes_equal(const F1uxTensor* a, const F1uxTensor* b) {
    if (a->ndim != b->ndim || a->numel != b->numel) {
        return false;
    }
    for (int64_t i = 0; i < a->ndim; ++i) {
        if (a->shape[i] != b->shape[i]) {
            return false;
        }
    }
    return true;
}

void matmul_2d_scalar(const float* A, const float* B, float* C,
                      int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));

    constexpr int64_t kBlockM = 64;
    constexpr int64_t kBlockN = 64;
    constexpr int64_t kBlockK = 64;

    for (int64_t i0 = 0; i0 < M; i0 += kBlockM) {
        const int64_t i_max = std::min(i0 + kBlockM, M);
        for (int64_t k0 = 0; k0 < K; k0 += kBlockK) {
            const int64_t k_max = std::min(k0 + kBlockK, K);
            for (int64_t j0 = 0; j0 < N; j0 += kBlockN) {
                const int64_t j_max = std::min(j0 + kBlockN, N);
                for (int64_t i = i0; i < i_max; ++i) {
                    const float* a_row = A + i * K;
                    float*       c_row = C + i * N;
                    for (int64_t k = k0; k < k_max; ++k) {
                        const float  a_ik  = a_row[k];
                        const float* b_row = B + k * N;
                        for (int64_t j = j0; j < j_max; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

void vec_add_scalar(const float* a, const float* b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

void vec_add_scalar_val_scalar(const float* a, float b, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = a[i] + b;
    }
}

void vec_relu_scalar(const float* in, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        const float v = in[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
}

void vec_scale_scalar(const float* in, float scale, float* out, int64_t n) {
    for (int64_t i = 0; i < n; ++i) {
        out[i] = in[i] * scale;
    }
}

float vec_dot_scalar(const float* a, const float* b, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

float vec_sum_scalar(const float* a, int64_t n) {
    double acc = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        acc += static_cast<double>(a[i]);
    }
    return static_cast<float>(acc);
}

float vec_max_scalar(const float* a, int64_t n) {
    float m = a[0];
    for (int64_t i = 1; i < n; ++i) {
        if (a[i] > m) {
            m = a[i];
        }
    }
    return m;
}

#if F1UX_ARCH_X86

F1UX_TARGET_SSE2
float hsum_sse2(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm_add_ps(v, shuf);
    shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm_add_ss(v, shuf);
    return _mm_cvtss_f32(v);
}

F1UX_TARGET_SSE2
float hmax_sse2(__m128 v) {
    __m128 shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(1, 0, 3, 2));
    v = _mm_max_ps(v, shuf);
    shuf = _mm_shuffle_ps(v, v, _MM_SHUFFLE(2, 3, 0, 1));
    v = _mm_max_ss(v, shuf);
    return _mm_cvtss_f32(v);
}

F1UX_TARGET_SSE2
void matmul_2d_sse2(const float* A, const float* B, float* C,
                    int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));

    constexpr int64_t kBlockM = 64;
    constexpr int64_t kBlockN = 64;
    constexpr int64_t kBlockK = 128;

    for (int64_t i0 = 0; i0 < M; i0 += kBlockM) {
        const int64_t i_max = std::min(i0 + kBlockM, M);
        for (int64_t k0 = 0; k0 < K; k0 += kBlockK) {
            const int64_t k_max = std::min(k0 + kBlockK, K);
            for (int64_t j0 = 0; j0 < N; j0 += kBlockN) {
                const int64_t j_max = std::min(j0 + kBlockN, N);

                int64_t i = i0;
                for (; i + 4 <= i_max; i += 4) {
                    const float* a0 = A + (i + 0) * K;
                    const float* a1 = A + (i + 1) * K;
                    const float* a2 = A + (i + 2) * K;
                    const float* a3 = A + (i + 3) * K;
                    float*       c0 = C + (i + 0) * N;
                    float*       c1 = C + (i + 1) * N;
                    float*       c2 = C + (i + 2) * N;
                    float*       c3 = C + (i + 3) * N;

                    int64_t j = j0;
                    for (; j + 8 <= j_max; j += 8) {
                        __m128 acc00 = _mm_loadu_ps(c0 + j);
                        __m128 acc01 = _mm_loadu_ps(c0 + j + 4);
                        __m128 acc10 = _mm_loadu_ps(c1 + j);
                        __m128 acc11 = _mm_loadu_ps(c1 + j + 4);
                        __m128 acc20 = _mm_loadu_ps(c2 + j);
                        __m128 acc21 = _mm_loadu_ps(c2 + j + 4);
                        __m128 acc30 = _mm_loadu_ps(c3 + j);
                        __m128 acc31 = _mm_loadu_ps(c3 + j + 4);

                        for (int64_t k = k0; k < k_max; ++k) {
                            const float* b_ptr = B + k * N + j;
                            const __m128 b0    = _mm_loadu_ps(b_ptr);
                            const __m128 b1    = _mm_loadu_ps(b_ptr + 4);

                            const __m128 av0 = _mm_set1_ps(a0[k]);
                            acc00 = _mm_add_ps(acc00, _mm_mul_ps(av0, b0));
                            acc01 = _mm_add_ps(acc01, _mm_mul_ps(av0, b1));

                            const __m128 av1 = _mm_set1_ps(a1[k]);
                            acc10 = _mm_add_ps(acc10, _mm_mul_ps(av1, b0));
                            acc11 = _mm_add_ps(acc11, _mm_mul_ps(av1, b1));

                            const __m128 av2 = _mm_set1_ps(a2[k]);
                            acc20 = _mm_add_ps(acc20, _mm_mul_ps(av2, b0));
                            acc21 = _mm_add_ps(acc21, _mm_mul_ps(av2, b1));

                            const __m128 av3 = _mm_set1_ps(a3[k]);
                            acc30 = _mm_add_ps(acc30, _mm_mul_ps(av3, b0));
                            acc31 = _mm_add_ps(acc31, _mm_mul_ps(av3, b1));
                        }

                        _mm_storeu_ps(c0 + j,     acc00);
                        _mm_storeu_ps(c0 + j + 4, acc01);
                        _mm_storeu_ps(c1 + j,     acc10);
                        _mm_storeu_ps(c1 + j + 4, acc11);
                        _mm_storeu_ps(c2 + j,     acc20);
                        _mm_storeu_ps(c2 + j + 4, acc21);
                        _mm_storeu_ps(c3 + j,     acc30);
                        _mm_storeu_ps(c3 + j + 4, acc31);
                    }

                    for (; j + 4 <= j_max; j += 4) {
                        __m128 acc0 = _mm_loadu_ps(c0 + j);
                        __m128 acc1 = _mm_loadu_ps(c1 + j);
                        __m128 acc2 = _mm_loadu_ps(c2 + j);
                        __m128 acc3 = _mm_loadu_ps(c3 + j);

                        for (int64_t k = k0; k < k_max; ++k) {
                            const __m128 b0 = _mm_loadu_ps(B + k * N + j);
                            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_set1_ps(a0[k]), b0));
                            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_set1_ps(a1[k]), b0));
                            acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_set1_ps(a2[k]), b0));
                            acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_set1_ps(a3[k]), b0));
                        }

                        _mm_storeu_ps(c0 + j, acc0);
                        _mm_storeu_ps(c1 + j, acc1);
                        _mm_storeu_ps(c2 + j, acc2);
                        _mm_storeu_ps(c3 + j, acc3);
                    }

                    for (; j < j_max; ++j) {
                        float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                        for (int64_t k = k0; k < k_max; ++k) {
                            const float bk = B[k * N + j];
                            s0 += a0[k] * bk;
                            s1 += a1[k] * bk;
                            s2 += a2[k] * bk;
                            s3 += a3[k] * bk;
                        }
                        c0[j] = s0;
                        c1[j] = s1;
                        c2[j] = s2;
                        c3[j] = s3;
                    }
                }

                for (; i < i_max; ++i) {
                    const float* a_row = A + i * K;
                    float*       c_row = C + i * N;

                    int64_t j = j0;
                    for (; j + 4 <= j_max; j += 4) {
                        __m128 acc = _mm_loadu_ps(c_row + j);
                        for (int64_t k = k0; k < k_max; ++k) {
                            const __m128 b0 = _mm_loadu_ps(B + k * N + j);
                            acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(a_row[k]), b0));
                        }
                        _mm_storeu_ps(c_row + j, acc);
                    }
                    for (; j < j_max; ++j) {
                        float sum = c_row[j];
                        for (int64_t k = k0; k < k_max; ++k) {
                            sum += a_row[k] * B[k * N + j];
                        }
                        c_row[j] = sum;
                    }
                }
            }
        }
    }
}

F1UX_TARGET_SSE2
void vec_add_sse2(const float* a, const float* b, float* out, int64_t n) {
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 va = _mm_loadu_ps(a + i);
        const __m128 vb = _mm_loadu_ps(b + i);
        _mm_storeu_ps(out + i, _mm_add_ps(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
}

F1UX_TARGET_SSE2
void vec_add_scalar_val_sse2(const float* a, float b, float* out, int64_t n) {
    const __m128 vb = _mm_set1_ps(b);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm_storeu_ps(out + i, _mm_add_ps(_mm_loadu_ps(a + i), vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b;
    }
}

F1UX_TARGET_SSE2
void vec_relu_sse2(const float* in, float* out, int64_t n) {
    const __m128 zero = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128 v = _mm_loadu_ps(in + i);
        _mm_storeu_ps(out + i, _mm_max_ps(v, zero));
    }
    for (; i < n; ++i) {
        const float v = in[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
}

F1UX_TARGET_SSE2
void vec_scale_sse2(const float* in, float scale, float* out, int64_t n) {
    const __m128 vs = _mm_set1_ps(scale);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        _mm_storeu_ps(out + i, _mm_mul_ps(_mm_loadu_ps(in + i), vs));
    }
    for (; i < n; ++i) {
        out[i] = in[i] * scale;
    }
}

F1UX_TARGET_SSE2
float vec_dot_sse2(const float* a, const float* b, int64_t n) {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i),     _mm_loadu_ps(b + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4)));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
    }
    float total = hsum_sse2(_mm_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    return total;
}

F1UX_TARGET_SSE2
float vec_sum_sse2(const float* a, int64_t n) {
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_loadu_ps(a + i));
        acc1 = _mm_add_ps(acc1, _mm_loadu_ps(a + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = _mm_add_ps(acc0, _mm_loadu_ps(a + i));
    }
    float total = hsum_sse2(_mm_add_ps(acc0, acc1));
    for (; i < n; ++i) {
        total += a[i];
    }
    return total;
}

F1UX_TARGET_SSE2
float vec_max_sse2(const float* a, int64_t n) {
    if (n < 4) {
        return vec_max_scalar(a, n);
    }
    __m128 vmax = _mm_loadu_ps(a);
    int64_t i = 4;
    for (; i + 4 <= n; i += 4) {
        vmax = _mm_max_ps(vmax, _mm_loadu_ps(a + i));
    }
    float m = hmax_sse2(vmax);
    for (; i < n; ++i) {
        if (a[i] > m) {
            m = a[i];
        }
    }
    return m;
}

F1UX_TARGET_AVX2
float hsum_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum4     = _mm_add_ps(lo, hi);
    __m128 shuf     = _mm_shuffle_ps(sum4, sum4, _MM_SHUFFLE(1, 0, 3, 2));
    sum4            = _mm_add_ps(sum4, shuf);
    shuf            = _mm_shuffle_ps(sum4, sum4, _MM_SHUFFLE(2, 3, 0, 1));
    sum4            = _mm_add_ss(sum4, shuf);
    return _mm_cvtss_f32(sum4);
}

F1UX_TARGET_AVX2
float hmax_avx2(__m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 max4     = _mm_max_ps(lo, hi);
    __m128 shuf     = _mm_shuffle_ps(max4, max4, _MM_SHUFFLE(1, 0, 3, 2));
    max4            = _mm_max_ps(max4, shuf);
    shuf            = _mm_shuffle_ps(max4, max4, _MM_SHUFFLE(2, 3, 0, 1));
    max4            = _mm_max_ss(max4, shuf);
    return _mm_cvtss_f32(max4);
}

F1UX_TARGET_AVX2
void matmul_2d_avx2(const float* A, const float* B, float* C,
                    int64_t M, int64_t K, int64_t N) {
    std::memset(C, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float));

    constexpr int64_t kBlockM = 64;
    constexpr int64_t kBlockN = 64;
    constexpr int64_t kBlockK = 128;

    for (int64_t i0 = 0; i0 < M; i0 += kBlockM) {
        const int64_t i_max = std::min(i0 + kBlockM, M);
        for (int64_t k0 = 0; k0 < K; k0 += kBlockK) {
            const int64_t k_max = std::min(k0 + kBlockK, K);
            for (int64_t j0 = 0; j0 < N; j0 += kBlockN) {
                const int64_t j_max = std::min(j0 + kBlockN, N);

                int64_t i = i0;
                for (; i + 4 <= i_max; i += 4) {
                    const float* a0 = A + (i + 0) * K;
                    const float* a1 = A + (i + 1) * K;
                    const float* a2 = A + (i + 2) * K;
                    const float* a3 = A + (i + 3) * K;
                    float*       c0 = C + (i + 0) * N;
                    float*       c1 = C + (i + 1) * N;
                    float*       c2 = C + (i + 2) * N;
                    float*       c3 = C + (i + 3) * N;

                    int64_t j = j0;
                    for (; j + 16 <= j_max; j += 16) {
                        __m256 acc00 = _mm256_loadu_ps(c0 + j);
                        __m256 acc01 = _mm256_loadu_ps(c0 + j + 8);
                        __m256 acc10 = _mm256_loadu_ps(c1 + j);
                        __m256 acc11 = _mm256_loadu_ps(c1 + j + 8);
                        __m256 acc20 = _mm256_loadu_ps(c2 + j);
                        __m256 acc21 = _mm256_loadu_ps(c2 + j + 8);
                        __m256 acc30 = _mm256_loadu_ps(c3 + j);
                        __m256 acc31 = _mm256_loadu_ps(c3 + j + 8);

                        for (int64_t k = k0; k < k_max; ++k) {
                            const float* b_ptr = B + k * N + j;
                            const __m256 b0    = _mm256_loadu_ps(b_ptr);
                            const __m256 b1    = _mm256_loadu_ps(b_ptr + 8);

                            const __m256 av0 = _mm256_set1_ps(a0[k]);
                            acc00 = _mm256_fmadd_ps(av0, b0, acc00);
                            acc01 = _mm256_fmadd_ps(av0, b1, acc01);

                            const __m256 av1 = _mm256_set1_ps(a1[k]);
                            acc10 = _mm256_fmadd_ps(av1, b0, acc10);
                            acc11 = _mm256_fmadd_ps(av1, b1, acc11);

                            const __m256 av2 = _mm256_set1_ps(a2[k]);
                            acc20 = _mm256_fmadd_ps(av2, b0, acc20);
                            acc21 = _mm256_fmadd_ps(av2, b1, acc21);

                            const __m256 av3 = _mm256_set1_ps(a3[k]);
                            acc30 = _mm256_fmadd_ps(av3, b0, acc30);
                            acc31 = _mm256_fmadd_ps(av3, b1, acc31);
                        }

                        _mm256_storeu_ps(c0 + j,     acc00);
                        _mm256_storeu_ps(c0 + j + 8, acc01);
                        _mm256_storeu_ps(c1 + j,     acc10);
                        _mm256_storeu_ps(c1 + j + 8, acc11);
                        _mm256_storeu_ps(c2 + j,     acc20);
                        _mm256_storeu_ps(c2 + j + 8, acc21);
                        _mm256_storeu_ps(c3 + j,     acc30);
                        _mm256_storeu_ps(c3 + j + 8, acc31);
                    }

                    for (; j + 8 <= j_max; j += 8) {
                        __m256 acc0 = _mm256_loadu_ps(c0 + j);
                        __m256 acc1 = _mm256_loadu_ps(c1 + j);
                        __m256 acc2 = _mm256_loadu_ps(c2 + j);
                        __m256 acc3 = _mm256_loadu_ps(c3 + j);

                        for (int64_t k = k0; k < k_max; ++k) {
                            const __m256 b0 = _mm256_loadu_ps(B + k * N + j);
                            acc0 = _mm256_fmadd_ps(_mm256_set1_ps(a0[k]), b0, acc0);
                            acc1 = _mm256_fmadd_ps(_mm256_set1_ps(a1[k]), b0, acc1);
                            acc2 = _mm256_fmadd_ps(_mm256_set1_ps(a2[k]), b0, acc2);
                            acc3 = _mm256_fmadd_ps(_mm256_set1_ps(a3[k]), b0, acc3);
                        }

                        _mm256_storeu_ps(c0 + j, acc0);
                        _mm256_storeu_ps(c1 + j, acc1);
                        _mm256_storeu_ps(c2 + j, acc2);
                        _mm256_storeu_ps(c3 + j, acc3);
                    }

                    for (; j < j_max; ++j) {
                        float s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
                        for (int64_t k = k0; k < k_max; ++k) {
                            const float bk = B[k * N + j];
                            s0 += a0[k] * bk;
                            s1 += a1[k] * bk;
                            s2 += a2[k] * bk;
                            s3 += a3[k] * bk;
                        }
                        c0[j] = s0;
                        c1[j] = s1;
                        c2[j] = s2;
                        c3[j] = s3;
                    }
                }

                for (; i < i_max; ++i) {
                    const float* a_row = A + i * K;
                    float*       c_row = C + i * N;

                    int64_t j = j0;
                    for (; j + 8 <= j_max; j += 8) {
                        __m256 acc = _mm256_loadu_ps(c_row + j);
                        for (int64_t k = k0; k < k_max; ++k) {
                            const __m256 b0 = _mm256_loadu_ps(B + k * N + j);
                            acc = _mm256_fmadd_ps(_mm256_set1_ps(a_row[k]), b0, acc);
                        }
                        _mm256_storeu_ps(c_row + j, acc);
                    }
                    for (; j < j_max; ++j) {
                        float sum = c_row[j];
                        for (int64_t k = k0; k < k_max; ++k) {
                            sum += a_row[k] * B[k * N + j];
                        }
                        c_row[j] = sum;
                    }
                }
            }
        }
    }

    _mm256_zeroupper();
}

F1UX_TARGET_AVX2
void vec_add_avx2(const float* a, const float* b, float* out, int64_t n) {
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 va = _mm256_loadu_ps(a + i);
        const __m256 vb = _mm256_loadu_ps(b + i);
        _mm256_storeu_ps(out + i, _mm256_add_ps(va, vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b[i];
    }
    _mm256_zeroupper();
}

F1UX_TARGET_AVX2
void vec_add_scalar_val_avx2(const float* a, float b, float* out, int64_t n) {
    const __m256 vb = _mm256_set1_ps(b);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_add_ps(_mm256_loadu_ps(a + i), vb));
    }
    for (; i < n; ++i) {
        out[i] = a[i] + b;
    }
    _mm256_zeroupper();
}

F1UX_TARGET_AVX2
void vec_relu_avx2(const float* in, float* out, int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(in + i);
        _mm256_storeu_ps(out + i, _mm256_max_ps(v, zero));
    }
    for (; i < n; ++i) {
        const float v = in[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
    _mm256_zeroupper();
}

F1UX_TARGET_AVX2
void vec_scale_avx2(const float* in, float scale, float* out, int64_t n) {
    const __m256 vs = _mm256_set1_ps(scale);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(in + i), vs));
    }
    for (; i < n; ++i) {
        out[i] = in[i] * scale;
    }
    _mm256_zeroupper();
}

F1UX_TARGET_AVX2
float vec_dot_avx2(const float* a, const float* b, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  acc1);
        acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), acc2);
        acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), acc3);
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }

    const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float total = hsum_avx2(sum);
    for (; i < n; ++i) {
        total += a[i] * b[i];
    }
    _mm256_zeroupper();
    return total;
}

F1UX_TARGET_AVX2
float vec_sum_avx2(const float* a, int64_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    int64_t i = 0;
    for (; i + 32 <= n; i += 32) {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
        acc1 = _mm256_add_ps(acc1, _mm256_loadu_ps(a + i + 8));
        acc2 = _mm256_add_ps(acc2, _mm256_loadu_ps(a + i + 16));
        acc3 = _mm256_add_ps(acc3, _mm256_loadu_ps(a + i + 24));
    }
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_add_ps(acc0, _mm256_loadu_ps(a + i));
    }

    const __m256 sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    float total = hsum_avx2(sum);
    for (; i < n; ++i) {
        total += a[i];
    }
    _mm256_zeroupper();
    return total;
}

F1UX_TARGET_AVX2
float vec_max_avx2(const float* a, int64_t n) {
    if (n < 8) {
        return vec_max_sse2(a, n);
    }
    __m256 vmax = _mm256_loadu_ps(a);
    int64_t i = 8;
    for (; i + 8 <= n; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(a + i));
    }
    float m = hmax_avx2(vmax);
    for (; i < n; ++i) {
        if (a[i] > m) {
            m = a[i];
        }
    }
    _mm256_zeroupper();
    return m;
}

#endif

void dispatch_matmul_2d(const float* A, const float* B, float* C,
                        int64_t M, int64_t K, int64_t N);

/* ============================================================================
 * GPU Backend: Dynamic CUDA (nvcuda + cuBLAS) & ROCm (amdhip64 + rocBLAS)
 * ============================================================================ */

using DynLib = void*;

DynLib dyn_open(const char* name) {
#if defined(_WIN32)
    return static_cast<DynLib>(LoadLibraryA(name));
#else
    return dlopen(name, RTLD_LAZY | RTLD_LOCAL);
#endif
}

void* dyn_sym(DynLib lib, const char* name) {
    if (!lib) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

std::atomic<int> g_active_device{F1UX_DEVICE_CPU};
std::mutex g_gpu_mutex;

/* --- CUDA Driver + cuBLAS + NVRTC (Quantized VRAM Cache) --- */
struct CudaCachedWeight {
    uint64_t d_ptr  = 0;
    size_t   bytes  = 0;
    int      kind   = 0; /* 0 = raw quant (Q8_0/Q4_K/Q6_K), 1 = FP16 */
};

static const char* kF1uxCudaQuantSrc = R"CUDA(
__device__ __forceinline__ float f1ux_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    unsigned int bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            unsigned int m = mant;
            int e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (((unsigned int)e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

extern "C" __global__ void f1ux_q8_0_matmul(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N, int nb)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    int m = blockIdx.y;
    int n = warp_id;
    if (m >= M || n >= N) return;

    const float* a_row = A + (long long)m * K;
    const unsigned char* b_row = B + (long long)n * nb * 34;

    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = b_row + b * 34;
        unsigned short d_bits = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        float d = f1ux_f16_to_f32(d_bits);
        signed char q = (signed char)blk[2 + lane];
        sum += d * a_row[b * 32 + lane] * (float)q;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) C[(long long)m * N + n] = sum;
}

extern "C" __global__ void f1ux_q4_k_matmul(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N, int nb)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    int m = blockIdx.y;
    int n = warp_id;
    if (m >= M || n >= N) return;

    const float* a_row = A + (long long)m * K;
    const unsigned char* b_row = B + (long long)n * nb * 144;

    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = b_row + b * 144;
        unsigned short d_bits    = (unsigned short)blk[0] | ((unsigned short)blk[1] << 8);
        unsigned short dmin_bits = (unsigned short)blk[2] | ((unsigned short)blk[3] << 8);
        float d    = f1ux_f16_to_f32(d_bits);
        float dmin = f1ux_f16_to_f32(dmin_bits);
        const unsigned char* scales = blk + 4;
        const unsigned char* qs     = blk + 16;
        const float* ap = a_row + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            unsigned char sc1, m1, sc2, m2;
            if (is < 4) {
                sc1 = scales[is] & 63;     m1 = scales[is + 4] & 63;
                sc2 = scales[is + 1] & 63; m2 = scales[is + 5] & 63;
            } else {
                sc1 = (scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4);
                m1  = (scales[is + 4] >> 4)   | ((scales[is] >> 6) << 4);
                sc2 = (scales[is + 5] & 0x0F) | ((scales[is - 3] >> 6) << 4);
                m2  = (scales[is + 5] >> 4)   | ((scales[is + 1] >> 6) << 4);
            }
            float d1  = d * (float)sc1;
            float dm1 = dmin * (float)m1;
            float d2  = d * (float)sc2;
            float dm2 = dmin * (float)m2;
            unsigned char qb = qs[(j >> 1) + lane];
            float av1 = ap[j + lane];
            float av2 = ap[j + lane + 32];
            sum += av1 * (d1 * (float)(qb & 0x0F) - dm1)
                 + av2 * (d2 * (float)(qb >> 4)   - dm2);
            is += 2;
        }
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) C[(long long)m * N + n] = sum;
}

extern "C" __global__ void f1ux_q6_k_matmul(
    const float* __restrict__ A,
    const unsigned char* __restrict__ B,
    float* __restrict__ C,
    int M, int K, int N, int nb)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane    = threadIdx.x & 31;
    int m = blockIdx.y;
    int n = warp_id;
    if (m >= M || n >= N) return;

    const float* a_row = A + (long long)m * K;
    const unsigned char* b_row = B + (long long)n * nb * 210;

    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = b_row + b * 210;
        const unsigned char* ql  = blk;
        const unsigned char* qh  = blk + 128;
        const signed char*   sc  = (const signed char*)(blk + 192);
        unsigned short d_bits = (unsigned short)blk[208] | ((unsigned short)blk[209] << 8);
        float d = f1ux_f16_to_f32(d_bits);
        const float* ap = a_row + b * 256;

        float bsum = 0.0f;
        int is = lane >> 4;
        for (int h = 0; h < 256; h += 128) {
            const float* ap_h = ap + h;
            unsigned char ql0 = ql[lane];
            unsigned char ql3 = ql[lane + 32];
            unsigned char qh0 = qh[lane];
            int q1 = (int)((ql0 & 0xF) | (((qh0 >> 0) & 3) << 4)) - 32;
            int q2 = (int)((ql3 & 0xF) | (((qh0 >> 2) & 3) << 4)) - 32;
            int q3 = (int)((ql0 >> 4)  | (((qh0 >> 4) & 3) << 4)) - 32;
            int q4 = (int)((ql3 >> 4)  | (((qh0 >> 6) & 3) << 4)) - 32;
            bsum += ap_h[lane + 0]  * (float)sc[is + 0] * (float)q1
                  + ap_h[lane + 32] * (float)sc[is + 2] * (float)q2
                  + ap_h[lane + 64] * (float)sc[is + 4] * (float)q3
                  + ap_h[lane + 96] * (float)sc[is + 6] * (float)q4;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) C[(long long)m * N + n] = sum;
}
)CUDA";

static inline uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        return static_cast<uint16_t>(sign | (mant >> (14 - exp)));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

struct CudaBackend {
    bool initialized    = false;
    bool available      = false;
    bool quant_ready    = false;
    DynLib cuda_lib     = nullptr;
    DynLib blas_lib     = nullptr;
    DynLib nvrtc_lib    = nullptr;
    void*  ctx          = nullptr;
    void*  cublas_h     = nullptr;
    void*  cu_mod       = nullptr;
    void*  fn_q8_0      = nullptr;
    void*  fn_q4_k      = nullptr;
    void*  fn_q6_k      = nullptr;

    uint64_t d_scratch_a     = 0;
    size_t   d_scratch_a_cap = 0;
    uint64_t d_scratch_c     = 0;
    size_t   d_scratch_c_cap = 0;
    std::unordered_map<const void*, CudaCachedWeight> weight_cache;

    int (*cuInit)(unsigned int) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuCtxCreate_v2)(void**, unsigned int, int) = nullptr;
    int (*cuCtxSynchronize)(void) = nullptr;
    int (*cuMemAlloc_v2)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree_v2)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD_v2)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH_v2)(void*, uint64_t, size_t) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned int, unsigned int, unsigned int,
                          unsigned int, unsigned int, unsigned int,
                          unsigned int, void*, void**, void**) = nullptr;

    int (*cublasCreate_v2)(void**) = nullptr;
    int (*cublasSgemm_v2)(void*, int, int, int, int, int,
                          const float*, const float*, int,
                          const float*, int, const float*, float*, int) = nullptr;
    int (*cublasGemmEx)(void*, int, int, int, int, int,
                        const void*, const void*, int, int,
                        const void*, int, int,
                        const void*, void*, int, int, int, int) = nullptr;

    void init_quant_kernels() {
        if (quant_ready) return;
        cuModuleLoadData    = reinterpret_cast<decltype(cuModuleLoadData)>(dyn_sym(cuda_lib, "cuModuleLoadData"));
        cuModuleGetFunction = reinterpret_cast<decltype(cuModuleGetFunction)>(dyn_sym(cuda_lib, "cuModuleGetFunction"));
        cuLaunchKernel      = reinterpret_cast<decltype(cuLaunchKernel)>(dyn_sym(cuda_lib, "cuLaunchKernel"));
        cuCtxSynchronize    = reinterpret_cast<decltype(cuCtxSynchronize)>(dyn_sym(cuda_lib, "cuCtxSynchronize"));
        if (!cuModuleLoadData || !cuModuleGetFunction || !cuLaunchKernel || !cuCtxSynchronize) return;

#if defined(_WIN32)
        const char* nvrtc_names[] = {
            "nvrtc64_120_0.dll", "nvrtc64_121_0.dll", "nvrtc64_122_0.dll",
            "nvrtc64_123_0.dll", "nvrtc64_124_0.dll", "nvrtc64_125_0.dll",
            "nvrtc64_126_0.dll", "nvrtc64_112_0.dll", "nvrtc64_110_0.dll"
        };
#else
        const char* nvrtc_names[] = {"libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"};
#endif
        for (const char* nm : nvrtc_names) {
            nvrtc_lib = dyn_open(nm);
            if (nvrtc_lib) break;
        }
        if (!nvrtc_lib) return;

        using fn_create  = int (*)(void**, const char*, const char*, int, const char**, const char**);
        using fn_compile = int (*)(void*, int, const char* const*);
        using fn_ptx_sz  = int (*)(void*, size_t*);
        using fn_ptx     = int (*)(void*, char*);
        using fn_destroy = int (*)(void**);

        auto nvrtcCreateProgram  = reinterpret_cast<fn_create>(dyn_sym(nvrtc_lib, "nvrtcCreateProgram"));
        auto nvrtcCompileProgram = reinterpret_cast<fn_compile>(dyn_sym(nvrtc_lib, "nvrtcCompileProgram"));
        auto nvrtcGetPTXSize     = reinterpret_cast<fn_ptx_sz>(dyn_sym(nvrtc_lib, "nvrtcGetPTXSize"));
        auto nvrtcGetPTX         = reinterpret_cast<fn_ptx>(dyn_sym(nvrtc_lib, "nvrtcGetPTX"));
        auto nvrtcDestroyProgram = reinterpret_cast<fn_destroy>(dyn_sym(nvrtc_lib, "nvrtcDestroyProgram"));
        if (!nvrtcCreateProgram || !nvrtcCompileProgram || !nvrtcGetPTXSize || !nvrtcGetPTX || !nvrtcDestroyProgram) return;

        void* prog = nullptr;
        if (nvrtcCreateProgram(&prog, kF1uxCudaQuantSrc, "f1ux_quant.cu", 0, nullptr, nullptr) != 0) return;
        if (nvrtcCompileProgram(prog, 0, nullptr) != 0) {
            nvrtcDestroyProgram(&prog);
            return;
        }
        size_t ptx_sz = 0;
        if (nvrtcGetPTXSize(prog, &ptx_sz) != 0 || ptx_sz == 0) {
            nvrtcDestroyProgram(&prog);
            return;
        }
        std::string ptx(ptx_sz, '\0');
        nvrtcGetPTX(prog, &ptx[0]);
        nvrtcDestroyProgram(&prog);

        if (cuModuleLoadData(&cu_mod, ptx.c_str()) != 0) return;
        if (cuModuleGetFunction(&fn_q8_0, cu_mod, "f1ux_q8_0_matmul") != 0) return;
        if (cuModuleGetFunction(&fn_q4_k, cu_mod, "f1ux_q4_k_matmul") != 0) return;
        if (cuModuleGetFunction(&fn_q6_k, cu_mod, "f1ux_q6_k_matmul") != 0) return;
        quant_ready = true;
    }

    void init_once() {
        if (initialized) return;
        initialized = true;
#if defined(_WIN32)
        cuda_lib = dyn_open("nvcuda.dll");
        const char* blas_names[] = {"cublas64_12.dll", "cublas64_11.dll", "cublas64_10.dll"};
#elif defined(__APPLE__)
        cuda_lib = nullptr;
        const char* blas_names[] = {nullptr};
#else
        cuda_lib = dyn_open("libcuda.so.1");
        if (!cuda_lib) cuda_lib = dyn_open("libcuda.so");
        const char* blas_names[] = {"libcublas.so.12", "libcublas.so.11", "libcublas.so"};
#endif
        if (!cuda_lib) return;
        for (const char* bn : blas_names) {
            if (!bn) continue;
            blas_lib = dyn_open(bn);
            if (blas_lib) break;
        }
        if (!blas_lib) return;

        cuInit           = reinterpret_cast<decltype(cuInit)>(dyn_sym(cuda_lib, "cuInit"));
        cuDeviceGetCount = reinterpret_cast<decltype(cuDeviceGetCount)>(dyn_sym(cuda_lib, "cuDeviceGetCount"));
        cuDeviceGet      = reinterpret_cast<decltype(cuDeviceGet)>(dyn_sym(cuda_lib, "cuDeviceGet"));
        cuCtxCreate_v2   = reinterpret_cast<decltype(cuCtxCreate_v2)>(dyn_sym(cuda_lib, "cuCtxCreate_v2"));
        cuMemAlloc_v2    = reinterpret_cast<decltype(cuMemAlloc_v2)>(dyn_sym(cuda_lib, "cuMemAlloc_v2"));
        cuMemFree_v2     = reinterpret_cast<decltype(cuMemFree_v2)>(dyn_sym(cuda_lib, "cuMemFree_v2"));
        cuMemcpyHtoD_v2  = reinterpret_cast<decltype(cuMemcpyHtoD_v2)>(dyn_sym(cuda_lib, "cuMemcpyHtoD_v2"));
        cuMemcpyDtoH_v2  = reinterpret_cast<decltype(cuMemcpyDtoH_v2)>(dyn_sym(cuda_lib, "cuMemcpyDtoH_v2"));
        cublasCreate_v2  = reinterpret_cast<decltype(cublasCreate_v2)>(dyn_sym(blas_lib, "cublasCreate_v2"));
        cublasSgemm_v2   = reinterpret_cast<decltype(cublasSgemm_v2)>(dyn_sym(blas_lib, "cublasSgemm_v2"));
        cublasGemmEx     = reinterpret_cast<decltype(cublasGemmEx)>(dyn_sym(blas_lib, "cublasGemmEx"));

        if (!cuInit || !cuDeviceGetCount || !cuDeviceGet || !cuCtxCreate_v2 ||
            !cuMemAlloc_v2 || !cuMemFree_v2 || !cuMemcpyHtoD_v2 || !cuMemcpyDtoH_v2 ||
            !cublasCreate_v2 || !cublasSgemm_v2) {
            return;
        }
        if (cuInit(0) != 0) return;
        int count = 0;
        if (cuDeviceGetCount(&count) != 0 || count <= 0) return;
        int dev = 0;
        if (cuDeviceGet(&dev, 0) != 0) return;
        if (cuCtxCreate_v2(&ctx, 0, dev) != 0) return;
        if (cublasCreate_v2(&cublas_h) != 0) return;
        available = true;
        init_quant_kernels();
    }

    bool ensure_scratch(size_t szA, size_t szC) {
        if (szA > d_scratch_a_cap) {
            if (d_scratch_a) cuMemFree_v2(d_scratch_a);
            d_scratch_a = 0;
            d_scratch_a_cap = 0;
            if (cuMemAlloc_v2(&d_scratch_a, szA) != 0) return false;
            d_scratch_a_cap = szA;
        }
        if (szC > d_scratch_c_cap) {
            if (d_scratch_c) cuMemFree_v2(d_scratch_c);
            d_scratch_c = 0;
            d_scratch_c_cap = 0;
            if (cuMemAlloc_v2(&d_scratch_c, szC) != 0) return false;
            d_scratch_c_cap = szC;
        }
        return true;
    }

    uint64_t get_or_upload_raw(const void* b_data, size_t b_bytes) {
        auto it = weight_cache.find(b_data);
        if (it != weight_cache.end() && it->second.bytes == b_bytes && it->second.kind == 0) {
            return it->second.d_ptr;
        }
        uint64_t d_ptr = 0;
        if (cuMemAlloc_v2(&d_ptr, b_bytes) != 0) return 0;
        if (cuMemcpyHtoD_v2(d_ptr, b_data, b_bytes) != 0) {
            cuMemFree_v2(d_ptr);
            return 0;
        }
        weight_cache[b_data] = {d_ptr, b_bytes, 0};
        return d_ptr;
    }

    bool matmul_quant(int quant_type, const float* A, const void* b_data, size_t b_bytes,
                      float* C, int64_t M, int64_t K, int64_t N, int64_t nb) {
        std::lock_guard<std::mutex> lk(g_gpu_mutex);
        init_once();
        if (!available) return false;

        const size_t szA = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        const size_t szC = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);

        /* Path A: Direct compressed Q8_0 / Q4_K / Q6_K kernel in VRAM (fits 3B in 1.98 GB) */
        if (quant_ready) {
            void* kfn = (quant_type == 0) ? fn_q8_0 : ((quant_type == 1) ? fn_q4_k : fn_q6_k);
            const uint64_t dB = get_or_upload_raw(b_data, b_bytes);
            if (kfn && dB && ensure_scratch(szA, szC)) {
                if (cuMemcpyHtoD_v2(d_scratch_a, A, szA) == 0) {
                    int m_i = static_cast<int>(M), k_i = static_cast<int>(K),
                        n_i = static_cast<int>(N), nb_i = static_cast<int>(nb);
                    uint64_t dA = d_scratch_a, dB_arg = dB, dC = d_scratch_c;
                    void* params[] = {&dA, &dB_arg, &dC, &m_i, &k_i, &n_i, &nb_i};
                    const unsigned int warps_per_block = 4;
                    const unsigned int block_x = warps_per_block * 32;
                    const unsigned int grid_x  = static_cast<unsigned int>((N + warps_per_block - 1) / warps_per_block);
                    const unsigned int grid_y  = static_cast<unsigned int>(M);
                    if (cuLaunchKernel(kfn, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, params, nullptr) == 0 &&
                        cuCtxSynchronize() == 0 &&
                        cuMemcpyDtoH_v2(C, d_scratch_c, szC) == 0) {
                        return true;
                    }
                }
            }
        }

        /* Path B: Fallback to cached FP16 weights + cublasGemmEx (for <=1.5B when NVRTC unavailable) */
        if (cublasGemmEx) {
            auto it = weight_cache.find(b_data);
            uint64_t dB16 = 0;
            const size_t f16_bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(uint16_t);
            if (it != weight_cache.end() && it->second.bytes == f16_bytes && it->second.kind == 1) {
                dB16 = it->second.d_ptr;
            } else {
                F1uxTensor* b_f32 = (quant_type == 0)
                    ? f1ux_dequant_q8_0(b_data, static_cast<int64_t>(b_bytes), N, K)
                    : ((quant_type == 1)
                        ? f1ux_dequant_q4_k(b_data, static_cast<int64_t>(b_bytes), N, K)
                        : f1ux_dequant_q6_k(b_data, static_cast<int64_t>(b_bytes), N, K));
                if (b_f32) {
                    std::vector<uint16_t> h16(static_cast<size_t>(N) * static_cast<size_t>(K));
                    for (size_t i = 0; i < h16.size(); ++i) h16[i] = f32_to_f16_bits(b_f32->data[i]);
                    f1ux_tensor_destroy(b_f32);
                    if (cuMemAlloc_v2(&dB16, f16_bytes) == 0) {
                        if (cuMemcpyHtoD_v2(dB16, h16.data(), f16_bytes) == 0) {
                            weight_cache[b_data] = {dB16, f16_bytes, 1};
                        } else {
                            cuMemFree_v2(dB16);
                            dB16 = 0;
                        }
                    }
                }
            }
            const size_t a16_bytes = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(uint16_t);
            if (dB16 && ensure_scratch(a16_bytes, szC)) {
                std::vector<uint16_t> a16(static_cast<size_t>(M) * static_cast<size_t>(K));
                for (size_t i = 0; i < a16.size(); ++i) a16[i] = f32_to_f16_bits(A[i]);
                if (cuMemcpyHtoD_v2(d_scratch_a, a16.data(), a16_bytes) == 0) {
                    const float alpha = 1.0f, beta = 0.0f;
                    /* Row-major A[M,K] * B[N,K]^T -> Column-major B16^T[N,K]^T * A16[K,M] = C[N,M] */
                    /* CUDA_R_16F = 2, CUDA_R_32F = 0, CUBLAS_OP_T = 1, CUBLAS_OP_N = 0, CUBLAS_COMPUTE_32F = 68 */
                    if (cublasGemmEx(cublas_h, 1, 0,
                                     static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                                     &alpha,
                                     reinterpret_cast<const void*>(dB16), 2, static_cast<int>(K),
                                     reinterpret_cast<const void*>(d_scratch_a), 2, static_cast<int>(K),
                                     &beta,
                                     reinterpret_cast<void*>(d_scratch_c), 0, static_cast<int>(N),
                                     68, -1) == 0 &&
                        cuMemcpyDtoH_v2(C, d_scratch_c, szC) == 0) {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    bool matmul_2d(const float* A, const float* B, float* C, int64_t M, int64_t K, int64_t N) {
        std::lock_guard<std::mutex> lk(g_gpu_mutex);
        init_once();
        if (!available) return false;
        const size_t szA = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        const size_t szB = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);
        const size_t szC = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        uint64_t dB = 0;
        if (!ensure_scratch(szA, szC)) return false;
        if (cuMemAlloc_v2(&dB, szB) != 0) return false;

        bool ok = (cuMemcpyHtoD_v2(d_scratch_a, A, szA) == 0) && (cuMemcpyHtoD_v2(dB, B, szB) == 0);
        if (ok) {
            const float alpha = 1.0f, beta = 0.0f;
            ok = (cublasSgemm_v2(cublas_h, 0, 0,
                                 static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                                 &alpha,
                                 reinterpret_cast<const float*>(dB), static_cast<int>(N),
                                 reinterpret_cast<const float*>(d_scratch_a), static_cast<int>(K),
                                 &beta,
                                 reinterpret_cast<float*>(d_scratch_c), static_cast<int>(N)) == 0);
        }
        if (ok) {
            ok = (cuMemcpyDtoH_v2(C, d_scratch_c, szC) == 0);
        }
        cuMemFree_v2(dB);
        return ok;
    }
};

/* --- AMD ROCm (HIP + rocBLAS) --- */
struct RocmBackend {
    bool initialized = false;
    bool available   = false;
    DynLib hip_lib   = nullptr;
    DynLib blas_lib  = nullptr;
    void*  rocblas_h = nullptr;

    int (*hipGetDeviceCount)(int*) = nullptr;
    int (*hipSetDevice)(int) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;

    int (*rocblas_create_handle)(void**) = nullptr;
    int (*rocblas_sgemm)(void*, int, int, int, int, int,
                         const float*, const float*, int,
                         const float*, int, const float*, float*, int) = nullptr;

    void init_once() {
        if (initialized) return;
        initialized = true;
#if defined(_WIN32)
        hip_lib  = dyn_open("amdhip64.dll");
        blas_lib = dyn_open("rocblas.dll");
#elif defined(__APPLE__)
        hip_lib  = nullptr;
        blas_lib = nullptr;
#else
        hip_lib  = dyn_open("libamdhip64.so");
        blas_lib = dyn_open("librocblas.so");
#endif
        if (!hip_lib || !blas_lib) return;

        hipGetDeviceCount     = reinterpret_cast<decltype(hipGetDeviceCount)>(dyn_sym(hip_lib, "hipGetDeviceCount"));
        hipSetDevice          = reinterpret_cast<decltype(hipSetDevice)>(dyn_sym(hip_lib, "hipSetDevice"));
        hipMalloc             = reinterpret_cast<decltype(hipMalloc)>(dyn_sym(hip_lib, "hipMalloc"));
        hipFree               = reinterpret_cast<decltype(hipFree)>(dyn_sym(hip_lib, "hipFree"));
        hipMemcpy             = reinterpret_cast<decltype(hipMemcpy)>(dyn_sym(hip_lib, "hipMemcpy"));
        rocblas_create_handle = reinterpret_cast<decltype(rocblas_create_handle)>(dyn_sym(blas_lib, "rocblas_create_handle"));
        rocblas_sgemm         = reinterpret_cast<decltype(rocblas_sgemm)>(dyn_sym(blas_lib, "rocblas_sgemm"));

        if (!hipGetDeviceCount || !hipSetDevice || !hipMalloc || !hipFree || !hipMemcpy ||
            !rocblas_create_handle || !rocblas_sgemm) {
            return;
        }
        int count = 0;
        if (hipGetDeviceCount(&count) != 0 || count <= 0) return;
        if (hipSetDevice(0) != 0) return;
        if (rocblas_create_handle(&rocblas_h) != 0) return;
        available = true;
    }

    bool matmul_2d(const float* A, const float* B, float* C, int64_t M, int64_t K, int64_t N) {
        std::lock_guard<std::mutex> lk(g_gpu_mutex);
        init_once();
        if (!available) return false;
        const size_t szA = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(float);
        const size_t szB = static_cast<size_t>(K) * static_cast<size_t>(N) * sizeof(float);
        const size_t szC = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
        void *dA = nullptr, *dB = nullptr, *dC = nullptr;
        if (hipMalloc(&dA, szA) != 0) return false;
        if (hipMalloc(&dB, szB) != 0) { hipFree(dA); return false; }
        if (hipMalloc(&dC, szC) != 0) { hipFree(dA); hipFree(dB); return false; }

        /* hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2, rocblas_operation_none = 111 */
        bool ok = (hipMemcpy(dA, A, szA, 1) == 0) && (hipMemcpy(dB, B, szB, 1) == 0);
        if (ok) {
            const float alpha = 1.0f, beta = 0.0f;
            ok = (rocblas_sgemm(rocblas_h, 111, 111,
                                static_cast<int>(N), static_cast<int>(M), static_cast<int>(K),
                                &alpha,
                                static_cast<const float*>(dB), static_cast<int>(N),
                                static_cast<const float*>(dA), static_cast<int>(K),
                                &beta,
                                static_cast<float*>(dC), static_cast<int>(N)) == 0);
        }
        if (ok) {
            ok = (hipMemcpy(C, dC, szC, 2) == 0);
        }
        hipFree(dA);
        hipFree(dB);
        hipFree(dC);
        return ok;
    }
};

CudaBackend g_cuda;
RocmBackend g_rocm;

void dispatch_matmul_2d(const float* A, const float* B, float* C,
                        int64_t M, int64_t K, int64_t N) {
    const int dev = g_active_device.load(std::memory_order_relaxed);
    if (dev == F1UX_DEVICE_CUDA && g_cuda.matmul_2d(A, B, C, M, K, N)) {
        return;
    }
    if (dev == F1UX_DEVICE_ROCM && g_rocm.matmul_2d(A, B, C, M, K, N)) {
        return;
    }
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        matmul_2d_avx2(A, B, C, M, K, N);
        return;
    }
    if (tier == kSimdSse2) {
        matmul_2d_sse2(A, B, C, M, K, N);
        return;
    }
#endif
    matmul_2d_scalar(A, B, C, M, K, N);
}

void dispatch_vec_add(const float* a, const float* b, float* out, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        vec_add_avx2(a, b, out, n);
        return;
    }
    if (tier == kSimdSse2) {
        vec_add_sse2(a, b, out, n);
        return;
    }
#endif
    vec_add_scalar(a, b, out, n);
}

void dispatch_vec_add_scalar(const float* a, float b, float* out, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        vec_add_scalar_val_avx2(a, b, out, n);
        return;
    }
    if (tier == kSimdSse2) {
        vec_add_scalar_val_sse2(a, b, out, n);
        return;
    }
#endif
    vec_add_scalar_val_scalar(a, b, out, n);
}

void dispatch_vec_relu(const float* in, float* out, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        vec_relu_avx2(in, out, n);
        return;
    }
    if (tier == kSimdSse2) {
        vec_relu_sse2(in, out, n);
        return;
    }
#endif
    vec_relu_scalar(in, out, n);
}

void dispatch_vec_scale(const float* in, float scale, float* out, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        vec_scale_avx2(in, scale, out, n);
        return;
    }
    if (tier == kSimdSse2) {
        vec_scale_sse2(in, scale, out, n);
        return;
    }
#endif
    vec_scale_scalar(in, scale, out, n);
}

float dispatch_vec_dot(const float* a, const float* b, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        return vec_dot_avx2(a, b, n);
    }
    if (tier == kSimdSse2) {
        return vec_dot_sse2(a, b, n);
    }
#endif
    return vec_dot_scalar(a, b, n);
}

float dispatch_vec_sum(const float* a, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        return vec_sum_avx2(a, n);
    }
    if (tier == kSimdSse2) {
        return vec_sum_sse2(a, n);
    }
#endif
    return vec_sum_scalar(a, n);
}

float dispatch_vec_max(const float* a, int64_t n) {
#if F1UX_ARCH_X86
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        return vec_max_avx2(a, n);
    }
    if (tier == kSimdSse2) {
        return vec_max_sse2(a, n);
    }
#endif
    return vec_max_scalar(a, n);
}

} // namespace

extern "C" {

F1uxTensor* f1ux_tensor_create(int64_t ndim, const int64_t* shape) {
    int64_t norm_shape[F1UX_TENSOR_MAX_DIMS];
    int64_t norm_strides[F1UX_TENSOR_MAX_DIMS];
    int64_t numel = 0;

    if (!compute_layout(ndim, shape, norm_shape, norm_strides, &numel)) {
        return nullptr;
    }

    auto* tensor = static_cast<F1uxTensor*>(std::malloc(sizeof(F1uxTensor)));
    if (!tensor) {
        return nullptr;
    }

    const size_t bytes = static_cast<size_t>(numel) * sizeof(float);
    float* buffer = static_cast<float*>(f1ux_aligned_alloc(bytes, F1UX_SIMD_ALIGN));
    if (!buffer) {
        std::free(tensor);
        return nullptr;
    }
    std::memset(buffer, 0, bytes);

    tensor->data      = buffer;
    tensor->ndim      = ndim;
    tensor->numel     = numel;
    tensor->dtype     = F1UX_DTYPE_F32;
    tensor->owns_data = 1;
    std::memcpy(tensor->shape,   norm_shape,   sizeof(norm_shape));
    std::memcpy(tensor->strides, norm_strides, sizeof(norm_strides));
    return tensor;
}

F1uxTensor* f1ux_tensor_create_arena(F1uxArena* arena, int64_t ndim, const int64_t* shape) {
    if (!arena) {
        return f1ux_tensor_create(ndim, shape);
    }

    int64_t norm_shape[F1UX_TENSOR_MAX_DIMS];
    int64_t norm_strides[F1UX_TENSOR_MAX_DIMS];
    int64_t numel = 0;
    if (!compute_layout(ndim, shape, norm_shape, norm_strides, &numel)) {
        return nullptr;
    }

    auto* tensor = static_cast<F1uxTensor*>(
        f1ux_arena_alloc_zeroed(arena, sizeof(F1uxTensor), F1UX_SIMD_ALIGN));
    if (!tensor) {
        return nullptr;
    }

    const size_t bytes = static_cast<size_t>(numel) * sizeof(float);
    float* buffer = static_cast<float*>(
        f1ux_arena_alloc_zeroed(arena, bytes, F1UX_SIMD_ALIGN));
    if (!buffer) {
        return nullptr;
    }

    tensor->data      = buffer;
    tensor->ndim      = ndim;
    tensor->numel     = numel;
    tensor->dtype     = F1UX_DTYPE_F32;
    tensor->owns_data = 0;
    std::memcpy(tensor->shape,   norm_shape,   sizeof(norm_shape));
    std::memcpy(tensor->strides, norm_strides, sizeof(norm_strides));
    return tensor;
}

F1uxTensor* f1ux_tensor_create_1d(int64_t d0) {
    const int64_t shape[1] = {d0};
    return f1ux_tensor_create(1, shape);
}

F1uxTensor* f1ux_tensor_create_2d(int64_t d0, int64_t d1) {
    const int64_t shape[2] = {d0, d1};
    return f1ux_tensor_create(2, shape);
}

F1uxTensor* f1ux_tensor_create_3d(int64_t d0, int64_t d1, int64_t d2) {
    const int64_t shape[3] = {d0, d1, d2};
    return f1ux_tensor_create(3, shape);
}

F1uxTensor* f1ux_tensor_create_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    const int64_t shape[4] = {d0, d1, d2, d3};
    return f1ux_tensor_create(4, shape);
}

F1uxTensor* f1ux_tensor_from_data(int64_t ndim, const int64_t* shape, const float* src_data) {
    if (!src_data) {
        return nullptr;
    }
    F1uxTensor* tensor = f1ux_tensor_create(ndim, shape);
    if (!tensor) {
        return nullptr;
    }
    std::memcpy(tensor->data, src_data, static_cast<size_t>(tensor->numel) * sizeof(float));
    return tensor;
}

void f1ux_tensor_destroy(F1uxTensor* tensor) {
    if (!tensor) {
        return;
    }
    if (tensor->owns_data != 0) {
        f1ux_aligned_free(tensor->data);
        tensor->data = nullptr;
        std::free(tensor);
    }
}

F1uxTensor* f1ux_zeros(int64_t ndim, const int64_t* shape) {
    return f1ux_tensor_create(ndim, shape);
}

F1uxTensor* f1ux_zeros_2d(int64_t rows, int64_t cols) {
    return f1ux_tensor_create_2d(rows, cols);
}

F1uxTensor* f1ux_randn(int64_t ndim, const int64_t* shape) {
    F1uxTensor* tensor = f1ux_tensor_create(ndim, shape);
    if (tensor) {
        f1ux_tensor_fill_randn(tensor);
    }
    return tensor;
}

F1uxTensor* f1ux_randn_2d(int64_t rows, int64_t cols) {
    const int64_t shape[2] = {rows, cols};
    return f1ux_randn(2, shape);
}

void f1ux_tensor_fill_zeros(F1uxTensor* tensor) {
    if (!is_valid_f32_tensor(tensor)) {
        return;
    }
    std::memset(tensor->data, 0, static_cast<size_t>(tensor->numel) * sizeof(float));
}

void f1ux_tensor_fill_randn(F1uxTensor* tensor) {
    if (!is_valid_f32_tensor(tensor)) {
        return;
    }

    constexpr double kTwoPi = 6.283185307179586476925286766559;
    std::lock_guard<std::mutex> lock(g_rng_mutex);

    int64_t i = 0;
    for (; i + 1 < tensor->numel; i += 2) {
        const double u1    = next_uniform01_locked();
        const double u2    = next_uniform01_locked();
        const double mag   = std::sqrt(-2.0 * std::log(u1));
        const double angle = kTwoPi * u2;
        tensor->data[i]     = static_cast<float>(mag * std::cos(angle));
        tensor->data[i + 1] = static_cast<float>(mag * std::sin(angle));
    }
    if (i < tensor->numel) {
        const double u1    = next_uniform01_locked();
        const double u2    = next_uniform01_locked();
        const double mag   = std::sqrt(-2.0 * std::log(u1));
        const double angle = kTwoPi * u2;
        tensor->data[i]    = static_cast<float>(mag * std::cos(angle));
    }
}

void f1ux_ml_seed(uint64_t seed) {
    std::lock_guard<std::mutex> lock(g_rng_mutex);
    uint64_t st = seed;
    g_rng_state.s[0] = splitmix64(&st);
    g_rng_state.s[1] = splitmix64(&st);
    g_rng_state.s[2] = splitmix64(&st);
    g_rng_state.s[3] = splitmix64(&st);
}

void f1ux_matmul(const F1uxTensor* a, const F1uxTensor* b, F1uxTensor* out) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b) || !is_valid_f32_tensor(out)) {
        return;
    }

    if (a->ndim == 2 && b->ndim == 2 && out->ndim == 2) {
        const int64_t M = a->shape[0];
        const int64_t K = a->shape[1];
        const int64_t N = b->shape[1];
        if (b->shape[0] != K || out->shape[0] != M || out->shape[1] != N) {
            return;
        }
        if (out->data == a->data || out->data == b->data) {
            const size_t bytes = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
            float* tmp = static_cast<float*>(f1ux_aligned_alloc(bytes, F1UX_SIMD_ALIGN));
            if (!tmp) {
                return;
            }
            dispatch_matmul_2d(a->data, b->data, tmp, M, K, N);
            std::memcpy(out->data, tmp, bytes);
            f1ux_aligned_free(tmp);
            return;
        }
        dispatch_matmul_2d(a->data, b->data, out->data, M, K, N);
        return;
    }

    if (a->ndim == 1 && b->ndim == 2 && out->ndim == 1) {
        const int64_t K = a->shape[0];
        const int64_t N = b->shape[1];
        if (b->shape[0] != K || out->shape[0] != N) {
            return;
        }
        if (out->data == a->data || out->data == b->data) {
            const size_t bytes = static_cast<size_t>(N) * sizeof(float);
            float* tmp = static_cast<float*>(f1ux_aligned_alloc(bytes, F1UX_SIMD_ALIGN));
            if (!tmp) {
                return;
            }
            dispatch_matmul_2d(a->data, b->data, tmp, 1, K, N);
            std::memcpy(out->data, tmp, bytes);
            f1ux_aligned_free(tmp);
            return;
        }
        dispatch_matmul_2d(a->data, b->data, out->data, 1, K, N);
        return;
    }

    if (a->ndim == 2 && b->ndim == 1 && out->ndim == 1) {
        const int64_t M = a->shape[0];
        const int64_t K = a->shape[1];
        if (b->shape[0] != K || out->shape[0] != M) {
            return;
        }
        for (int64_t i = 0; i < M; ++i) {
            out->data[i] = dispatch_vec_dot(a->data + i * K, b->data, K);
        }
        return;
    }

    if (a->ndim == 3 && out->ndim == 3 && (b->ndim == 3 || b->ndim == 2)) {
        const int64_t B = a->shape[0];
        const int64_t M = a->shape[1];
        const int64_t K = a->shape[2];
        const int64_t N = (b->ndim == 3) ? b->shape[2] : b->shape[1];

        if (b->ndim == 3 && (b->shape[0] != B || b->shape[1] != K)) {
            return;
        }
        if (b->ndim == 2 && b->shape[0] != K) {
            return;
        }
        if (out->shape[0] != B || out->shape[1] != M || out->shape[2] != N) {
            return;
        }

        const int64_t a_stride = M * K;
        const int64_t b_stride = (b->ndim == 3) ? (K * N) : 0;
        const int64_t c_stride = M * N;

        for (int64_t batch = 0; batch < B; ++batch) {
            const float* a_slice = a->data + batch * a_stride;
            const float* b_slice = b->data + batch * b_stride;
            float*       c_slice = out->data + batch * c_stride;
            dispatch_matmul_2d(a_slice, b_slice, c_slice, M, K, N);
        }
    }
}

F1uxTensor* f1ux_matmul_new(const F1uxTensor* a, const F1uxTensor* b) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b)) {
        return nullptr;
    }
    F1uxTensor* out = nullptr;
    if (a->ndim == 2 && b->ndim == 2 && a->shape[1] == b->shape[0]) {
        out = f1ux_tensor_create_2d(a->shape[0], b->shape[1]);
    } else if (a->ndim == 1 && b->ndim == 2 && a->shape[0] == b->shape[0]) {
        out = f1ux_tensor_create_1d(b->shape[1]);
    } else if (a->ndim == 2 && b->ndim == 1 && a->shape[1] == b->shape[0]) {
        out = f1ux_tensor_create_1d(a->shape[0]);
    } else if (a->ndim == 3 && (b->ndim == 3 || b->ndim == 2)) {
        const int64_t K = a->shape[2];
        const int64_t N = (b->ndim == 3) ? b->shape[2] : b->shape[1];
        if ((b->ndim == 3 && b->shape[0] == a->shape[0] && b->shape[1] == K) ||
            (b->ndim == 2 && b->shape[0] == K)) {
            out = f1ux_tensor_create_3d(a->shape[0], a->shape[1], N);
        }
    }
    if (out) {
        f1ux_matmul(a, b, out);
    }
    return out;
}

void f1ux_tensor_add(const F1uxTensor* a, const F1uxTensor* b, F1uxTensor* out) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b) || !is_valid_f32_tensor(out)) {
        return;
    }

    if (shapes_equal(a, b) && shapes_equal(a, out)) {
        dispatch_vec_add(a->data, b->data, out->data, a->numel);
        return;
    }

    if (b->numel == 1 && shapes_equal(a, out)) {
        dispatch_vec_add_scalar(a->data, b->data[0], out->data, a->numel);
        return;
    }

    const int64_t last_dim = a->shape[a->ndim - 1];
    const bool valid_bias_1d = (b->ndim == 1 && b->shape[0] == last_dim);
    const bool valid_bias_2d = (b->ndim == 2 && b->shape[0] == 1 && b->shape[1] == last_dim);

    if ((valid_bias_1d || valid_bias_2d) && shapes_equal(a, out)) {
        const int64_t rows = a->numel / last_dim;
        for (int64_t r = 0; r < rows; ++r) {
            const int64_t offset = r * last_dim;
            dispatch_vec_add(a->data + offset, b->data, out->data + offset, last_dim);
        }
    }
}

void f1ux_relu(const F1uxTensor* in, F1uxTensor* out) {
    if (!is_valid_f32_tensor(in) || !is_valid_f32_tensor(out)) {
        return;
    }
    if (!shapes_equal(in, out)) {
        return;
    }
    dispatch_vec_relu(in->data, out->data, in->numel);
}

void f1ux_tensor_scale(const F1uxTensor* in, float scale, F1uxTensor* out) {
    if (!is_valid_f32_tensor(in) || !is_valid_f32_tensor(out)) {
        return;
    }
    if (!shapes_equal(in, out)) {
        return;
    }
    dispatch_vec_scale(in->data, scale, out->data, in->numel);
}

void f1ux_softmax(const F1uxTensor* in, F1uxTensor* out) {
    if (!is_valid_f32_tensor(in) || !is_valid_f32_tensor(out)) {
        return;
    }
    if (!shapes_equal(in, out)) {
        return;
    }

    const int64_t row_len = in->shape[in->ndim - 1];
    const int64_t rows    = in->numel / row_len;

    for (int64_t r = 0; r < rows; ++r) {
        const float* src = in->data  + r * row_len;
        float*       dst = out->data + r * row_len;

        const float max_val = dispatch_vec_max(src, row_len);
        float sum = 0.0f;
        for (int64_t i = 0; i < row_len; ++i) {
            const float e = std::exp(src[i] - max_val);
            dst[i] = e;
            sum += e;
        }
        if (sum > 0.0f) {
            dispatch_vec_scale(dst, 1.0f / sum, dst, row_len);
        }
    }
}

float f1ux_tensor_dot(const F1uxTensor* a, const F1uxTensor* b) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b) || a->numel != b->numel) {
        return 0.0f;
    }
    return dispatch_vec_dot(a->data, b->data, a->numel);
}

float f1ux_tensor_sum(const F1uxTensor* tensor) {
    if (!is_valid_f32_tensor(tensor)) {
        return 0.0f;
    }
    return dispatch_vec_sum(tensor->data, tensor->numel);
}

float f1ux_tensor_get(const F1uxTensor* tensor, int64_t index) {
    if (!is_valid_f32_tensor(tensor) || index < 0 || index >= tensor->numel) {
        return 0.0f;
    }
    return tensor->data[index];
}

void f1ux_tensor_set(F1uxTensor* tensor, int64_t index, float value) {
    if (!is_valid_f32_tensor(tensor) || index < 0 || index >= tensor->numel) {
        return;
    }
    tensor->data[index] = value;
}

float f1ux_tensor_get_2d(const F1uxTensor* tensor, int64_t row, int64_t col) {
    if (!is_valid_f32_tensor(tensor) || tensor->ndim != 2) {
        return 0.0f;
    }
    if (row < 0 || row >= tensor->shape[0] || col < 0 || col >= tensor->shape[1]) {
        return 0.0f;
    }
    return tensor->data[row * tensor->strides[0] + col * tensor->strides[1]];
}

void f1ux_tensor_set_2d(F1uxTensor* tensor, int64_t row, int64_t col, float value) {
    if (!is_valid_f32_tensor(tensor) || tensor->ndim != 2) {
        return;
    }
    if (row < 0 || row >= tensor->shape[0] || col < 0 || col >= tensor->shape[1]) {
        return;
    }
    tensor->data[row * tensor->strides[0] + col * tensor->strides[1]] = value;
}

void f1ux_tensor_print(const F1uxTensor* tensor) {
    if (!tensor) {
        std::printf("Tensor(null)\n");
        return;
    }

    const char* simd_name = "scalar";
    const int tier = get_simd_tier();
    if (tier == kSimdAvx2Fma) {
        simd_name = "avx2+fma";
    } else if (tier == kSimdSse2) {
        simd_name = "sse2";
    }

    std::printf("Tensor(shape=[");
    for (int64_t i = 0; i < tensor->ndim; ++i) {
        std::printf("%" PRId64 "%s", tensor->shape[i], (i + 1 < tensor->ndim) ? ", " : "");
    }
    std::printf("], numel=%" PRId64 ", simd=%s, data=[", tensor->numel, simd_name);

    const int64_t limit = std::min<int64_t>(tensor->numel, 16);
    for (int64_t i = 0; i < limit; ++i) {
        std::printf("%.4f%s", tensor->data[i], (i + 1 < limit) ? ", " : "");
    }
    if (tensor->numel > limit) {
        std::printf(", ...");
    }
    std::printf("])\n");
}

bool f1ux_ml_has_cuda(void) {
    std::lock_guard<std::mutex> lk(g_gpu_mutex);
    g_cuda.init_once();
    return g_cuda.available;
}

bool f1ux_ml_has_rocm(void) {
    std::lock_guard<std::mutex> lk(g_gpu_mutex);
    g_rocm.init_once();
    return g_rocm.available;
}

bool f1ux_ml_set_device(const char* device_name) {
    if (!device_name) return false;
    if (std::strcmp(device_name, "cpu") == 0) {
        g_active_device.store(F1UX_DEVICE_CPU, std::memory_order_relaxed);
        return true;
    }
    if (std::strcmp(device_name, "cuda") == 0) {
        if (!f1ux_ml_has_cuda()) return false;
        g_active_device.store(F1UX_DEVICE_CUDA, std::memory_order_relaxed);
        return true;
    }
    if (std::strcmp(device_name, "rocm") == 0) {
        if (!f1ux_ml_has_rocm()) return false;
        g_active_device.store(F1UX_DEVICE_ROCM, std::memory_order_relaxed);
        return true;
    }
    if (std::strcmp(device_name, "auto") == 0) {
        if (f1ux_ml_has_cuda()) {
            g_active_device.store(F1UX_DEVICE_CUDA, std::memory_order_relaxed);
            return true;
        }
        if (f1ux_ml_has_rocm()) {
            g_active_device.store(F1UX_DEVICE_ROCM, std::memory_order_relaxed);
            return true;
        }
        g_active_device.store(F1UX_DEVICE_CPU, std::memory_order_relaxed);
        return true;
    }
    return false;
}

F1uxStr f1ux_ml_device(void) {
    const int dev = g_active_device.load(std::memory_order_relaxed);
    if (dev == F1UX_DEVICE_CUDA) return {"cuda", 4};
    if (dev == F1UX_DEVICE_ROCM) return {"rocm", 4};
    return {"cpu", 3};
}

/* ============================================================================
 * Transformer / LLM primitives & .safetensors loader
 * ============================================================================ */

F1uxTensor* f1ux_tensor_add_new(const F1uxTensor* a, const F1uxTensor* b) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(a->ndim, a->shape);
    if (!out) return nullptr;
    if (a->numel == b->numel) {
        dispatch_vec_add(a->data, b->data, out->data, a->numel);
        return out;
    }
    /* Row broadcast: [M, N] + [1, N] or [M, N] + [N] */
    if (a->ndim == 2 && (b->numel == a->shape[1])) {
        const int64_t rows = a->shape[0];
        const int64_t cols = a->shape[1];
        for (int64_t r = 0; r < rows; ++r) {
            dispatch_vec_add(a->data + r * cols, b->data, out->data + r * cols, cols);
        }
        return out;
    }
    f1ux_tensor_destroy(out);
    return nullptr;
}

F1uxTensor* f1ux_tensor_mul_new(const F1uxTensor* a, const F1uxTensor* b) {
    if (!is_valid_f32_tensor(a) || !is_valid_f32_tensor(b)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(a->ndim, a->shape);
    if (!out) return nullptr;
    if (a->numel == b->numel) {
        for (int64_t i = 0; i < a->numel; ++i) {
            out->data[i] = a->data[i] * b->data[i];
        }
        return out;
    }
    if (a->ndim == 2 && b->numel == a->shape[1]) {
        const int64_t rows = a->shape[0];
        const int64_t cols = a->shape[1];
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = 0; c < cols; ++c) {
                out->data[r * cols + c] = a->data[r * cols + c] * b->data[c];
            }
        }
        return out;
    }
    f1ux_tensor_destroy(out);
    return nullptr;
}

F1uxTensor* f1ux_tensor_scale_new(const F1uxTensor* a, float scale) {
    if (!is_valid_f32_tensor(a)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(a->ndim, a->shape);
    if (!out) return nullptr;
    dispatch_vec_scale(a->data, scale, out->data, a->numel);
    return out;
}

F1uxTensor* f1ux_tensor_transpose_new(const F1uxTensor* a) {
    if (!is_valid_f32_tensor(a) || a->ndim != 2) return nullptr;
    const int64_t M = a->shape[0];
    const int64_t N = a->shape[1];
    F1uxTensor* out = f1ux_tensor_create_2d(N, M);
    if (!out) return nullptr;
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < N; ++c) {
            out->data[c * M + r] = a->data[r * N + c];
        }
    }
    return out;
}

F1uxTensor* f1ux_silu_new(const F1uxTensor* a) {
    if (!is_valid_f32_tensor(a)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(a->ndim, a->shape);
    if (!out) return nullptr;
    for (int64_t i = 0; i < a->numel; ++i) {
        const float x = a->data[i];
        out->data[i] = x / (1.0f + std::exp(-x));
    }
    return out;
}

F1uxTensor* f1ux_rms_norm_new(const F1uxTensor* x, const F1uxTensor* weight, float eps) {
    if (!is_valid_f32_tensor(x)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(x->ndim, x->shape);
    if (!out) return nullptr;
    const int64_t cols = (x->ndim >= 2) ? x->shape[x->ndim - 1] : x->numel;
    const int64_t rows = (cols > 0) ? (x->numel / cols) : 0;
    const bool has_w = is_valid_f32_tensor(weight) && weight->numel == cols;

    for (int64_t r = 0; r < rows; ++r) {
        const float* row_in  = x->data + r * cols;
        float*       row_out = out->data + r * cols;
        double ss = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const double v = static_cast<double>(row_in[c]);
            ss += v * v;
        }
        const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(cols)) + eps);
        for (int64_t c = 0; c < cols; ++c) {
            const float w = has_w ? weight->data[c] : 1.0f;
            row_out[c] = row_in[c] * inv_rms * w;
        }
    }
    return out;
}

F1uxTensor* f1ux_softmax_rows_new(const F1uxTensor* a) {
    if (!is_valid_f32_tensor(a)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(a->ndim, a->shape);
    if (!out) return nullptr;
    const int64_t cols = (a->ndim >= 2) ? a->shape[a->ndim - 1] : a->numel;
    const int64_t rows = (cols > 0) ? (a->numel / cols) : 0;
    for (int64_t r = 0; r < rows; ++r) {
        const float* row_in  = a->data + r * cols;
        float*       row_out = out->data + r * cols;
        const float m = dispatch_vec_max(row_in, cols);
        double sum = 0.0;
        for (int64_t c = 0; c < cols; ++c) {
            const float e = std::exp(row_in[c] - m);
            row_out[c] = e;
            sum += static_cast<double>(e);
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        dispatch_vec_scale(row_out, inv, row_out, cols);
    }
    return out;
}

F1uxTensor* f1ux_rope_new(const F1uxTensor* x, int64_t pos, float theta) {
    if (!is_valid_f32_tensor(x)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(x->ndim, x->shape);
    if (!out) return nullptr;
    const int64_t dim  = (x->ndim >= 2) ? x->shape[x->ndim - 1] : x->numel;
    const int64_t rows = (dim > 0) ? (x->numel / dim) : 0;
    const int64_t half = dim / 2;
    const double base  = (theta > 0.0f) ? static_cast<double>(theta) : 10000.0;

    for (int64_t r = 0; r < rows; ++r) {
        const float* in_r  = x->data + r * dim;
        float*       out_r = out->data + r * dim;
        for (int64_t i = 0; i < half; ++i) {
            const double freq = 1.0 / std::pow(base, (2.0 * static_cast<double>(i)) / static_cast<double>(dim));
            const double ang  = static_cast<double>(pos) * freq;
            const float  cs   = static_cast<float>(std::cos(ang));
            const float  sn   = static_cast<float>(std::sin(ang));
            const float  x0   = in_r[2 * i];
            const float  x1   = in_r[2 * i + 1];
            out_r[2 * i]      = x0 * cs - x1 * sn;
            out_r[2 * i + 1]  = x0 * sn + x1 * cs;
        }
        if ((dim & 1) != 0) {
            out_r[dim - 1] = in_r[dim - 1];
        }
    }
    return out;
}

F1uxTensor* f1ux_rope_neox_new(const F1uxTensor* x, int64_t pos, float theta) {
    if (!is_valid_f32_tensor(x)) return nullptr;
    F1uxTensor* out = f1ux_tensor_create(x->ndim, x->shape);
    if (!out) return nullptr;
    const int64_t dim  = (x->ndim >= 2) ? x->shape[x->ndim - 1] : x->numel;
    const int64_t rows = (dim > 0) ? (x->numel / dim) : 0;
    const int64_t half = dim / 2;
    const double base  = (theta > 0.0f) ? static_cast<double>(theta) : 10000.0;

    for (int64_t r = 0; r < rows; ++r) {
        const float* in_r  = x->data + r * dim;
        float*       out_r = out->data + r * dim;
        for (int64_t i = 0; i < half; ++i) {
            const double freq = 1.0 / std::pow(base, (2.0 * static_cast<double>(i)) / static_cast<double>(dim));
            const double ang  = static_cast<double>(pos) * freq;
            const float  cs   = static_cast<float>(std::cos(ang));
            const float  sn   = static_cast<float>(std::sin(ang));
            const float  x0   = in_r[i];
            const float  x1   = in_r[i + half];
            out_r[i]          = x0 * cs - x1 * sn;
            out_r[i + half]   = x0 * sn + x1 * cs;
        }
        if ((dim & 1) != 0) {
            out_r[dim - 1] = in_r[dim - 1];
        }
    }
    return out;
}

F1uxTensor* f1ux_embedding_new(const F1uxTensor* table, int64_t token_id) {
    if (!is_valid_f32_tensor(table) || table->ndim != 2) return nullptr;
    const int64_t vocab = table->shape[0];
    const int64_t dim   = table->shape[1];
    if (token_id < 0 || token_id >= vocab) return nullptr;
    F1uxTensor* out = f1ux_tensor_create_2d(1, dim);
    if (!out) return nullptr;
    std::memcpy(out->data, table->data + token_id * dim, static_cast<size_t>(dim) * sizeof(float));
    return out;
}

int64_t f1ux_tensor_argmax(const F1uxTensor* a) {
    if (!is_valid_f32_tensor(a) || a->numel <= 0) return -1;
    int64_t best_idx = 0;
    float   best_val = a->data[0];
    for (int64_t i = 1; i < a->numel; ++i) {
        if (a->data[i] > best_val) {
            best_val = a->data[i];
            best_idx = i;
        }
    }
    return best_idx;
}

F1uxTensor* f1ux_tensor_reshape_2d(const F1uxTensor* a, int64_t rows, int64_t cols) {
    if (!is_valid_f32_tensor(a) || rows <= 0 || cols <= 0 || rows * cols != a->numel) {
        return nullptr;
    }
    F1uxTensor* out = f1ux_tensor_create_2d(rows, cols);
    if (!out) return nullptr;
    std::memcpy(out->data, a->data, static_cast<size_t>(a->numel) * sizeof(float));
    return out;
}

static float bf16_to_f32(uint16_t u) {
    uint32_t bits = static_cast<uint32_t>(u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

static float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

F1uxTensor* f1ux_load_safetensors(const char* path, const char* tensor_name) {
    if (!path || !tensor_name) return nullptr;
    FILE* f = std::fopen(path, "rb");
    if (!f) return nullptr;

    uint64_t header_len = 0;
    if (std::fread(&header_len, 8, 1, f) != 1 || header_len == 0 || header_len > (64ULL << 20)) {
        std::fclose(f);
        return nullptr;
    }

    std::string header(static_cast<size_t>(header_len), '\0');
    if (std::fread(&header[0], 1, static_cast<size_t>(header_len), f) != static_cast<size_t>(header_len)) {
        std::fclose(f);
        return nullptr;
    }

    const std::string key = std::string("\"") + tensor_name + "\"";
    const size_t kpos = header.find(key);
    if (kpos == std::string::npos) {
        std::fclose(f);
        return nullptr;
    }
    const size_t obj_start = header.find('{', kpos + key.size());
    const size_t obj_end   = (obj_start != std::string::npos) ? header.find('}', obj_start) : std::string::npos;
    if (obj_start == std::string::npos || obj_end == std::string::npos) {
        std::fclose(f);
        return nullptr;
    }
    const std::string obj = header.substr(obj_start, obj_end - obj_start + 1);

    int dtype = 0; /* 0 = F32, 1 = BF16, 2 = F16 */
    if (obj.find("\"BF16\"") != std::string::npos)      dtype = 1;
    else if (obj.find("\"F16\"") != std::string::npos)  dtype = 2;
    else if (obj.find("\"F32\"") == std::string::npos)  { std::fclose(f); return nullptr; }

    int64_t shape[F1UX_TENSOR_MAX_DIMS] = {1, 1, 1, 1};
    int64_t ndim = 0;
    const size_t sp = obj.find("\"shape\"");
    if (sp != std::string::npos) {
        const size_t lb = obj.find('[', sp);
        const size_t rb = (lb != std::string::npos) ? obj.find(']', lb) : std::string::npos;
        if (lb != std::string::npos && rb != std::string::npos) {
            const char* p = obj.c_str() + lb + 1;
            const char* endp = obj.c_str() + rb;
            while (p < endp && ndim < F1UX_TENSOR_MAX_DIMS) {
                while (p < endp && (*p < '0' || *p > '9')) ++p;
                if (p >= endp) break;
                char* nxt = nullptr;
                shape[ndim++] = std::strtoll(p, &nxt, 10);
                p = nxt;
            }
        }
    }
    if (ndim == 0) { std::fclose(f); return nullptr; }

    uint64_t off_begin = 0, off_end = 0;
    const size_t dp = obj.find("\"data_offsets\"");
    if (dp == std::string::npos) { std::fclose(f); return nullptr; }
    {
        const size_t lb = obj.find('[', dp);
        const size_t rb = (lb != std::string::npos) ? obj.find(']', lb) : std::string::npos;
        if (lb == std::string::npos || rb == std::string::npos) { std::fclose(f); return nullptr; }
        const char* p = obj.c_str() + lb + 1;
        char* nxt = nullptr;
        off_begin = std::strtoull(p, &nxt, 10);
        while (*nxt && (*nxt < '0' || *nxt > '9')) ++nxt;
        off_end = std::strtoull(nxt, nullptr, 10);
    }
    if (off_end <= off_begin) { std::fclose(f); return nullptr; }

    F1uxTensor* tensor = f1ux_tensor_create(ndim, shape);
    if (!tensor) { std::fclose(f); return nullptr; }

    const uint64_t data_base = 8ULL + header_len + off_begin;
    const uint64_t byte_len  = off_end - off_begin;
#if defined(_WIN32)
    _fseeki64(f, static_cast<int64_t>(data_base), SEEK_SET);
#else
    fseeko(f, static_cast<off_t>(data_base), SEEK_SET);
#endif

    if (dtype == 0) {
        const size_t want = static_cast<size_t>(tensor->numel) * sizeof(float);
        if (byte_len < want || std::fread(tensor->data, 1, want, f) != want) {
            f1ux_tensor_destroy(tensor);
            std::fclose(f);
            return nullptr;
        }
    } else {
        const size_t want_u16 = static_cast<size_t>(tensor->numel);
        if (byte_len < want_u16 * 2) {
            f1ux_tensor_destroy(tensor);
            std::fclose(f);
            return nullptr;
        }
        std::vector<uint16_t> raw(want_u16);
        if (std::fread(raw.data(), sizeof(uint16_t), want_u16, f) != want_u16) {
            f1ux_tensor_destroy(tensor);
            std::fclose(f);
            return nullptr;
        }
        for (size_t i = 0; i < want_u16; ++i) {
            tensor->data[i] = (dtype == 1) ? bf16_to_f32(raw[i]) : f16_to_f32(raw[i]);
        }
    }

    std::fclose(f);
    return tensor;
}

/* ============================================================================
 * KV-cache, Grouped-Query Attention (GQA) & Byte-level BPE Tokenizer
 * ============================================================================ */

void f1ux_kv_cache_update(F1uxTensor* cache, int64_t pos, const F1uxTensor* vec) {
    if (!is_valid_f32_tensor(cache) || !is_valid_f32_tensor(vec) || cache->ndim != 2) return;
    const int64_t max_seq = cache->shape[0];
    const int64_t kv_dim  = cache->shape[1];
    if (pos < 0 || pos >= max_seq || vec->numel < kv_dim) return;
    std::memcpy(cache->data + pos * kv_dim, vec->data, static_cast<size_t>(kv_dim) * sizeof(float));
}

F1uxTensor* f1ux_attention_step(const F1uxTensor* q,
                                const F1uxTensor* k_cache,
                                const F1uxTensor* v_cache,
                                int64_t pos,
                                int64_t num_q_heads,
                                int64_t num_kv_heads,
                                int64_t head_dim) {
    if (!is_valid_f32_tensor(q) || !is_valid_f32_tensor(k_cache) || !is_valid_f32_tensor(v_cache)) return nullptr;
    if (pos < 0 || num_q_heads <= 0 || num_kv_heads <= 0 || head_dim <= 0) return nullptr;
    if (k_cache->ndim != 2 || v_cache->ndim != 2 || pos >= k_cache->shape[0] || pos >= v_cache->shape[0]) return nullptr;
    const int64_t q_dim  = num_q_heads * head_dim;
    const int64_t kv_dim = num_kv_heads * head_dim;
    if (q->numel < q_dim || k_cache->shape[1] < kv_dim || v_cache->shape[1] < kv_dim) return nullptr;

    F1uxTensor* out = f1ux_tensor_create_2d(1, q_dim);
    if (!out) return nullptr;

    const int64_t seq_len = pos + 1;
    const int64_t kv_mul  = std::max<int64_t>(1, num_q_heads / num_kv_heads);
    const float   scale   = 1.0f / std::sqrt(static_cast<float>(head_dim));
    std::vector<float> scores(static_cast<size_t>(seq_len));

    for (int64_t h = 0; h < num_q_heads; ++h) {
        const int64_t kv_h = h / kv_mul;
        const float* q_ptr = q->data + h * head_dim;
        float*       o_ptr = out->data + h * head_dim;

        float max_s = -std::numeric_limits<float>::infinity();
        for (int64_t t = 0; t < seq_len; ++t) {
            const float* k_ptr = k_cache->data + t * kv_dim + kv_h * head_dim;
            const float s = dispatch_vec_dot(q_ptr, k_ptr, head_dim) * scale;
            scores[static_cast<size_t>(t)] = s;
            if (s > max_s) max_s = s;
        }

        double sum = 0.0;
        for (int64_t t = 0; t < seq_len; ++t) {
            const float e = std::exp(scores[static_cast<size_t>(t)] - max_s);
            scores[static_cast<size_t>(t)] = e;
            sum += static_cast<double>(e);
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;

        std::memset(o_ptr, 0, static_cast<size_t>(head_dim) * sizeof(float));
        for (int64_t t = 0; t < seq_len; ++t) {
            const float w = scores[static_cast<size_t>(t)] * inv;
            const float* v_ptr = v_cache->data + t * kv_dim + kv_h * head_dim;
            for (int64_t d = 0; d < head_dim; ++d) {
                o_ptr[d] += w * v_ptr[d];
            }
        }
    }
    return out;
}

} // extern "C"

namespace {

struct F1uxTokenizer {
    std::unordered_map<std::string, int64_t> vocab;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int64_t> merges; /* "a\tb" -> rank */
    std::string byte_to_cp[256];
    std::unordered_map<std::string, uint8_t> cp_to_byte;
};

static std::string utf8_from_cp(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        s.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        s.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        s.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
    return s;
}

static void init_gpt2_byte_map(F1uxTokenizer* tok) {
    bool is_direct[256] = {};
    for (int b = 33; b <= 126; ++b) is_direct[b] = true;
    for (int b = 161; b <= 172; ++b) is_direct[b] = true;
    for (int b = 174; b <= 255; ++b) is_direct[b] = true;
    uint32_t extra = 256;
    for (int b = 0; b < 256; ++b) {
        const uint32_t cp = is_direct[b] ? static_cast<uint32_t>(b) : extra++;
        tok->byte_to_cp[b] = utf8_from_cp(cp);
        tok->cp_to_byte[tok->byte_to_cp[b]] = static_cast<uint8_t>(b);
    }
}

static std::string parse_json_str(const std::string& src, size_t& pos) {
    std::string out;
    if (pos >= src.size() || src[pos] != '"') return out;
    ++pos;
    while (pos < src.size()) {
        char c = src[pos++];
        if (c == '"') break;
        if (c == '\\' && pos < src.size()) {
            char esc = src[pos++];
            if (esc == 'n') out.push_back('\n');
            else if (esc == 'r') out.push_back('\r');
            else if (esc == 't') out.push_back('\t');
            else if (esc == '"' || esc == '\\' || esc == '/') out.push_back(esc);
            else if (esc == 'u' && pos + 4 <= src.size()) {
                uint32_t cp = static_cast<uint32_t>(std::strtoul(src.substr(pos, 4).c_str(), nullptr, 16));
                pos += 4;
                out += utf8_from_cp(cp);
            }
        } else {
            out.push_back(c);
        }
    }
    return out;
}

} // namespace

extern "C" {

void* f1ux_tokenizer_load(const char* path) {
    if (!path) return nullptr;
    FILE* f = std::fopen(path, "rb");
    if (!f) return nullptr;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0) { std::fclose(f); return nullptr; }
    std::string json(static_cast<size_t>(sz), '\0');
    std::fread(&json[0], 1, static_cast<size_t>(sz), f);
    std::fclose(f);

    auto* tok = new F1uxTokenizer();
    init_gpt2_byte_map(tok);

    /* Parse "vocab": { "token": id, ... } */
    const size_t vp = json.find("\"vocab\"");
    if (vp != std::string::npos) {
        size_t p = json.find('{', vp);
        if (p != std::string::npos) {
            ++p;
            while (p < json.size() && json[p] != '}') {
                while (p < json.size() && json[p] != '"' && json[p] != '}') ++p;
                if (p >= json.size() || json[p] == '}') break;
                std::string t = parse_json_str(json, p);
                while (p < json.size() && json[p] != ':') ++p;
                if (p < json.size()) ++p;
                while (p < json.size() && (json[p] < '0' || json[p] > '9')) ++p;
                char* nxt = nullptr;
                const int64_t id = std::strtoll(json.c_str() + p, &nxt, 10);
                p = static_cast<size_t>(nxt - json.c_str());
                tok->vocab[t] = id;
                if (id >= 0) {
                    if (static_cast<size_t>(id) >= tok->id_to_tok.size()) {
                        tok->id_to_tok.resize(static_cast<size_t>(id) + 1);
                    }
                    tok->id_to_tok[static_cast<size_t>(id)] = std::move(t);
                }
            }
        }
    }

    /* Parse "merges": [ "a b", ... ] */
    const size_t mp = json.find("\"merges\"");
    if (mp != std::string::npos) {
        size_t p = json.find('[', mp);
        if (p != std::string::npos) {
            ++p;
            int64_t rank = 0;
            while (p < json.size() && json[p] != ']') {
                while (p < json.size() && json[p] != '"' && json[p] != ']') ++p;
                if (p >= json.size() || json[p] == ']') break;
                std::string m = parse_json_str(json, p);
                const size_t sp = m.find(' ');
                if (sp != std::string::npos) {
                    tok->merges[m.substr(0, sp) + "\t" + m.substr(sp + 1)] = rank++;
                }
            }
        }
    }
    return tok;
}

F1uxSlice f1ux_tokenizer_encode(void* tok_ptr, const char* text, F1uxArena* arena) {
    if (!tok_ptr || !text) return {nullptr, 0};
    auto* tok = static_cast<F1uxTokenizer*>(tok_ptr);
    std::vector<std::string> pieces;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(text); *p; ++p) {
        pieces.push_back(tok->byte_to_cp[*p]);
    }
    while (pieces.size() > 1) {
        int64_t best_rank = std::numeric_limits<int64_t>::max();
        size_t best_idx = pieces.size();
        for (size_t i = 0; i + 1 < pieces.size(); ++i) {
            auto it = tok->merges.find(pieces[i] + "\t" + pieces[i + 1]);
            if (it != tok->merges.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_idx == pieces.size()) break;
        pieces[best_idx] += pieces[best_idx + 1];
        pieces.erase(pieces.begin() + static_cast<ptrdiff_t>(best_idx + 1));
    }

    std::vector<int64_t> ids;
    ids.reserve(pieces.size());
    for (const auto& pc : pieces) {
        auto it = tok->vocab.find(pc);
        if (it != tok->vocab.end()) {
            ids.push_back(it->second);
        }
    }

    const size_t bytes = ids.size() * sizeof(int64_t);
    int64_t* buf = arena
        ? static_cast<int64_t*>(f1ux_arena_alloc_aligned(arena, bytes > 0 ? bytes : 8, 8))
        : static_cast<int64_t*>(std::malloc(bytes > 0 ? bytes : 8));
    if (!buf) return {nullptr, 0};
    if (!ids.empty()) std::memcpy(buf, ids.data(), bytes);
    return {buf, static_cast<int64_t>(ids.size())};
}

F1uxStr f1ux_tokenizer_decode(void* tok_ptr, int64_t token_id) {
    if (!tok_ptr || token_id < 0) return {nullptr, 0};
    auto* tok = static_cast<F1uxTokenizer*>(tok_ptr);
    if (static_cast<size_t>(token_id) >= tok->id_to_tok.size()) return {nullptr, 0};
    const std::string& raw = tok->id_to_tok[static_cast<size_t>(token_id)];
    std::string decoded;
    for (size_t i = 0; i < raw.size();) {
        const unsigned char c = static_cast<unsigned char>(raw[i]);
        const size_t len = (c < 0x80) ? 1 : ((c & 0xE0) == 0xC0 ? 2 : ((c & 0xF0) == 0xE0 ? 3 : 4));
        const std::string ch = raw.substr(i, std::min(len, raw.size() - i));
        auto it = tok->cp_to_byte.find(ch);
        if (it != tok->cp_to_byte.end()) {
            decoded.push_back(static_cast<char>(it->second));
        } else {
            decoded += ch;
        }
        i += len;
    }
    char* buf = static_cast<char*>(std::malloc(decoded.size() + 1));
    if (!buf) return {nullptr, 0};
    if (!decoded.empty()) std::memcpy(buf, decoded.data(), decoded.size());
    buf[decoded.size()] = '\0';
    return {buf, static_cast<int64_t>(decoded.size())};
}

/* ============================================================================
 * Quantized Q8_0 (34B / 32 elems) & Q4_K (144B / 256 elems)
 * ============================================================================ */

static void dequant_row_q8_0(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 32;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 34;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = f16_to_f32(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        for (int i = 0; i < 32; ++i) {
            dst[b * 32 + i] = d * static_cast<float>(qs[i]);
        }
    }
}

static void get_scale_min_k4(int j, const uint8_t* q, uint8_t* sc, uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m  = q[j + 4] & 63;
    } else {
        *sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m  = static_cast<uint8_t>((q[j + 4] >> 4)   | ((q[j] >> 6) << 4));
    }
}

static void dequant_row_q4_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 144;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d    = f16_to_f32(d_bits);
        const float dmin = f16_to_f32(dmin_bits);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;

        float* y = dst + b * 256;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            get_scale_min_k4(is + 0, scales, &sc1, &m1);
            get_scale_min_k4(is + 1, scales, &sc2, &m2);
            const float d1 = d * static_cast<float>(sc1);
            const float dm1 = dmin * static_cast<float>(m1);
            const float d2 = d * static_cast<float>(sc2);
            const float dm2 = dmin * static_cast<float>(m2);
            const uint8_t* q = qs + (j / 2);
            for (int l = 0; l < 32; ++l) {
                y[j + l]      = d1 * static_cast<float>(q[l] & 0x0F) - dm1;
                y[j + l + 32] = d2 * static_cast<float>(q[l] >> 4)   - dm2;
            }
            is += 2;
        }
    }
}

/* ============================================================================
 * Persistent ThreadPool & AVX2+FMA Quantized Kernels (Q8_0 / Q4_K / Q6_K)
 * ============================================================================ */

} // extern "C"

namespace {

class F1uxThreadPool {
public:
    F1uxThreadPool() {
        const int64_t hw = static_cast<int64_t>(std::thread::hardware_concurrency());
        const int64_t n  = (hw > 1) ? (hw - 1) : 0;
        workers_.reserve(static_cast<size_t>(n));
        for (int64_t i = 0; i < n; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    ~F1uxThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            ++gen_;
        }
        cv_work_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int64_t thread_count() const {
        return static_cast<int64_t>(workers_.size()) + 1;
    }

    template <typename Fn>
    void parallel_for(int64_t total, Fn&& fn) {
        if (total <= 0) return;
        if (workers_.empty() || total < 64) {
            fn(0, total);
            return;
        }
        std::unique_lock<std::mutex> lk(call_mtx_);
        const int64_t nthreads = static_cast<int64_t>(workers_.size()) + 1;
        const int64_t chunk    = std::max<int64_t>(8, total / (nthreads * 4));
        std::function<void(int64_t, int64_t)> wrapper = [&](int64_t s, int64_t e) { fn(s, e); };
        {
            std::lock_guard<std::mutex> qlk(mtx_);
            task_      = &wrapper;
            total_     = total;
            chunk_     = chunk;
            next_.store(0, std::memory_order_relaxed);
            remaining_ = static_cast<int>(nthreads);
            ++gen_;
        }
        cv_work_.notify_all();
        drain_chunks(wrapper);
        std::unique_lock<std::mutex> qlk(mtx_);
        if (--remaining_ == 0) {
            task_ = nullptr;
            cv_done_.notify_all();
        } else {
            cv_done_.wait(qlk, [this]() { return remaining_ == 0; });
            task_ = nullptr;
        }
    }

private:
    void drain_chunks(const std::function<void(int64_t, int64_t)>& fn) {
        for (;;) {
            const int64_t s = next_.fetch_add(chunk_, std::memory_order_relaxed);
            if (s >= total_) break;
            const int64_t e = std::min<int64_t>(total_, s + chunk_);
            fn(s, e);
        }
    }

    void worker_loop() {
        uint64_t my_gen = 0;
        for (;;) {
            const std::function<void(int64_t, int64_t)>* cur = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_work_.wait(lk, [this, my_gen]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                cur    = task_;
            }
            if (cur) {
                drain_chunks(*cur);
            }
            std::lock_guard<std::mutex> lk(mtx_);
            if (--remaining_ == 0) {
                cv_done_.notify_all();
            }
        }
    }

    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    const std::function<void(int64_t, int64_t)>* task_ = nullptr;
    int64_t  total_     = 0;
    int64_t  chunk_     = 1;
    std::atomic<int64_t> next_{0};
    int      remaining_ = 0;
    uint64_t gen_       = 0;
    bool     stop_      = false;
};

F1uxThreadPool& get_ml_pool() {
    static F1uxThreadPool pool;
    return pool;
}

static inline float f16_to_f32_fast(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int32_t  e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

#if F1UX_ARCH_X86
F1UX_TARGET_AVX2
float q8_0_row_dot_avx2(const float* a_row, const uint8_t* b_row, int64_t nb) {
    float sum = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = b_row + b * 34;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        const float d = f16_to_f32_fast(d_bits);
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        const float*  ap = a_row + b * 32;

        __m256 acc = _mm256_setzero_ps();
        for (int i = 0; i < 32; i += 8) {
            const __m128i q8   = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qs + i));
            const __m256i q32  = _mm256_cvtepi8_epi32(q8);
            const __m256  qf   = _mm256_cvtepi32_ps(q32);
            const __m256  af   = _mm256_loadu_ps(ap + i);
            acc = _mm256_fmadd_ps(af, qf, acc);
        }
        sum += d * hsum_avx2(acc);
    }
    _mm256_zeroupper();
    return sum;
}

F1UX_TARGET_AVX2
float q4_k_row_dot_avx2(const float* a_row, const uint8_t* b_row, int64_t nb) {
    float sum = 0.0f;
    const __m256i mask_lo = _mm256_set1_epi32(0x0F);
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = b_row + b * 144;
        uint16_t d_bits = 0, dmin_bits = 0;
        std::memcpy(&d_bits, blk, 2);
        std::memcpy(&dmin_bits, blk + 2, 2);
        const float d    = f16_to_f32_fast(d_bits);
        const float dmin = f16_to_f32_fast(dmin_bits);
        const uint8_t* scales = blk + 4;
        const uint8_t* qs     = blk + 16;
        const float*   ap     = a_row + b * 256;

        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
            if (is < 4) {
                sc1 = scales[is] & 63;     m1 = scales[is + 4] & 63;
                sc2 = scales[is + 1] & 63; m2 = scales[is + 5] & 63;
            } else {
                sc1 = static_cast<uint8_t>((scales[is + 4] & 0x0F) | ((scales[is - 4] >> 6) << 4));
                m1  = static_cast<uint8_t>((scales[is + 4] >> 4)   | ((scales[is] >> 6) << 4));
                sc2 = static_cast<uint8_t>((scales[is + 5] & 0x0F) | ((scales[is - 3] >> 6) << 4));
                m2  = static_cast<uint8_t>((scales[is + 5] >> 4)   | ((scales[is + 1] >> 6) << 4));
            }
            const float d1  = d * static_cast<float>(sc1);
            const float dm1 = dmin * static_cast<float>(m1);
            const float d2  = d * static_cast<float>(sc2);
            const float dm2 = dmin * static_cast<float>(m2);
            const uint8_t* q = qs + (j / 2);

            __m256 acc_s1 = _mm256_setzero_ps();
            __m256 acc_s2 = _mm256_setzero_ps();
            __m256 acc_a1 = _mm256_setzero_ps();
            __m256 acc_a2 = _mm256_setzero_ps();

            for (int l = 0; l < 32; l += 8) {
                const __m128i q8  = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + l));
                const __m256i q32 = _mm256_cvtepu8_epi32(q8);
                const __m256  qf1 = _mm256_cvtepi32_ps(_mm256_and_si256(q32, mask_lo));
                const __m256  qf2 = _mm256_cvtepi32_ps(_mm256_srli_epi32(q32, 4));
                const __m256  av1 = _mm256_loadu_ps(ap + j + l);
                const __m256  av2 = _mm256_loadu_ps(ap + j + l + 32);

                acc_s1 = _mm256_fmadd_ps(av1, qf1, acc_s1);
                acc_a1 = _mm256_add_ps(acc_a1, av1);
                acc_s2 = _mm256_fmadd_ps(av2, qf2, acc_s2);
                acc_a2 = _mm256_add_ps(acc_a2, av2);
            }
            sum += (d1 * hsum_avx2(acc_s1) - dm1 * hsum_avx2(acc_a1))
                 + (d2 * hsum_avx2(acc_s2) - dm2 * hsum_avx2(acc_a2));
            is += 2;
        }
    }
    _mm256_zeroupper();
    return sum;
}

F1UX_TARGET_AVX2
float q6_k_row_dot_avx2(const float* a_row, const uint8_t* b_row, int64_t nb) {
    float sum = 0.0f;
    const __m256i mask_lo4 = _mm256_set1_epi32(0x0F);
    const __m256i mask_lo2 = _mm256_set1_epi32(0x03);
    const __m256i bias32   = _mm256_set1_epi32(32);

    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = b_row + b * 210;
        const uint8_t* ql  = blk;
        const uint8_t* qh  = blk + 128;
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk + 208, 2);
        const float d = f16_to_f32_fast(d_bits);
        const float* ap = a_row + b * 256;

        float bsum = 0.0f;
        for (int h = 0; h < 256; h += 128) {
            const float* ap_h = ap + h;
            for (int is = 0; is < 2; ++is) {
                const int l_base = is * 16;
                __m256 a1 = _mm256_setzero_ps();
                __m256 a2 = _mm256_setzero_ps();
                __m256 a3 = _mm256_setzero_ps();
                __m256 a4 = _mm256_setzero_ps();

                for (int off = 0; off < 16; off += 8) {
                    const int l = l_base + off;
                    const __m256i ql0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l)));
                    const __m256i ql3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(ql + l + 32)));
                    const __m256i qh0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(qh + l)));

                    const __m256i q1i = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql0, mask_lo4), _mm256_slli_epi32(_mm256_and_si256(qh0, mask_lo2), 4)), bias32);
                    const __m256i q2i = _mm256_sub_epi32(_mm256_or_si256(_mm256_and_si256(ql3, mask_lo4), _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 2), mask_lo2), 4)), bias32);
                    const __m256i q3i = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql0, 4),       _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 4), mask_lo2), 4)), bias32);
                    const __m256i q4i = _mm256_sub_epi32(_mm256_or_si256(_mm256_srli_epi32(ql3, 4),       _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(qh0, 6), mask_lo2), 4)), bias32);

                    a1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap_h + l + 0),  _mm256_cvtepi32_ps(q1i), a1);
                    a2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap_h + l + 32), _mm256_cvtepi32_ps(q2i), a2);
                    a3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap_h + l + 64), _mm256_cvtepi32_ps(q3i), a3);
                    a4 = _mm256_fmadd_ps(_mm256_loadu_ps(ap_h + l + 96), _mm256_cvtepi32_ps(q4i), a4);
                }

                bsum += static_cast<float>(sc[is + 0]) * hsum_avx2(a1)
                      + static_cast<float>(sc[is + 2]) * hsum_avx2(a2)
                      + static_cast<float>(sc[is + 4]) * hsum_avx2(a3)
                      + static_cast<float>(sc[is + 6]) * hsum_avx2(a4);
            }
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    _mm256_zeroupper();
    return sum;
}
#endif

} // namespace

extern "C" {

F1uxTensor* f1ux_dequant_q8_0(const void* data, int64_t byte_len, int64_t rows, int64_t cols) {
    if (!data || rows <= 0 || cols <= 0 || (cols % 32) != 0) return nullptr;
    const int64_t row_bytes = (cols / 32) * 34;
    if (byte_len < rows * row_bytes) return nullptr;
    F1uxTensor* out = f1ux_tensor_create_2d(rows, cols);
    if (!out) return nullptr;
    const auto* src = static_cast<const uint8_t*>(data);
    for (int64_t r = 0; r < rows; ++r) {
        dequant_row_q8_0(src + r * row_bytes, out->data + r * cols, cols);
    }
    return out;
}

F1uxTensor* f1ux_dequant_q4_k(const void* data, int64_t byte_len, int64_t rows, int64_t cols) {
    if (!data || rows <= 0 || cols <= 0 || (cols % 256) != 0) return nullptr;
    const int64_t row_bytes = (cols / 256) * 144;
    if (byte_len < rows * row_bytes) return nullptr;
    F1uxTensor* out = f1ux_tensor_create_2d(rows, cols);
    if (!out) return nullptr;
    const auto* src = static_cast<const uint8_t*>(data);
    for (int64_t r = 0; r < rows; ++r) {
        dequant_row_q4_k(src + r * row_bytes, out->data + r * cols, cols);
    }
    return out;
}

F1uxTensor* f1ux_matmul_q8_0(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features) {
    if (!is_valid_f32_tensor(a) || a->ndim != 2 || !b_data || out_features <= 0) return nullptr;
    const int64_t M = a->shape[0];
    const int64_t K = a->shape[1];
    if ((K % 32) != 0) return nullptr;
    const int64_t nb = K / 32;
    const int64_t row_bytes = nb * 34;
    if (b_bytes < out_features * row_bytes) return nullptr;

    /* On CUDA: run directly on compressed VRAM-cached weights (no F32 unpack!) */
    const int dev = g_active_device.load(std::memory_order_relaxed);
    if (dev == F1UX_DEVICE_CUDA) {
        F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
        if (out) {
            if (g_cuda.matmul_quant(0, a->data, b_data, static_cast<size_t>(b_bytes),
                                    out->data, M, K, out_features, nb)) {
                return out;
            }
            f1ux_tensor_destroy(out);
        }
    }
    if (dev == F1UX_DEVICE_ROCM) {
        F1uxTensor* b_f32 = f1ux_dequant_q8_0(b_data, b_bytes, out_features, K);
        if (b_f32) {
            F1uxTensor* b_t = f1ux_tensor_transpose_new(b_f32);
            f1ux_tensor_destroy(b_f32);
            if (b_t) {
                F1uxTensor* res = f1ux_matmul_new(a, b_t);
                f1ux_tensor_destroy(b_t);
                if (res) return res;
            }
        }
    }

    F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
    if (!out) return nullptr;
    const auto* b_src = static_cast<const uint8_t*>(b_data);
#if F1UX_ARCH_X86
    const bool use_avx2 = (get_simd_tier() == kSimdAvx2Fma);
#else
    const bool use_avx2 = false;
#endif

    get_ml_pool().parallel_for(out_features, [&](int64_t n_start, int64_t n_end) {
        for (int64_t m = 0; m < M; ++m) {
            const float* a_row = a->data + m * K;
            float* c_row = out->data + m * out_features;
            for (int64_t n = n_start; n < n_end; ++n) {
                const uint8_t* b_row = b_src + n * row_bytes;
#if F1UX_ARCH_X86
                if (use_avx2) {
                    c_row[n] = q8_0_row_dot_avx2(a_row, b_row, nb);
                    continue;
                }
#endif
                float sum = 0.0f;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = b_row + b * 34;
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk, 2);
                    const float d = f16_to_f32(d_bits);
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    const float* ap = a_row + b * 32;
                    float bsum = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        bsum += ap[i] * static_cast<float>(qs[i]);
                    }
                    sum += d * bsum;
                }
                c_row[n] = sum;
            }
        }
    });
    return out;
}

F1uxTensor* f1ux_matmul_q4_k(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features) {
    if (!is_valid_f32_tensor(a) || a->ndim != 2 || !b_data || out_features <= 0) return nullptr;
    const int64_t M = a->shape[0];
    const int64_t K = a->shape[1];
    if ((K % 256) != 0) return nullptr;
    const int64_t nb = K / 256;
    const int64_t row_bytes = nb * 144;
    if (b_bytes < out_features * row_bytes) return nullptr;

    const int dev = g_active_device.load(std::memory_order_relaxed);
    if (dev == F1UX_DEVICE_CUDA) {
        F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
        if (out) {
            if (g_cuda.matmul_quant(1, a->data, b_data, static_cast<size_t>(b_bytes),
                                    out->data, M, K, out_features, nb)) {
                return out;
            }
            f1ux_tensor_destroy(out);
        }
    }
    if (dev == F1UX_DEVICE_ROCM) {
        F1uxTensor* b_f32 = f1ux_dequant_q4_k(b_data, b_bytes, out_features, K);
        if (b_f32) {
            F1uxTensor* b_t = f1ux_tensor_transpose_new(b_f32);
            f1ux_tensor_destroy(b_f32);
            if (b_t) {
                F1uxTensor* res = f1ux_matmul_new(a, b_t);
                f1ux_tensor_destroy(b_t);
                if (res) return res;
            }
        }
    }

    F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
    if (!out) return nullptr;
    const auto* b_src = static_cast<const uint8_t*>(b_data);
#if F1UX_ARCH_X86
    const bool use_avx2 = (get_simd_tier() == kSimdAvx2Fma);
#else
    const bool use_avx2 = false;
#endif

    get_ml_pool().parallel_for(out_features, [&](int64_t n_start, int64_t n_end) {
        for (int64_t m = 0; m < M; ++m) {
            const float* a_row = a->data + m * K;
            float* c_row = out->data + m * out_features;
            for (int64_t n = n_start; n < n_end; ++n) {
                const uint8_t* b_row = b_src + n * row_bytes;
#if F1UX_ARCH_X86
                if (use_avx2) {
                    c_row[n] = q4_k_row_dot_avx2(a_row, b_row, nb);
                    continue;
                }
#endif
                float sum = 0.0f;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = b_row + b * 144;
                    uint16_t d_bits = 0, dmin_bits = 0;
                    std::memcpy(&d_bits, blk, 2);
                    std::memcpy(&dmin_bits, blk + 2, 2);
                    const float d    = f16_to_f32(d_bits);
                    const float dmin = f16_to_f32(dmin_bits);
                    const uint8_t* scales = blk + 4;
                    const uint8_t* qs     = blk + 16;
                    const float*   ap     = a_row + b * 256;

                    int is = 0;
                    for (int j = 0; j < 256; j += 64) {
                        uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                        get_scale_min_k4(is + 0, scales, &sc1, &m1);
                        get_scale_min_k4(is + 1, scales, &sc2, &m2);
                        const float d1  = d * static_cast<float>(sc1);
                        const float dm1 = dmin * static_cast<float>(m1);
                        const float d2  = d * static_cast<float>(sc2);
                        const float dm2 = dmin * static_cast<float>(m2);
                        const uint8_t* q = qs + (j / 2);
                        float s1 = 0.0f, s2 = 0.0f, a1_sum = 0.0f, a2_sum = 0.0f;
                        for (int l = 0; l < 32; ++l) {
                            const float av1 = ap[j + l];
                            const float av2 = ap[j + l + 32];
                            s1     += av1 * static_cast<float>(q[l] & 0x0F);
                            a1_sum += av1;
                            s2     += av2 * static_cast<float>(q[l] >> 4);
                            a2_sum += av2;
                        }
                        sum += (d1 * s1 - dm1 * a1_sum) + (d2 * s2 - dm2 * a2_sum);
                        is += 2;
                    }
                }
                c_row[n] = sum;
            }
        }
    });
    return out;
}

/* ============================================================================
 * Quantized Q6_K (210B / 256 elems: ql[128], qh[64], scales[16], d fp16)
 * ============================================================================ */

static void dequant_row_q6_k(const uint8_t* src, float* dst, int64_t k) {
    const int64_t nb = k / 256;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * 210;
        const uint8_t* ql  = blk;
        const uint8_t* qh  = blk + 128;
        const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, blk + 208, 2);
        const float d = f16_to_f32(d_bits);

        float* y = dst + b * 256;
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0]  = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

F1uxTensor* f1ux_dequant_q6_k(const void* data, int64_t byte_len, int64_t rows, int64_t cols) {
    if (!data || rows <= 0 || cols <= 0 || (cols % 256) != 0) return nullptr;
    const int64_t row_bytes = (cols / 256) * 210;
    if (byte_len < rows * row_bytes) return nullptr;
    F1uxTensor* out = f1ux_tensor_create_2d(rows, cols);
    if (!out) return nullptr;
    const auto* src = static_cast<const uint8_t*>(data);
    for (int64_t r = 0; r < rows; ++r) {
        dequant_row_q6_k(src + r * row_bytes, out->data + r * cols, cols);
    }
    return out;
}

F1uxTensor* f1ux_matmul_q6_k(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features) {
    if (!is_valid_f32_tensor(a) || a->ndim != 2 || !b_data || out_features <= 0) return nullptr;
    const int64_t M = a->shape[0];
    const int64_t K = a->shape[1];
    if ((K % 256) != 0) return nullptr;
    const int64_t nb = K / 256;
    const int64_t row_bytes = nb * 210;
    if (b_bytes < out_features * row_bytes) return nullptr;

    const int dev = g_active_device.load(std::memory_order_relaxed);
    if (dev == F1UX_DEVICE_CUDA) {
        F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
        if (out) {
            if (g_cuda.matmul_quant(2, a->data, b_data, static_cast<size_t>(b_bytes),
                                    out->data, M, K, out_features, nb)) {
                return out;
            }
            f1ux_tensor_destroy(out);
        }
    }
    if (dev == F1UX_DEVICE_ROCM) {
        F1uxTensor* b_f32 = f1ux_dequant_q6_k(b_data, b_bytes, out_features, K);
        if (b_f32) {
            F1uxTensor* b_t = f1ux_tensor_transpose_new(b_f32);
            f1ux_tensor_destroy(b_f32);
            if (b_t) {
                F1uxTensor* res = f1ux_matmul_new(a, b_t);
                f1ux_tensor_destroy(b_t);
                if (res) return res;
            }
        }
    }

    F1uxTensor* out = f1ux_tensor_create_2d(M, out_features);
    if (!out) return nullptr;
    const auto* b_src = static_cast<const uint8_t*>(b_data);
#if F1UX_ARCH_X86
    const bool use_avx2 = (get_simd_tier() == kSimdAvx2Fma);
#else
    const bool use_avx2 = false;
#endif

    get_ml_pool().parallel_for(out_features, [&](int64_t n_start, int64_t n_end) {
        for (int64_t m = 0; m < M; ++m) {
            const float* a_row = a->data + m * K;
            float* c_row = out->data + m * out_features;
            for (int64_t n = n_start; n < n_end; ++n) {
                const uint8_t* b_row = b_src + n * row_bytes;
#if F1UX_ARCH_X86
                if (use_avx2) {
                    c_row[n] = q6_k_row_dot_avx2(a_row, b_row, nb);
                    continue;
                }
#endif
                float sum = 0.0f;
                for (int64_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = b_row + b * 210;
                    const uint8_t* ql  = blk;
                    const uint8_t* qh  = blk + 128;
                    const int8_t*  sc  = reinterpret_cast<const int8_t*>(blk + 192);
                    uint16_t d_bits = 0;
                    std::memcpy(&d_bits, blk + 208, 2);
                    const float d = f16_to_f32(d_bits);
                    const float* ap = a_row + b * 256;

                    float bsum = 0.0f;
                    for (int h = 0; h < 256; h += 128) {
                        const float* ap_h = ap + h;
                        for (int l = 0; l < 32; ++l) {
                            const int is = l / 16;
                            const int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                            const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                            const int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                            const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                            bsum += ap_h[l + 0]  * static_cast<float>(sc[is + 0]) * static_cast<float>(q1)
                                  + ap_h[l + 32] * static_cast<float>(sc[is + 2]) * static_cast<float>(q2)
                                  + ap_h[l + 64] * static_cast<float>(sc[is + 4]) * static_cast<float>(q3)
                                  + ap_h[l + 96] * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
                        }
                        ql += 64;
                        qh += 32;
                        sc += 8;
                    }
                    sum += d * bsum;
                }
                c_row[n] = sum;
            }
        }
    });
    return out;
}

} // extern "C"
