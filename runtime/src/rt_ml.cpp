#include "f1ux_runtime.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>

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
                        int64_t M, int64_t K, int64_t N) {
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

} // extern "C"
