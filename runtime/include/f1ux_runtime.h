#ifndef F1UX_RUNTIME_H
#define F1UX_RUNTIME_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifndef F1UX_API
    #define F1UX_API
#endif

#if defined(__cplusplus)
    #define F1UX_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
    #define F1UX_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
    #define F1UX_STATIC_ASSERT(cond, msg)
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * 1. Встроенные базовые типы F1ux (ABI-совместимы с C11 и x86-64 бэкендом)
 * ============================================================================ */

#define F1UX_SIMD_ALIGN      32
#define F1UX_CACHELINE_ALIGN 64
#define F1UX_TENSOR_MAX_DIMS 8

typedef struct F1uxStr {
    const char* data;
    int64_t     len;
} F1uxStr;

typedef struct F1uxVec2 {
    float x;
    float y;
} F1uxVec2;

typedef struct F1uxVec3 {
    float x;
    float y;
    float z;
} F1uxVec3;

typedef struct F1uxVec4 {
    float x;
    float y;
    float z;
    float w;
} F1uxVec4;

/* Матрица 4x4 в column-major формате */
typedef struct F1uxMat4 {
    float m[16];
} F1uxMat4;

typedef struct F1uxColor {
    float r;
    float g;
    float b;
    float a;
} F1uxColor;

typedef enum F1uxDType {
    F1UX_DTYPE_F32 = 0,
    F1UX_DTYPE_F64 = 1,
    F1UX_DTYPE_I32 = 2,
    F1UX_DTYPE_I64 = 3
} F1uxDType;

typedef struct F1uxTensor {
    float*             data;                /* Буфер выровнен по границе 32 байта (AVX2) */
    int64_t            ndim;                /* Число осей (1..F1UX_TENSOR_MAX_DIMS) */
    int64_t            shape[F1UX_TENSOR_MAX_DIMS];    /* Размеры по осям */
    int64_t            strides[F1UX_TENSOR_MAX_DIMS];  /* Шаги в элементах */
    int64_t            numel;               /* Общее число элементов */
    int32_t            dtype;               /* F1uxDType */
    int32_t            owns_data;           /* 1 — память принадлежит дескриптору, 0 — арена/view */
    struct F1uxTensor* grad;                /* Ленивый буфер градиентов (nullptr если не требуется) */
    uint64_t           gpu_ptr;             /* Резидентный адрес в VRAM (0 если не выделен) */
    int32_t            gpu_state;           /* 0=cpu_only, 1=gpu_valid, 2=both_valid */
    int32_t            _pad_gpu;
    int64_t            offset;              /* Смещение view в элементах от базового буфера */
} F1uxTensor;

F1UX_STATIC_ASSERT(sizeof(F1uxStr) == 16,    "F1uxStr must be 16 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxVec2) == 8,    "F1uxVec2 must be 8 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxVec3) == 12,   "F1uxVec3 must be 12 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxVec4) == 16,   "F1uxVec4 must be 16 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxMat4) == 64,   "F1uxMat4 must be 64 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxColor) == 16,  "F1uxColor must be 16 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxTensor) == 192,"F1uxTensor must be 192 bytes");

/* ============================================================================
 * 2. rt_mem: Линейный арена-аллокатор и выровненное выделение памяти
 * ============================================================================ */

typedef struct F1uxArenaBlock {
    uint8_t*               base;
    size_t                 capacity;
    size_t                 offset;
    struct F1uxArenaBlock* next;
} F1uxArenaBlock;

typedef struct F1uxArena {
    F1uxArenaBlock* head;
    F1uxArenaBlock* current;
    size_t          default_block_size;
    size_t          total_capacity;
    size_t          total_used;
} F1uxArena;

F1UX_API void*      f1ux_aligned_alloc(size_t size, size_t alignment);
F1UX_API void       f1ux_aligned_free(void* ptr);

F1UX_API F1uxArena* f1ux_arena_create(size_t capacity_bytes);
F1UX_API void*      f1ux_arena_alloc_aligned(F1uxArena* arena, size_t size, size_t alignment);
F1UX_API void*      f1ux_arena_alloc(F1uxArena* arena, size_t size);
F1UX_API void*      f1ux_arena_alloc_zeroed(F1uxArena* arena, size_t size, size_t alignment);
F1UX_API void       f1ux_arena_reset(F1uxArena* arena);
F1UX_API void       f1ux_arena_destroy(F1uxArena* arena);
F1UX_API size_t     f1ux_arena_used(const F1uxArena* arena);
F1UX_API size_t     f1ux_arena_capacity(const F1uxArena* arena);

/* ============================================================================
 * 3. rt_ml: Тензоры ИИ и векторизованные AVX2 / FMA операции
 * ============================================================================ */

F1UX_API F1uxTensor* f1ux_tensor_create(int64_t ndim, const int64_t* shape);
F1UX_API F1uxTensor* f1ux_tensor_create_arena(F1uxArena* arena, int64_t ndim, const int64_t* shape);
F1UX_API F1uxTensor* f1ux_tensor_create_1d(int64_t d0);
F1UX_API F1uxTensor* f1ux_tensor_create_2d(int64_t d0, int64_t d1);
F1UX_API F1uxTensor* f1ux_tensor_create_3d(int64_t d0, int64_t d1, int64_t d2);
F1UX_API F1uxTensor* f1ux_tensor_create_4d(int64_t d0, int64_t d1, int64_t d2, int64_t d3);
F1UX_API F1uxTensor* f1ux_tensor_from_data(int64_t ndim, const int64_t* shape, const float* src_data);
F1UX_API void        f1ux_tensor_destroy(F1uxTensor* tensor);

F1UX_API F1uxTensor* f1ux_zeros(int64_t ndim, const int64_t* shape);
F1UX_API F1uxTensor* f1ux_zeros_2d(int64_t rows, int64_t cols);
F1UX_API F1uxTensor* f1ux_randn(int64_t ndim, const int64_t* shape);
F1UX_API F1uxTensor* f1ux_randn_2d(int64_t rows, int64_t cols);

F1UX_API void        f1ux_tensor_fill_zeros(F1uxTensor* tensor);
F1UX_API void        f1ux_tensor_fill_randn(F1uxTensor* tensor);
F1UX_API void        f1ux_ml_seed(uint64_t seed);

F1UX_API void        f1ux_matmul(const F1uxTensor* a, const F1uxTensor* b, F1uxTensor* out);
F1UX_API F1uxTensor* f1ux_matmul_new(const F1uxTensor* a, const F1uxTensor* b);
F1UX_API void        f1ux_tensor_add(const F1uxTensor* a, const F1uxTensor* b, F1uxTensor* out);
F1UX_API void        f1ux_relu(const F1uxTensor* in, F1uxTensor* out);
F1UX_API void        f1ux_tensor_scale(const F1uxTensor* in, float scale, F1uxTensor* out);
F1UX_API void        f1ux_softmax(const F1uxTensor* in, F1uxTensor* out);
F1UX_API float       f1ux_tensor_dot(const F1uxTensor* a, const F1uxTensor* b);
F1UX_API float       f1ux_tensor_sum(const F1uxTensor* tensor);

F1UX_API float       f1ux_tensor_get(const F1uxTensor* tensor, int64_t index);
F1UX_API void        f1ux_tensor_set(F1uxTensor* tensor, int64_t index, float value);
F1UX_API float       f1ux_tensor_get_2d(const F1uxTensor* tensor, int64_t row, int64_t col);
F1UX_API void        f1ux_tensor_set_2d(F1uxTensor* tensor, int64_t row, int64_t col, float value);
F1UX_API void        f1ux_tensor_print(const F1uxTensor* tensor);

typedef enum F1uxDevice {
    F1UX_DEVICE_CPU  = 0,
    F1UX_DEVICE_CUDA = 1,
    F1UX_DEVICE_ROCM = 2
} F1uxDevice;

F1UX_API bool        f1ux_ml_has_cuda(void);
F1UX_API bool        f1ux_ml_has_rocm(void);
F1UX_API bool        f1ux_ml_set_device(const char* device_name);
F1UX_API F1uxStr     f1ux_ml_device(void);

/* Transformer / LLM primitives */
F1UX_API F1uxTensor* f1ux_tensor_add_new(const F1uxTensor* a, const F1uxTensor* b);
F1UX_API F1uxTensor* f1ux_tensor_mul_new(const F1uxTensor* a, const F1uxTensor* b);
F1UX_API F1uxTensor* f1ux_tensor_scale_new(const F1uxTensor* a, float scale);
F1UX_API F1uxTensor* f1ux_tensor_transpose_new(const F1uxTensor* a);
F1UX_API F1uxTensor* f1ux_silu_new(const F1uxTensor* a);
F1UX_API F1uxTensor* f1ux_rms_norm_new(const F1uxTensor* x, const F1uxTensor* weight, float eps);
F1UX_API F1uxTensor* f1ux_softmax_rows_new(const F1uxTensor* a);
F1UX_API F1uxTensor* f1ux_rope_new(const F1uxTensor* x, int64_t pos, float theta);
F1UX_API F1uxTensor* f1ux_rope_neox_new(const F1uxTensor* x, int64_t pos, float theta);
F1UX_API F1uxTensor* f1ux_embedding_new(const F1uxTensor* table, int64_t token_id);
F1UX_API int64_t     f1ux_tensor_argmax(const F1uxTensor* a);
F1UX_API F1uxTensor* f1ux_tensor_reshape_2d(const F1uxTensor* a, int64_t rows, int64_t cols);
F1UX_API F1uxTensor* f1ux_load_safetensors(const char* path, const char* tensor_name);

/* Quantized blocks (GGUF Q8_0 / Q4_K / Q6_K): dequantize & fused matmul */
F1UX_API F1uxTensor* f1ux_dequant_q8_0(const void* data, int64_t byte_len, int64_t rows, int64_t cols);
F1UX_API F1uxTensor* f1ux_dequant_q4_k(const void* data, int64_t byte_len, int64_t rows, int64_t cols);
F1UX_API F1uxTensor* f1ux_dequant_q6_k(const void* data, int64_t byte_len, int64_t rows, int64_t cols);
F1UX_API F1uxTensor* f1ux_matmul_q8_0(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features);
F1UX_API F1uxTensor* f1ux_matmul_q4_k(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features);
F1UX_API F1uxTensor* f1ux_matmul_q6_k(const F1uxTensor* a, const void* b_data, int64_t b_bytes, int64_t out_features);

/* KV-cache, Grouped-Query Attention & Byte-level BPE Tokenizer */
F1UX_API void        f1ux_kv_cache_update(F1uxTensor* cache, int64_t pos, const F1uxTensor* vec);
F1UX_API F1uxTensor* f1ux_attention_step(const F1uxTensor* q,
                                         const F1uxTensor* k_cache,
                                         const F1uxTensor* v_cache,
                                         int64_t pos,
                                         int64_t num_q_heads,
                                         int64_t num_kv_heads,
                                         int64_t head_dim);

/* Training API: Gradients, Backward Kernels, Losses, Optimizers, Init, Checkpoints */
F1UX_API F1uxTensor* f1ux_tensor_grad(F1uxTensor* tensor);
F1UX_API void        f1ux_tensor_zero_grad(F1uxTensor* tensor);
F1UX_API F1uxTensor* f1ux_gelu_new(const F1uxTensor* a);

F1UX_API void        f1ux_matmul_backward(const F1uxTensor* a, const F1uxTensor* b,
                                          const F1uxTensor* d_out, F1uxTensor* d_a, F1uxTensor* d_b);
F1UX_API void        f1ux_add_backward(const F1uxTensor* d_out, F1uxTensor* d_a, F1uxTensor* d_b);
F1UX_API void        f1ux_bias_add_backward(const F1uxTensor* d_out, F1uxTensor* d_bias);
F1UX_API void        f1ux_relu_backward(const F1uxTensor* x, const F1uxTensor* d_out, F1uxTensor* d_in);
F1UX_API void        f1ux_gelu_backward(const F1uxTensor* x, const F1uxTensor* d_out, F1uxTensor* d_in);
F1UX_API void        f1ux_silu_backward(const F1uxTensor* x, const F1uxTensor* d_out, F1uxTensor* d_in);
F1UX_API void        f1ux_softmax_backward(const F1uxTensor* probs, const F1uxTensor* d_out, F1uxTensor* d_in);
F1UX_API void        f1ux_rmsnorm_backward(const F1uxTensor* x, const F1uxTensor* weight,
                                           const F1uxTensor* d_out, float eps,
                                           F1uxTensor* d_x, F1uxTensor* d_weight);
F1UX_API void        f1ux_embedding_backward(const F1uxTensor* d_out, int64_t token_id, F1uxTensor* d_table);
F1UX_API void        f1ux_embedding_backward_batch(const F1uxTensor* d_out, const int64_t* token_ids,
                                                   int64_t num_tokens, F1uxTensor* d_table);

F1UX_API float       f1ux_mse_loss(const F1uxTensor* pred, const F1uxTensor* target);
F1UX_API void        f1ux_mse_loss_backward(const F1uxTensor* pred, const F1uxTensor* target, F1uxTensor* d_pred);
F1UX_API float       f1ux_cross_entropy_loss(const F1uxTensor* logits, const int64_t* targets, int64_t num_targets);
F1UX_API void        f1ux_cross_entropy_loss_backward(const F1uxTensor* logits, const int64_t* targets,
                                                      int64_t num_targets, F1uxTensor* d_logits);

F1UX_API void*       f1ux_sgd_create(float lr, float momentum);
F1UX_API void        f1ux_sgd_step(void* opt, F1uxTensor* const* params, int64_t num_params);
F1UX_API void        f1ux_sgd_set_lr(void* opt, float lr);
F1UX_API void        f1ux_sgd_destroy(void* opt);

F1UX_API void*       f1ux_adamw_create(float lr, float beta1, float beta2, float eps, float weight_decay);
F1UX_API void        f1ux_adamw_step(void* opt, F1uxTensor* const* params, int64_t num_params);
F1UX_API void        f1ux_adamw_set_lr(void* opt, float lr);
F1UX_API void        f1ux_adamw_destroy(void* opt);

F1UX_API float       f1ux_clip_grad_norm(F1uxTensor* const* params, int64_t num_params, float max_norm);
F1UX_API float       f1ux_cosine_annealing_lr(int64_t step, int64_t total_steps, float max_lr, float min_lr);

F1UX_API void        f1ux_xavier_uniform(F1uxTensor* tensor, int64_t fan_in, int64_t fan_out);
F1UX_API void        f1ux_kaiming_normal(F1uxTensor* tensor, int64_t fan_in);
F1UX_API bool        f1ux_save_safetensors(const char* path, const F1uxStr* names,
                                           F1uxTensor* const* tensors, int64_t count);
F1UX_API bool        f1ux_load_safetensors_into(const char* path, const char* tensor_name, F1uxTensor* dst);

/* Zero-alloc In-place / Destination-passing API & GPU Sync */
F1UX_API void        f1ux_rms_norm_into(const F1uxTensor* x, const F1uxTensor* weight, float eps, F1uxTensor* out);
F1UX_API void        f1ux_silu_inplace(F1uxTensor* x);
F1UX_API void        f1ux_silu_mul_into(const F1uxTensor* gate, const F1uxTensor* up, F1uxTensor* out);
F1UX_API void        f1ux_tensor_add_inplace(F1uxTensor* a, const F1uxTensor* b);
F1UX_API void        f1ux_tensor_mul_inplace(F1uxTensor* a, const F1uxTensor* b);
F1UX_API void        f1ux_rope_inplace(F1uxTensor* x, int64_t pos, float theta);
F1UX_API void        f1ux_rope_neox_inplace(F1uxTensor* x, int64_t pos, float theta);
F1UX_API void        f1ux_softmax_rows_inplace(F1uxTensor* x);
F1UX_API void        f1ux_matmul_q8_0_into(const F1uxTensor* a, const void* b_data, int64_t b_bytes,
                                           int64_t out_features, F1uxTensor* out);
F1UX_API void        f1ux_matmul_q4_k_into(const F1uxTensor* a, const void* b_data, int64_t b_bytes,
                                           int64_t out_features, F1uxTensor* out);
F1UX_API void        f1ux_matmul_q6_k_into(const F1uxTensor* a, const void* b_data, int64_t b_bytes,
                                           int64_t out_features, F1uxTensor* out);
F1UX_API void        f1ux_attention_step_into(const F1uxTensor* q, const F1uxTensor* k_cache, const F1uxTensor* v_cache,
                                              int64_t pos, int64_t num_q_heads, int64_t num_kv_heads,
                                              int64_t head_dim, F1uxTensor* out);
F1UX_API void        f1ux_ml_gpu_sync(void);
F1UX_API void        f1ux_ml_to_cpu(F1uxTensor* tensor);

/* Strided Zero-Copy Tensor Views */
F1UX_API bool        f1ux_tensor_is_contiguous(const F1uxTensor* tensor);
F1UX_API F1uxTensor* f1ux_tensor_slice(const F1uxTensor* tensor, int64_t dim, int64_t start, int64_t end);
F1UX_API F1uxTensor* f1ux_tensor_transpose_view(const F1uxTensor* tensor);
F1UX_API F1uxTensor* f1ux_tensor_reshape_view(const F1uxTensor* tensor, int64_t rows, int64_t cols);

/* ============================================================================
 * 4. rt_gfx: Sokol-окно, батч-рендерер 2D/UI, 3D-камера/меши и ввод
 * ============================================================================ */

typedef enum F1uxKey {
    F1UX_KEY_INVALID       = 0,
    F1UX_KEY_SPACE         = 32,
    F1UX_KEY_APOSTROPHE    = 39,
    F1UX_KEY_COMMA         = 44,
    F1UX_KEY_MINUS         = 45,
    F1UX_KEY_PERIOD        = 46,
    F1UX_KEY_SLASH         = 47,
    F1UX_KEY_0             = 48,
    F1UX_KEY_1             = 49,
    F1UX_KEY_2             = 50,
    F1UX_KEY_3             = 51,
    F1UX_KEY_4             = 52,
    F1UX_KEY_5             = 53,
    F1UX_KEY_6             = 54,
    F1UX_KEY_7             = 55,
    F1UX_KEY_8             = 56,
    F1UX_KEY_9             = 57,
    F1UX_KEY_SEMICOLON     = 59,
    F1UX_KEY_EQUAL         = 61,
    F1UX_KEY_A             = 65,
    F1UX_KEY_B             = 66,
    F1UX_KEY_C             = 67,
    F1UX_KEY_D             = 68,
    F1UX_KEY_E             = 69,
    F1UX_KEY_F             = 70,
    F1UX_KEY_G             = 71,
    F1UX_KEY_H             = 72,
    F1UX_KEY_I             = 73,
    F1UX_KEY_J             = 74,
    F1UX_KEY_K             = 75,
    F1UX_KEY_L             = 76,
    F1UX_KEY_M             = 77,
    F1UX_KEY_N             = 78,
    F1UX_KEY_O             = 79,
    F1UX_KEY_P             = 80,
    F1UX_KEY_Q             = 81,
    F1UX_KEY_R             = 82,
    F1UX_KEY_S             = 83,
    F1UX_KEY_T             = 84,
    F1UX_KEY_U             = 85,
    F1UX_KEY_V             = 86,
    F1UX_KEY_W             = 87,
    F1UX_KEY_X             = 88,
    F1UX_KEY_Y             = 89,
    F1UX_KEY_Z             = 90,
    F1UX_KEY_LEFT_BRACKET  = 91,
    F1UX_KEY_BACKSLASH     = 92,
    F1UX_KEY_RIGHT_BRACKET = 93,
    F1UX_KEY_GRAVE_ACCENT  = 96,
    F1UX_KEY_ESCAPE        = 256,
    F1UX_KEY_ENTER         = 257,
    F1UX_KEY_TAB           = 258,
    F1UX_KEY_BACKSPACE     = 259,
    F1UX_KEY_INSERT        = 260,
    F1UX_KEY_DELETE        = 261,
    F1UX_KEY_RIGHT         = 262,
    F1UX_KEY_LEFT          = 263,
    F1UX_KEY_DOWN          = 264,
    F1UX_KEY_UP            = 265,
    F1UX_KEY_PAGE_UP       = 266,
    F1UX_KEY_PAGE_DOWN     = 267,
    F1UX_KEY_HOME          = 268,
    F1UX_KEY_END           = 269,
    F1UX_KEY_F1            = 290,
    F1UX_KEY_F2            = 291,
    F1UX_KEY_F3            = 292,
    F1UX_KEY_F4            = 293,
    F1UX_KEY_F5            = 294,
    F1UX_KEY_F6            = 295,
    F1UX_KEY_F7            = 296,
    F1UX_KEY_F8            = 297,
    F1UX_KEY_F9            = 298,
    F1UX_KEY_F10           = 299,
    F1UX_KEY_F11           = 300,
    F1UX_KEY_F12           = 301,
    F1UX_KEY_LEFT_SHIFT    = 340,
    F1UX_KEY_LEFT_CONTROL  = 341,
    F1UX_KEY_LEFT_ALT      = 342,
    F1UX_KEY_LEFT_SUPER    = 343,
    F1UX_KEY_RIGHT_SHIFT   = 344,
    F1UX_KEY_RIGHT_CONTROL = 345,
    F1UX_KEY_RIGHT_ALT     = 346,
    F1UX_KEY_RIGHT_SUPER   = 347
} F1uxKey;

typedef enum F1uxMouseButton {
    F1UX_MOUSE_LEFT   = 0,
    F1UX_MOUSE_RIGHT  = 1,
    F1UX_MOUSE_MIDDLE = 2
} F1uxMouseButton;

typedef struct F1uxStyle {
    F1uxColor bg_color;
    F1uxColor panel_color;
    F1uxColor border_color;
    F1uxColor button_color;
    F1uxColor button_hover_color;
    F1uxColor button_active_color;
    F1uxColor slider_track_color;
    F1uxColor slider_fill_color;
    F1uxColor slider_knob_color;
    F1uxColor text_color;
    F1uxColor text_muted_color;
    float     border_radius;
    float     border_thickness;
    float     padding;
    float     item_spacing;
    float     font_size;
} F1uxStyle;

typedef struct F1uxCamera3D {
    F1uxVec3 position;
    F1uxVec3 target;
    F1uxVec3 up;
    float    fovy;
    float    near_plane;
    float    far_plane;
} F1uxCamera3D;

typedef F1uxCamera3D Camera3D;

typedef struct F1uxMeshVertex {
    F1uxVec3 position;
    F1uxVec3 normal;
    F1uxVec2 uv;
} F1uxMeshVertex;

typedef struct F1uxMesh {
    F1uxMeshVertex* vertices;
    uint32_t*       indices;
    int32_t         vertex_count;
    int32_t         index_count;
    uint32_t        gpu_vb;
    uint32_t        gpu_ib;
} F1uxMesh;

typedef void (*F1uxGfxCallback)(void* user_data);

typedef struct F1uxGfxConfig {
    int32_t         width;
    int32_t         height;
    const char*     title;
    int32_t         sample_count;
    bool            high_dpi;
    bool            vsync;
    F1uxGfxCallback init_cb;
    F1uxGfxCallback frame_cb;
    F1uxGfxCallback cleanup_cb;
    void*           user_data;
} F1uxGfxConfig;

/* Управление окном и циклом кадра */
F1UX_API void      f1ux_gfx_run(const F1uxGfxConfig* config);
F1UX_API void      f1ux_gfx_run_loop(int32_t width, int32_t height, const char* title,
                                     F1uxGfxCallback frame_cb, void* user_data);
F1UX_API void      f1ux_gfx_quit(void);
F1UX_API void      f1ux_gfx_set_vsync(bool enabled);
F1UX_API void*     f1ux_window_open(const char* title, int32_t width, int32_t height);
F1UX_API bool      f1ux_window_is_open(void* win);
F1UX_API void      f1ux_window_present(void* win);
F1UX_API void      f1ux_window_close(void* win);
F1UX_API void      f1ux_begin_frame(F1uxColor clear_color);
F1UX_API void      f1ux_end_frame(void);
F1UX_API int32_t   f1ux_screen_width(void);
F1UX_API int32_t   f1ux_screen_height(void);
F1UX_API float     f1ux_dpi_scale(void);
F1UX_API int32_t   f1ux_gfx_draw_calls(void);

/* Вспомогательные функции цвета и 4x4 матриц */
F1UX_API F1uxColor f1ux_color(float r, float g, float b, float a);
F1UX_API F1uxColor f1ux_color_rgb8(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
F1UX_API F1uxColor f1ux_color_hex(uint32_t rgba_hex);
F1UX_API F1uxMat4  f1ux_mat4_identity(void);
F1UX_API F1uxMat4  f1ux_mat4_mul(const F1uxMat4* a, const F1uxMat4* b);
F1UX_API F1uxMat4  f1ux_mat4_perspective(float fovy_deg, float aspect, float near_z, float far_z);
F1UX_API F1uxMat4  f1ux_mat4_look_at(F1uxVec3 eye, F1uxVec3 target, F1uxVec3 up);

/* 2D батч-рендерер (единый SDF + font-атлас батч) */
F1UX_API void      f1ux_draw_rect(float x, float y, float w, float h, F1uxColor color);
F1UX_API void      f1ux_draw_rect_rounded(float x, float y, float w, float h, float radius, F1uxColor color);
F1UX_API void      f1ux_draw_rect_outline(float x, float y, float w, float h,
                                          float thickness, float radius, F1uxColor color);
F1UX_API void      f1ux_draw_circle(float cx, float cy, float radius, F1uxColor color);
F1UX_API void      f1ux_draw_line(float x1, float y1, float x2, float y2, float thickness, F1uxColor color);
F1UX_API void      f1ux_draw_text(const char* text, float x, float y, float font_size, F1uxColor color);
F1UX_API float     f1ux_measure_text(const char* text, float font_size);
/* Рисование/измерение среза строки: не требует '\0', удобно для редакторов */
F1UX_API void      f1ux_draw_text_n(const char* text, int64_t len, float x, float y,
                                    float font_size, F1uxColor color);
F1UX_API float     f1ux_measure_text_n(const char* text, int64_t len, float font_size);
/* Срез большого буфера: text[start .. start+len) */
F1UX_API void      f1ux_draw_text_range(const char* text, int64_t start, int64_t len,
                                        float x, float y, float font_size, F1uxColor color);
/* Число как текст (без snprintf на стороне F1ux) */
F1UX_API void      f1ux_draw_number(int64_t value, float x, float y, float font_size, F1uxColor color);

/* Immediate Mode UI поверх общего 2D-батчера */
F1UX_API F1uxStyle f1ux_style_default(void);
F1UX_API void      f1ux_ui_set_style(const F1uxStyle* style);
F1UX_API F1uxStyle f1ux_ui_get_style(void);
F1UX_API void      f1ux_ui_begin_panel(const char* title, float x, float y, float w, float h);
F1UX_API void      f1ux_ui_end_panel(void);
F1UX_API bool      f1ux_ui_button(const char* label);
F1UX_API bool      f1ux_ui_slider(const char* label, float* value, float min_val, float max_val);
F1UX_API void      f1ux_ui_text(const char* text);

/* Двухпроходный UI Layout Engine и immediate-mode виджеты */
F1UX_API void      gfx_begin_row(float padding, float gap, float width, float height, F1uxColor bg_color);
F1UX_API void      gfx_end_row(void);
F1UX_API void      gfx_begin_col(float padding, float gap, float width, float height, F1uxColor bg_color);
F1UX_API void      gfx_end_col(void);
F1UX_API void      gfx_label(const char* text, float size, F1uxColor color);
F1UX_API bool      gfx_button(const char* id, const char* text);
F1UX_API bool      gfx_slider_float(const char* id, const char* label, float* value_ptr, float min_val, float max_val);
F1UX_API bool      gfx_slider_int(const char* id, const char* label, int32_t* value_ptr, int32_t min_val, int32_t max_val);
F1UX_API bool      gfx_checkbox(const char* id, const char* label, bool* checked_ptr);
F1UX_API void      gfx_progressbar(float progress, float height);
F1UX_API void      gfx_push_id(int64_t id);
F1UX_API void      gfx_pop_id(void);

/* 3D-графика и загрузка .obj мешей */
F1UX_API void      f1ux_begin_3d(const Camera3D* camera);
F1UX_API void      f1ux_end_3d(void);
F1UX_API void      f1ux_draw_cube(F1uxVec3 position, F1uxVec3 size, F1uxColor color);
F1UX_API void      f1ux_draw_cube_wires(F1uxVec3 position, F1uxVec3 size, F1uxColor color);
F1UX_API void      f1ux_draw_grid(int32_t slices, float spacing, F1uxColor color);
F1UX_API F1uxMesh* f1ux_load_obj(const char* path);
F1UX_API void      f1ux_unload_mesh(F1uxMesh* mesh);
F1UX_API void      f1ux_draw_mesh(const F1uxMesh* mesh, F1uxVec3 position,
                                  F1uxVec3 rotation_deg, F1uxVec3 scale, F1uxColor tint);

/* Время кадра и игровой ввод */
F1UX_API float     f1ux_delta_time(void);
F1UX_API double    f1ux_elapsed_time(void);
F1UX_API int32_t   f1ux_fps(void);
F1UX_API bool      f1ux_key_down(int32_t key);
F1UX_API bool      f1ux_key_pressed(int32_t key);
F1UX_API bool      f1ux_key_released(int32_t key);
/* Символы, набранные за последний кадр (UTF-8, без '\0'), пустая строка если ничего */
F1UX_API F1uxStr   f1ux_input_text(void);

/* TrueType-шрифт: path к .ttf, базовый размер растеризации (px). NULL при ошибке. */
F1UX_API void*     f1ux_font_load(const char* path, int32_t pixel_size);
F1UX_API void      f1ux_font_set(void* font);
F1UX_API bool      f1ux_font_ready(void* font);
/* Ширина пробела (для моноширинного = ширина любого глифа) в пикселях */
F1UX_API float     f1ux_font_space_width(float font_size);

/* Буфер обмена (UTF-8) */
F1UX_API void      f1ux_clipboard_set(const char* text, int64_t len);
F1UX_API F1uxStr   f1ux_clipboard_get(void);
F1UX_API bool      f1ux_mouse_button_down(int32_t button);
F1UX_API bool      f1ux_mouse_button_pressed(int32_t button);
F1UX_API F1uxVec2  f1ux_mouse_pos(void);
F1UX_API F1uxVec2  f1ux_mouse_delta(void);
F1UX_API float     f1ux_mouse_wheel(void);
F1UX_API void      f1ux_set_cursor_locked(bool locked);
F1UX_API bool      f1ux_is_cursor_locked(void);

/* ============================================================================
 * 5. rt_io: Вывод в консоль, операции со строками и файловый ввод-вывод
 * ============================================================================ */

typedef enum F1uxFileMode {
    F1UX_FILE_READ      = 0,
    F1UX_FILE_WRITE     = 1,
    F1UX_FILE_APPEND    = 2,
    F1UX_FILE_READ_BIN  = 3,
    F1UX_FILE_WRITE_BIN = 4
} F1uxFileMode;

typedef struct F1uxFile F1uxFile;

F1UX_API void      f1ux_print_str(F1uxStr s);
F1UX_API void      f1ux_println_str(F1uxStr s);
F1UX_API void      f1ux_print_cstr(const char* s);
F1UX_API void      f1ux_print_i64(int64_t value);
F1UX_API void      f1ux_print_f64(double value);
F1UX_API void      f1ux_print_bool(bool value);
F1UX_API void      f1ux_print_newline(void);

F1UX_API F1uxStr   f1ux_str_from_cstr(const char* cstr);
F1UX_API F1uxStr   f1ux_str_concat(F1uxArena* arena, F1uxStr a, F1uxStr b);
F1UX_API bool      f1ux_str_eq(F1uxStr a, F1uxStr b);

F1UX_API F1uxFile* f1ux_file_open(const char* path, F1uxFileMode mode);
F1UX_API void      f1ux_file_close(F1uxFile* file);
F1UX_API int64_t   f1ux_file_read(F1uxFile* file, void* buffer, int64_t size_bytes);
F1UX_API int64_t   f1ux_file_write(F1uxFile* file, const void* buffer, int64_t size_bytes);
F1UX_API int64_t   f1ux_file_size(F1uxFile* file);
F1UX_API bool      f1ux_file_seek(F1uxFile* file, int64_t offset, int32_t origin);
F1UX_API bool      f1ux_file_exists(const char* path);
F1UX_API F1uxStr   f1ux_read_entire_file(const char* path, F1uxArena* arena);
F1UX_API bool      f1ux_write_entire_file(const char* path, const void* data, int64_t size_bytes);
F1UX_API void      f1ux_free_file_str(F1uxStr s);

typedef struct F1uxMappedFile {
    const uint8_t* data;
    int64_t        size;
    void*          _impl_file;
    void*          _impl_map;
} F1uxMappedFile;

F1UX_API F1uxMappedFile* f1ux_mmap_open(const char* path);
F1UX_API void            f1ux_mmap_close(F1uxMappedFile* mf);
F1UX_API const void*     f1ux_mmap_data(const F1uxMappedFile* mf);
F1UX_API int64_t         f1ux_mmap_size(const F1uxMappedFile* mf);

/* Терминальный ввод (Python-style input + C++ cin-style token readers) */
F1UX_API F1uxStr   f1ux_io_input(const char* prompt);
F1UX_API F1uxStr   f1ux_io_input_word(const char* prompt);
F1UX_API int32_t   f1ux_io_input_i32(const char* prompt);
F1UX_API int64_t   f1ux_io_input_i64(const char* prompt);
F1UX_API float     f1ux_io_input_f32(const char* prompt);
F1UX_API double    f1ux_io_input_f64(const char* prompt);
F1UX_API bool      f1ux_io_has_next(void);

/* ============================================================================
 * 6. rt_thread, rt_net, rt_strings, rt_os (v1.1 Stdlib)
 * ============================================================================ */

typedef struct F1uxSlice {
    void*   data;
    int64_t len;
} F1uxSlice;

F1UX_API void*       f1ux_tokenizer_load(const char* path);
F1UX_API F1uxSlice   f1ux_tokenizer_encode(void* tok, const char* text, F1uxArena* arena);
F1UX_API F1uxStr     f1ux_tokenizer_decode(void* tok, int64_t token_id);

typedef void (*F1uxThreadFn)(void* arg);

F1UX_API void*     f1ux_thread_spawn(F1uxThreadFn fn, void* arg);
F1UX_API void      f1ux_thread_join(void* thread);
F1UX_API int32_t   f1ux_thread_cpu_count(void);
F1UX_API void      f1ux_thread_sleep_ms(int32_t ms);
F1UX_API void*     f1ux_mutex_create(void);
F1UX_API void      f1ux_mutex_lock(void* mutex);
F1UX_API void      f1ux_mutex_unlock(void* mutex);
F1UX_API void      f1ux_mutex_destroy(void* mutex);

F1UX_API int64_t   f1ux_net_tcp_connect(const char* host, int32_t port);
F1UX_API int64_t   f1ux_net_tcp_listen(int32_t port);
F1UX_API int64_t   f1ux_net_tcp_accept(int64_t server);
F1UX_API int32_t   f1ux_net_send(int64_t sock, const void* data, int64_t len);
F1UX_API int32_t   f1ux_net_recv(int64_t sock, void* buf, int64_t len);
F1UX_API void      f1ux_net_close(int64_t sock);

F1UX_API bool      f1ux_str_contains(F1uxStr s, F1uxStr sub);
F1UX_API bool      f1ux_str_starts_with(F1uxStr s, F1uxStr prefix);
F1UX_API F1uxStr   f1ux_str_trim(F1uxStr s);
F1UX_API F1uxSlice f1ux_str_split(F1uxStr s, F1uxStr delim, F1uxArena* arena);
F1UX_API int64_t   f1ux_str_parse_i64(F1uxStr s);
F1UX_API float     f1ux_str_parse_f32(F1uxStr s);
F1UX_API F1uxStr   f1ux_str_from_i64(int64_t val, F1uxArena* arena);
F1UX_API F1uxStr   f1ux_str_from_f32(float val, int32_t precision, F1uxArena* arena);
F1UX_API F1uxStr   f1ux_strings_concat(F1uxStr a, F1uxStr b, F1uxArena* arena);

F1UX_API F1uxSlice f1ux_os_args(void);
F1UX_API F1uxStr   f1ux_os_env(const char* name);
F1UX_API void      f1ux_os_exit(int32_t code);

/* Filesystem, HTTP(S) & Archive helpers (for package managers / tooling) */
F1UX_API bool      f1ux_io_mkdir(const char* path);
F1UX_API bool      f1ux_io_is_dir(const char* path);
F1UX_API bool      f1ux_io_remove(const char* path);
F1UX_API bool      f1ux_io_remove_tree(const char* path);
F1UX_API bool      f1ux_io_remove_tree_in(const char* root_dir, const char* path);
F1UX_API bool      f1ux_io_copy_file(const char* src, const char* dst);
F1UX_API F1uxSlice f1ux_io_list_dir(const char* path, F1uxArena* arena);
F1UX_API F1uxStr   f1ux_io_sha256(const char* path, F1uxArena* arena);
F1UX_API F1uxStr   f1ux_io_sha256_str(F1uxStr data, F1uxArena* arena);
F1UX_API F1uxStr   f1ux_last_error(void);
F1UX_API void      f1ux_set_last_error(const char* msg);

F1UX_API F1uxStr   f1ux_net_http_get(const char* url, F1uxArena* arena);
F1UX_API bool      f1ux_net_download_file(const char* url, const char* dest_path);

F1UX_API bool      f1ux_archive_extract(const char* archive_path, const char* dest_dir);
F1UX_API bool      f1ux_archive_pack(const char* src_dir, const char* archive_path);

/* Запуск внешней команды (shell). Возвращает код возврата. */
F1UX_API int32_t   f1ux_run_command(const char* command);
/* То же, но без всплывающего консольного окна (Windows: CREATE_NO_WINDOW) */
F1UX_API int32_t   f1ux_run_command_quiet(const char* command);

/* Dynamic list over F1uxArena */
typedef struct F1uxList {
    void*      data;
    int64_t    len;
    int64_t    cap;
    int64_t    elem_size;
    int64_t    elem_align;
    F1uxArena* arena;
} F1uxList;

F1UX_API F1uxList* f1ux_list_create(F1uxArena* arena, int64_t elem_size, int64_t elem_align, int64_t initial_cap);
F1UX_API void      f1ux_list_push(F1uxList* list, const void* elem_ptr);
F1UX_API bool      f1ux_list_pop(F1uxList* list, void* out_elem);
F1UX_API void      f1ux_list_clear(F1uxList* list);
F1UX_API int64_t   f1ux_list_len(const F1uxList* list);

/* JSON parser over F1uxArena */
typedef struct F1uxJsonVal F1uxJsonVal;
F1UX_API F1uxJsonVal* f1ux_json_parse(F1uxStr text, F1uxArena* arena);
F1UX_API bool         f1ux_json_is_valid(const F1uxJsonVal* val);
F1UX_API F1uxJsonVal* f1ux_json_get(const F1uxJsonVal* obj, const char* key);
F1UX_API F1uxStr      f1ux_json_get_str(const F1uxJsonVal* obj, const char* key);
F1UX_API int64_t      f1ux_json_get_i64(const F1uxJsonVal* obj, const char* key);
F1UX_API double       f1ux_json_get_f64(const F1uxJsonVal* obj, const char* key);
F1UX_API bool         f1ux_json_get_bool(const F1uxJsonVal* obj, const char* key);
F1UX_API bool         f1ux_json_has(const F1uxJsonVal* obj, const char* key);
F1UX_API int64_t      f1ux_json_len(const F1uxJsonVal* val);
F1UX_API F1uxJsonVal* f1ux_json_elem(const F1uxJsonVal* arr, int64_t idx);
F1UX_API F1uxStr      f1ux_json_as_str(const F1uxJsonVal* val);
F1UX_API int64_t      f1ux_json_as_i64(const F1uxJsonVal* val);
F1UX_API double       f1ux_json_as_f64(const F1uxJsonVal* val);
F1UX_API bool         f1ux_json_as_bool(const F1uxJsonVal* val);

/* ============================================================================
 * 3D Graphics Module (gfx3d)
 * ============================================================================ */

typedef struct F1uxVertex3D {
    float pos[3];    /* location = 0 */
    float normal[3]; /* location = 1 */
    float uv[2];     /* location = 2 */
} F1uxVertex3D;

typedef struct F1uxCamera3D_V2 {
    F1uxVec3 pos;
    F1uxVec3 target;
    F1uxVec3 up;
    float    fov;
    float    near_plane;
    float    far_plane;
} F1uxCamera3D_V2;

typedef struct F1uxMesh3D {
    uint32_t vao;
    uint32_t vbo;
    uint32_t ebo;
    int32_t  index_count;
} F1uxMesh3D;

typedef struct F1uxTexture3D {
    uint32_t id;
    int32_t  width;
    int32_t  height;
} F1uxTexture3D;

typedef struct F1uxShader3D {
    uint32_t program_id;
} F1uxShader3D;

F1UX_API void          f1ux_gfx3d_begin(void* win, const F1uxCamera3D_V2* cam);
F1UX_API void          f1ux_gfx3d_end(void);
F1UX_API void          f1ux_gfx3d_wireframe(bool enabled);
F1UX_API void          f1ux_gfx3d_render_pass(void);

F1UX_API void          f1ux_gfx3d_ambient(F1uxColor color, float intensity);
F1UX_API void          f1ux_gfx3d_light_dir(F1uxVec3 dir, F1uxColor color, float intensity);
F1UX_API void          f1ux_gfx3d_light_point(F1uxVec3 pos, F1uxColor color, float radius, float intensity);

F1UX_API F1uxShader3D  f1ux_gfx3d_shader_load(const char* vert_path, const char* frag_path);
F1UX_API F1uxShader3D  f1ux_gfx3d_shader_from_source(const char* vert_src, const char* frag_src);
F1UX_API void          f1ux_gfx3d_use_shader(F1uxShader3D sh);
F1UX_API void          f1ux_gfx3d_use_shader_default(void);
F1UX_API void          f1ux_gfx3d_shader_set_i32(F1uxShader3D* sh, const char* name, int32_t val);
F1UX_API void          f1ux_gfx3d_shader_set_f32(F1uxShader3D* sh, const char* name, float val);
F1UX_API void          f1ux_gfx3d_shader_set_vec2(F1uxShader3D* sh, const char* name, F1uxVec2 val);
F1UX_API void          f1ux_gfx3d_shader_set_vec3(F1uxShader3D* sh, const char* name, F1uxVec3 val);
F1UX_API void          f1ux_gfx3d_shader_set_vec4(F1uxShader3D* sh, const char* name, F1uxColor val);
F1UX_API void          f1ux_gfx3d_shader_set_mat4(F1uxShader3D* sh, const char* name, const F1uxMat4* val);
F1UX_API void          f1ux_gfx3d_shader_set_texture(F1uxShader3D* sh, const char* name, int32_t slot, F1uxTexture3D tex);
F1UX_API void          f1ux_gfx3d_shader_destroy(F1uxShader3D* sh);

F1UX_API F1uxMesh3D    f1ux_gfx3d_mesh_create(const F1uxVec3* verts, int64_t n_verts,
                                              const F1uxVec3* normals, int64_t n_normals,
                                              const F1uxVec2* uvs, int64_t n_uvs,
                                              const uint32_t* indices, int64_t n_indices);
F1UX_API F1uxMesh3D    f1ux_gfx3d_mesh_cube(float size);
F1UX_API F1uxMesh3D    f1ux_gfx3d_mesh_sphere(float radius, int32_t rings);
F1UX_API F1uxMesh3D    f1ux_gfx3d_mesh_plane(float width, float depth);
F1UX_API F1uxMesh3D    f1ux_gfx3d_load_obj(const char* path, F1uxArena* ar);
F1UX_API F1uxMesh3D    f1ux_gfx3d_load_fbx(const char* path, F1uxArena* ar);
F1UX_API void          f1ux_gfx3d_mesh_destroy(F1uxMesh3D* m);

F1UX_API F1uxTexture3D f1ux_gfx3d_load_texture(const char* path);
F1UX_API void          f1ux_gfx3d_texture_destroy(F1uxTexture3D* tex);

F1UX_API void          f1ux_gfx3d_draw_mesh(F1uxMesh3D m, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor color);
F1UX_API void          f1ux_gfx3d_draw_mesh_tex(F1uxMesh3D m, F1uxTexture3D tex, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor tint);
F1UX_API void          f1ux_gfx3d_draw_mesh_mat(F1uxMesh3D m, const F1uxMat4* transform, F1uxColor color);
F1UX_API void          f1ux_gfx3d_draw_line_3d(F1uxVec3 p1, F1uxVec3 p2, F1uxColor color);
F1UX_API void          f1ux_gfx3d_draw_grid(int32_t slices, float spacing);

typedef struct F1uxVertexSkinned {
    float pos[3];     /* location = 0 */
    float normal[3];  /* location = 1 */
    float uv[2];      /* location = 2 */
    float joints[4];  /* location = 3 */
    float weights[4]; /* location = 4 */
} F1uxVertexSkinned;

typedef struct F1uxSkinnedMesh {
    void*    handle;
    uint32_t vbo;
    uint32_t ebo;
    int32_t  index_count;
} F1uxSkinnedMesh;

F1UX_STATIC_ASSERT(sizeof(F1uxSkinnedMesh) == 24, "F1uxSkinnedMesh must be 24 bytes");

F1UX_API void f1ux_gfx3d_load_skinned_fbx_out(const char* path, F1uxArena* ar, F1uxSkinnedMesh* out);
F1UX_API void f1ux_gfx3d_skinned_mesh_update(F1uxSkinnedMesh* m, int32_t anim_index, float time);
F1UX_API void f1ux_gfx3d_skinned_mesh_destroy(F1uxSkinnedMesh* m);
F1UX_API void f1ux_gfx3d_draw_skinned_mesh_ptr(const F1uxSkinnedMesh* m, F1uxVec3 pos, F1uxVec3 rot, F1uxVec3 scale, F1uxColor color);

/* ============================================================================
 * Geometry, Collisions & Raycast (math / gfx3d)
 * ============================================================================ */

typedef struct F1uxAABB {
    F1uxVec3 min;
    F1uxVec3 max;
} F1uxAABB;

typedef struct F1uxSphere {
    F1uxVec3 center;
    float    radius;
} F1uxSphere;

typedef struct F1uxRay {
    F1uxVec3 origin;
    F1uxVec3 dir;
} F1uxRay;

typedef struct F1uxRayHit {
    bool     hit;
    float    distance;
    F1uxVec3 point;
    F1uxVec3 normal;
} F1uxRayHit;

F1UX_STATIC_ASSERT(sizeof(F1uxAABB) == 24,   "F1uxAABB must be 24 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxSphere) == 16, "F1uxSphere must be 16 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxRay) == 24,    "F1uxRay must be 24 bytes");
F1UX_STATIC_ASSERT(sizeof(F1uxRayHit) == 32, "F1uxRayHit must be 32 bytes");

F1UX_API bool f1ux_math_check_aabb(const F1uxAABB* a, const F1uxAABB* b);
F1UX_API bool f1ux_math_check_sphere(const F1uxSphere* a, const F1uxSphere* b);
F1UX_API bool f1ux_math_check_aabb_sphere(const F1uxAABB* box, const F1uxSphere* s);
F1UX_API void f1ux_math_raycast_aabb_out(const F1uxRay* ray, const F1uxAABB* box, F1uxRayHit* out);
F1UX_API void f1ux_math_raycast_sphere_out(const F1uxRay* ray, const F1uxSphere* s, F1uxRayHit* out);
F1UX_API void f1ux_gfx3d_screen_to_ray_out(void* win, const F1uxCamera3D_V2* cam, F1uxVec2 screen_pos, F1uxRay* out);

F1UX_API void    f1ux_math_seed(int64_t s);
F1UX_API int32_t f1ux_math_rand_i32(int32_t min_val, int32_t max_val);
F1UX_API float   f1ux_math_rand_f32(void);
F1UX_API float   f1ux_math_rand_range(float min_val, float max_val);

F1UX_API bool    f1ux_gamepad_connected(int32_t pad_id);
F1UX_API bool    f1ux_gamepad_button(int32_t pad_id, int32_t btn);
F1UX_API float   f1ux_gamepad_axis(int32_t pad_id, int32_t axis);

typedef struct F1uxTexture2D {
    uint32_t id;
    uint32_t view_id;
    int32_t  width;
    int32_t  height;
} F1uxTexture2D;

typedef struct F1uxCamera2D {
    F1uxVec2 target;
    F1uxVec2 offset;
    float    zoom;
    float    rotation;
} F1uxCamera2D;

F1UX_API unsigned char* f1ux_stbi_load_rgba(const char* path, int* out_w, int* out_h);
F1UX_API void           f1ux_stbi_image_free(void* pixels);

F1UX_API void f1ux_gfx_load_texture_out(const char* path, F1uxTexture2D* out);
F1UX_API void f1ux_gfx_texture_destroy(F1uxTexture2D* tex);
F1UX_API void f1ux_gfx_begin_2d(const F1uxCamera2D* cam);
F1UX_API void f1ux_gfx_end_2d(void);
F1UX_API void f1ux_draw_texture(const F1uxTexture2D* tex, float x, float y, float w, float h, F1uxColor tint);
F1UX_API void f1ux_draw_sprite(const F1uxTexture2D* tex,
                               float src_x, float src_y, float src_w, float src_h,
                               float dst_x, float dst_y, float dst_w, float dst_h,
                               float rot, F1uxColor tint);

/* ============================================================================
 * Audio Module (audio, miniaudio)
 * ============================================================================ */

typedef struct F1uxSound {
    void* handle;
} F1uxSound;

typedef struct F1uxMusic {
    void* handle;
} F1uxMusic;

F1UX_API bool f1ux_audio_init(void);
F1UX_API void f1ux_audio_shutdown(void);
F1UX_API void f1ux_audio_set_master_volume(float vol);

F1UX_API void f1ux_audio_load_sound_out(const char* path, F1uxSound* out);
F1UX_API void f1ux_audio_sound_play(F1uxSound* s);
F1UX_API void f1ux_audio_sound_stop(F1uxSound* s);
F1UX_API void f1ux_audio_sound_set_volume(F1uxSound* s, float vol);
F1UX_API void f1ux_audio_sound_set_pitch(F1uxSound* s, float pitch);
F1UX_API void f1ux_audio_sound_destroy(F1uxSound* s);

F1UX_API void f1ux_audio_load_music_out(const char* path, F1uxMusic* out);
F1UX_API void f1ux_audio_music_play(F1uxMusic* m);
F1UX_API void f1ux_audio_music_pause(F1uxMusic* m);
F1UX_API void f1ux_audio_music_stop(F1uxMusic* m);
F1UX_API void f1ux_audio_music_set_loop(F1uxMusic* m, bool loop);
F1UX_API void f1ux_audio_music_set_volume(F1uxMusic* m, float vol);
F1UX_API bool f1ux_audio_music_is_playing(const F1uxMusic* m);
F1UX_API void f1ux_audio_music_destroy(F1uxMusic* m);

#ifdef __cplusplus
}
#endif

#endif /* F1UX_RUNTIME_H */
