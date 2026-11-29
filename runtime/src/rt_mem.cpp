#include "f1ux_runtime.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#if defined(_WIN32)
    #include <malloc.h>
#endif

namespace {

constexpr size_t kDefaultArenaCapacity = 64u * 1024u;

size_t normalize_alignment(size_t alignment) {
    if (alignment == 0) {
        return F1UX_SIMD_ALIGN;
    }
    const size_t min_align = sizeof(void*);
    if (alignment < min_align) {
        alignment = min_align;
    }
    if ((alignment & (alignment - 1)) == 0) {
        return alignment;
    }
    size_t pow2 = min_align;
    while (pow2 < alignment && pow2 <= (std::numeric_limits<size_t>::max() >> 1)) {
        pow2 <<= 1;
    }
    return pow2;
}

F1uxArenaBlock* create_block(size_t capacity, size_t alignment) {
    const size_t block_align = std::max<size_t>(F1UX_CACHELINE_ALIGN, normalize_alignment(alignment));
    void* raw_base = f1ux_aligned_alloc(capacity, block_align);
    if (!raw_base) {
        return nullptr;
    }

    auto* block = static_cast<F1uxArenaBlock*>(std::malloc(sizeof(F1uxArenaBlock)));
    if (!block) {
        f1ux_aligned_free(raw_base);
        return nullptr;
    }

    block->base     = static_cast<uint8_t*>(raw_base);
    block->capacity = capacity;
    block->offset   = 0;
    block->next     = nullptr;
    return block;
}

void* try_alloc_in_block(F1uxArenaBlock* block, size_t size, size_t alignment, size_t* out_consumed) {
    const uintptr_t cur_addr     = reinterpret_cast<uintptr_t>(block->base + block->offset);
    const uintptr_t align_mask   = static_cast<uintptr_t>(alignment) - 1u;
    const uintptr_t aligned_addr = (cur_addr + align_mask) & ~align_mask;

    if (aligned_addr < cur_addr) {
        return nullptr;
    }

    const size_t padding   = static_cast<size_t>(aligned_addr - cur_addr);
    const size_t remaining = block->capacity - block->offset;
    if (padding > remaining || size > (remaining - padding)) {
        return nullptr;
    }

    const size_t consumed = padding + size;
    block->offset += consumed;
    if (out_consumed) {
        *out_consumed = consumed;
    }
    return reinterpret_cast<void*>(aligned_addr);
}

} // namespace

extern "C" {

void* f1ux_aligned_alloc(size_t size, size_t alignment) {
    const size_t norm_align = normalize_alignment(alignment);
    const size_t alloc_size = (size == 0) ? norm_align : size;

#if defined(_WIN32)
    return _aligned_malloc(alloc_size, norm_align);
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, norm_align, alloc_size) != 0) {
        return nullptr;
    }
    return ptr;
#endif
}

void f1ux_aligned_free(void* ptr) {
    if (!ptr) {
        return;
    }
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

F1uxArena* f1ux_arena_create(size_t capacity_bytes) {
    const size_t cap = (capacity_bytes == 0) ? kDefaultArenaCapacity : capacity_bytes;

    auto* arena = static_cast<F1uxArena*>(std::malloc(sizeof(F1uxArena)));
    if (!arena) {
        return nullptr;
    }

    F1uxArenaBlock* first_block = create_block(cap, F1UX_CACHELINE_ALIGN);
    if (!first_block) {
        std::free(arena);
        return nullptr;
    }

    arena->head               = first_block;
    arena->current            = first_block;
    arena->default_block_size = cap;
    arena->total_capacity     = cap;
    arena->total_used         = 0;
    return arena;
}

void* f1ux_arena_alloc_aligned(F1uxArena* arena, size_t size, size_t alignment) {
    if (!arena || !arena->head) {
        return nullptr;
    }

    const size_t norm_align     = normalize_alignment(alignment);
    const size_t effective_size = (size == 0) ? 1u : size;

    size_t consumed = 0;
    if (arena->current) {
        if (void* ptr = try_alloc_in_block(arena->current, effective_size, norm_align, &consumed)) {
            arena->total_used += consumed;
            return ptr;
        }

        F1uxArenaBlock* probe = arena->current->next;
        while (probe) {
            if (void* ptr = try_alloc_in_block(probe, effective_size, norm_align, &consumed)) {
                arena->current     = probe;
                arena->total_used += consumed;
                return ptr;
            }
            probe = probe->next;
        }
    }

    if (effective_size > std::numeric_limits<size_t>::max() - norm_align) {
        return nullptr;
    }
    const size_t min_needed    = effective_size + norm_align;
    const size_t new_block_cap = std::max(arena->default_block_size, min_needed);

    F1uxArenaBlock* new_block = create_block(new_block_cap, norm_align);
    if (!new_block) {
        return nullptr;
    }

    F1uxArenaBlock* tail = arena->current ? arena->current : arena->head;
    while (tail->next) {
        tail = tail->next;
    }
    tail->next = new_block;

    arena->current         = new_block;
    arena->total_capacity += new_block->capacity;

    void* ptr = try_alloc_in_block(new_block, effective_size, norm_align, &consumed);
    if (ptr) {
        arena->total_used += consumed;
    }
    return ptr;
}

void* f1ux_arena_alloc(F1uxArena* arena, size_t size) {
    return f1ux_arena_alloc_aligned(arena, size, F1UX_SIMD_ALIGN);
}

void* f1ux_arena_alloc_zeroed(F1uxArena* arena, size_t size, size_t alignment) {
    void* ptr = f1ux_arena_alloc_aligned(arena, size, alignment);
    if (ptr && size > 0) {
        std::memset(ptr, 0, size);
    }
    return ptr;
}

void f1ux_arena_reset(F1uxArena* arena) {
    if (!arena) {
        return;
    }
    F1uxArenaBlock* block = arena->head;
    while (block) {
        block->offset = 0;
        block = block->next;
    }
    arena->current    = arena->head;
    arena->total_used = 0;
}

void f1ux_arena_destroy(F1uxArena* arena) {
    if (!arena) {
        return;
    }
    F1uxArenaBlock* block = arena->head;
    while (block) {
        F1uxArenaBlock* next = block->next;
        f1ux_aligned_free(block->base);
        std::free(block);
        block = next;
    }
    std::free(arena);
}

size_t f1ux_arena_used(const F1uxArena* arena) {
    return arena ? arena->total_used : 0;
}

size_t f1ux_arena_capacity(const F1uxArena* arena) {
    return arena ? arena->total_capacity : 0;
}

F1uxList* f1ux_list_create(F1uxArena* arena, int64_t elem_size, int64_t elem_align, int64_t initial_cap) {
    if (!arena) return nullptr;
    if (elem_size < 1) elem_size = 1;
    if (elem_align < 1) elem_align = 8;
    if (initial_cap < 4) initial_cap = 4;
    auto* list = static_cast<F1uxList*>(f1ux_arena_alloc_aligned(arena, sizeof(F1uxList), alignof(F1uxList)));
    if (!list) return nullptr;
    void* data = f1ux_arena_alloc_aligned(arena, static_cast<size_t>(initial_cap) * static_cast<size_t>(elem_size),
                                          static_cast<size_t>(elem_align));
    if (!data) return nullptr;
    list->data       = data;
    list->len        = 0;
    list->cap        = initial_cap;
    list->elem_size  = elem_size;
    list->elem_align = elem_align;
    list->arena      = arena;
    return list;
}

void f1ux_list_push(F1uxList* list, const void* elem_ptr) {
    if (!list || !elem_ptr || !list->arena) return;
    if (list->len >= list->cap) {
        const int64_t new_cap = (list->cap > 0) ? (list->cap * 2) : 8;
        void* new_data = f1ux_arena_alloc_aligned(list->arena,
                                                  static_cast<size_t>(new_cap) * static_cast<size_t>(list->elem_size),
                                                  static_cast<size_t>(list->elem_align));
        if (!new_data) return;
        if (list->len > 0 && list->data) {
            std::memcpy(new_data, list->data, static_cast<size_t>(list->len) * static_cast<size_t>(list->elem_size));
        }
        list->data = new_data;
        list->cap  = new_cap;
    }
    std::memcpy(static_cast<uint8_t*>(list->data) + static_cast<size_t>(list->len) * static_cast<size_t>(list->elem_size),
                elem_ptr, static_cast<size_t>(list->elem_size));
    list->len += 1;
}

bool f1ux_list_pop(F1uxList* list, void* out_elem) {
    if (!list || list->len <= 0) {
        if (list && out_elem && list->elem_size > 0) {
            std::memset(out_elem, 0, static_cast<size_t>(list->elem_size));
        }
        return false;
    }
    list->len -= 1;
    if (out_elem) {
        std::memcpy(out_elem,
                    static_cast<const uint8_t*>(list->data) + static_cast<size_t>(list->len) * static_cast<size_t>(list->elem_size),
                    static_cast<size_t>(list->elem_size));
    }
    return true;
}

void f1ux_list_clear(F1uxList* list) {
    if (list) list->len = 0;
}

int64_t f1ux_list_len(const F1uxList* list) {
    return list ? list->len : 0;
}

} // extern "C"
