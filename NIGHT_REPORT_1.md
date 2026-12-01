# NIGHT_REPORT_1 — F1ux Core, ML & GFX Layout Foundation

Ветка: `feat/night-sprint-1`

## 1. Диагностика ошибок компилятора (`src/backend/codegen.cpp`)
- Добавлен трекинг `col` и `len` для узлов AST (`Var`, `Call`, `MethodCall`, `Unary` field access).
- Семантические ошибки и ошибки тайпчекера в `X64Emitter` (`Undeclared identifier`, `Unknown variable`, `Unknown field`, `Unknown method`, `Call to undeclared function`, `break`/`continue` outside loop, `not an assignable lvalue`) переведены на `diag_err("E004", line, col, len, msg)` с выводом файла, `line:col`, строки исходника и указателя `^`.

## 2. Arena Allocator (`runtime/src/rt_mem.cpp`)
- Проверена и верифицирована работа `F1uxArena` (`arena_create`, `arena_alloc`, `arena_reset` за $O(1)$, `arena_destroy`) с выравниванием по 8/16/32/64 байт, включая `f1ux_tensor_create_arena`.

## 3. Strided Tensor Views и производительность `ml` (`runtime/src/rt_ml.cpp`)
- В `F1uxTensor` добавлены `offset` (смещение в элементах), `gpu_ptr`, `gpu_state` (резидентный GPU-пайплайн) и `grad` (ленивый буфер градиентов), `owns_data = 2` для zero-copy view.
- Реализованы zero-copy операции:
  - `ml.is_contiguous(t: tensor) -> bool` (`f1ux_tensor_is_contiguous`)
  - `ml.tensor_slice(t: tensor, dim: i64, start: i64, end: i64) -> tensor` (`f1ux_tensor_slice`)
  - `ml.tensor_transpose(t: tensor) -> tensor` (`f1ux_tensor_transpose_view`)
  - `ml.tensor_reshape(t: tensor, rows: i64, cols: i64) -> tensor` (`f1ux_tensor_reshape_view`, с проверкой contiguous)
- Операции `f1ux_matmul`, `f1ux_tensor_add`, `f1ux_tensor_add_new`, `f1ux_tensor_mul_new`, `f1ux_relu`, `f1ux_tensor_scale`, `f1ux_tensor_dot`, `f1ux_tensor_sum`, `f1ux_tensor_get`, `f1ux_tensor_set`, `f1ux_tensor_print` адаптированы под `strides` с сохранением быстрого SIMD-пути для contiguous тензоров.
- Также реализованы: Training API (`grad`, `zero_grad`, backward-кернелы, `mse_loss`, `cross_entropy_loss`, `SGD`, `AdamW`, `clip_grad_norm`, `cosine_annealing_lr`, `xavier_uniform`, `kaiming_normal`, `save_safetensors`), резидентные CUDA-кернелы (stream без `cuCtxSynchronize()` между слоями, тайловый GEMM для `M > 1`), zero-alloc `_into`/`_inplace` API, многопоточный `attention_step` с AVX2, предвычисление `cos`/`sin` в `rope`, и кроссплатформенный `io.mmap_open` / `io.mmap_close` в `runtime/src/rt_io.cpp`.

## 4. UI Layout Engine и виджеты в `gfx` (`runtime/src/rt_gfx.cpp`, `runtime/include/f1ux_runtime.h`)
Реализован двухпроходный раскладчик (Pass 1: вычисление минимальных размеров снизу вверх; Pass 2: назначение финальных `x, y, w, h` сверху вниз и рендеринг) и immediate-mode виджеты с трекингом `hot_id`/`active_id` по FNV-1a хешу ID:
- `gfx.begin_row(padding: f32, gap: f32, width: f32, height: f32, bg_color: vec4)` / `gfx_begin_row(...)`
- `gfx.end_row()` / `gfx_end_row()`
- `gfx.begin_col(padding: f32, gap: f32, width: f32, height: f32, bg_color: vec4)` / `gfx_begin_col(...)`
- `gfx.end_col()` / `gfx_end_col()`
- `gfx.label(text: str, size: f32, color: vec4)` / `gfx_label(...)`
- `gfx.button(id: str, text: str) -> bool` / `gfx_button(...) -> bool`
- `gfx.slider_float(id: str, label: str, value_ptr: ptr[f32], min: f32, max: f32) -> bool` / `gfx_slider_float(...) -> bool`
- `gfx.slider_int(id: str, label: str, value_ptr: ptr[i32], min: i32, max: i32) -> bool` / `gfx_slider_int(...) -> bool`
- `gfx.checkbox(id: str, label: str, checked_ptr: ptr[bool]) -> bool` / `gfx_checkbox(...) -> bool`
- `gfx.progressbar(progress: f32, height: f32)` / `gfx_progressbar(...)`

## 5. Тестирование и AddressSanitizer
- `tests/27_ml_grad_check.f1x` — пройден на Windows (numerical gradient check).
- `examples/train_example.f1x` — пройден на Windows (обучение XOR 2-слойного MLP, 4/4 точность).
- `tests/28_ml_perf_ops.f1x` — пройден на Windows (включая `cuda_check=ok`) и под AddressSanitizer в WSL (0 утечек).
- `tests/29_arena_strided_tensor.f1x` — пройден на Windows и под AddressSanitizer в WSL (0 утечек).
- `tests/30_gfx_layout_test.f1x` — пройден на Windows.
