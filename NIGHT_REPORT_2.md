# NIGHT_REPORT_2 — Декларативный UI Markup в F1ux

Ветка: `feat/night-sprint-1`

## 1. Обзор
В компилятор F1ux ([src/backend/codegen.cpp](file:///C:/Users/kola/Desktop/f1ux/src/backend/codegen.cpp)) добавлен декларативный синтаксис `ui`-компонентов с фигурно-скобочной разметкой `{ ... }`, проверкой типов атрибутов на этапе компиляции и **zero-overhead lowering** в нативные вызовы `gfx_*` (без промежуточного виртуального DOM и без рантайм-парсинга).

Также в `parse_type` добавлена поддержка `*T` (эквивалент `ptr[T]`) и алиасов `int` (`i32`), `float` (`f32`).

## 2. Синтаксис объявления `ui`
```f1ux
ui SettingsPanel(steps: *int, cfg: *float, running: *bool, progress: float) {
    col(padding: 12, gap: 8, bg: 0x1E1E24FF) {
        label("Model Parameters", size: 18, color: 0xFFFFFFFF)
        row(gap: 10) {
            slider("Steps", bind: steps, min: 1, max: 50)
            slider("CFG", bind: cfg, min: 1.0, max: 15.0)
        }
        checkbox("Enable FP16", bind: running)
        progressbar(value: progress, height: 6)
        if (progress >= 1.0) {
            button("Generate", on_click: on_generate_clicked)
        }
    }
}
```
Вызов компонента из `main()` или другой функции: `SettingsPanel(&steps, &cfg, &running, progress)`.

## 3. Теги и атрибуты

### Контейнеры
- `col(...) { ... }` -> `gfx_begin_col(...)` + тело + `gfx_end_col()`
- `row(...) { ... }` -> `gfx_begin_row(...)` + тело + `gfx_end_row()`
  - `padding: f32` (default `0.0`)
  - `gap: f32` (default `0.0`)
  - `width: f32` / `w: f32` (default `0.0`, auto-fit)
  - `height: f32` / `h: f32` (default `0.0`, auto-fit)
  - `bg: u32 | vec4` / `bg_color:` (default `0x00000000`; hex-литералы автоматически конвертируются через `f1ux_color_hex`)

### Виджеты
- `label(text, size?, color?)` -> `gfx_label(text, size, color)`
  - `text: str` (позиционный или `text:`)
  - `size: f32` (default `16.0`)
  - `color: u32 | vec4` (default `0xEBF0FAFF`)
- `button(text, on_click: fn_name, id?: str)` -> `if gfx_button(id, text): fn_name()`
  - `text: str` (позиционный или `text:`)
  - `on_click: fn_name` (обязательный идентификатор функции без аргументов)
  - `id: str` (опционально; по умолчанию генерируется compile-time ID `__ui_btn_<file>:<line>:<col>_<text>`)
- `slider(label, bind: ptr, min?, max?, id?: str)` -> `gfx_slider_int(...)` или `gfx_slider_float(...)`
  - `label: str` (позиционный или `label:`)
  - `bind: *int | *float` (проверяется тайпчекером; другой тип вызывает `Error[E004]`)
  - `min` (default `0` для `*int`, `0.0` для `*float`)
  - `max` (default `100` для `*int`, `1.0` для `*float`)
  - `id: str` (опционально; compile-time ID)
- `checkbox(label, bind: *bool, id?: str)` -> `gfx_checkbox(id, label, bind)`
  - `label: str` (позиционный или `label:`)
  - `bind: *bool` (проверяется тайпчекером; другой тип вызывает `Error[E004]`)
  - `id: str` (опционально; compile-time ID)
- `progressbar(value, height?)` -> `gfx_progressbar(value, height)`
  - `value: f32` (позиционный или `value:` / `progress:`)
  - `height: f32` (default `14.0`)

### Управляющие конструкции внутри `ui`
- `if (cond) { ... } else { ... }` (скобки вокруг `cond` опциональны)
- `for var in start..end { ... }` (поддерживает `..` и `..=`; автоматически оборачивает тело в `gfx_push_id(var)` / `gfx_pop_id()` для уникальности ID виджетов в циклах без аллокаций).

## 4. Тесты и примеры
- `examples/ui_markup_demo.f1x` — демонстрация `ui SettingsPanel`, `col`/`row`, `bind:`, `if`, `for`.
- `tests/31_ui_bind_type_err.f1x` — проверка ошибки тайпчекера при неверном типе `bind:` (`Error[E004]`).
- `tests/32_ui_unknown_attr_err.f1x` — проверка ошибки при неизвестном атрибуте (`Error[E001]`).
