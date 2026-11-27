### `F1UX_SPEC.md`

`
# F1UX LANGUAGE SPECIFICATION (V1.0-X86_64)

**F1ux** is a statically-typed, compiled, zero-GC systems programming language targeting native `x86-64` (System V AMD64 & Microsoft x64 ABI). It combines Python-like 4-space indentation syntax with C-compatible flat memory layouts, linear arenas, built-in `AVX2/FMA` tensors (`ml`), and an integrated GPU-batched 2D/3D/UI engine (`gfx`).

---

## 1. Lexical Rules & Syntax
- **Indentation:** Strictly **4 spaces** per block level (`INDENT`/`DEDENT`). Tabs (`\t`) are a syntax error. Compound headers (`fn`, `struct`, `if`, `elif`, `else`, `for`, `while`, `extern`) end with `:`. Line breaks inside `(...)` and `[...]` are ignored.
- **No braces/semicolons:** `{}` and `;` are not used (except `;` to separate statements on a single line).
- **Comments:** Single-line `# comment`.
- **Keywords:** `let`, `const`, `fn`, `struct`, `import`, `as`, `extern`, `inline`, `if`, `elif`, `else`, `for`, `in`, `step`, `while`, `break`, `continue`, `pass`, `return`, `and`, `or`, `not`, `true`, `false`, `null`.

---

## 2. Type System & Variables
- **Scalars:**
  - Signed int: `i8`, `i16`, `i32` (default int literal), `i64`
  - Unsigned int: `u8`, `u16`, `u32`, `u64`
  - Float: `f32` (default float literal), `f64`
  - Boolean: `bool` (`true` / `false`, 1 byte)
  - Literal suffixes: `0xFF_u8`, `0_i32`, `1024_u64`.
- **Variables & Constants:**
  - `let x = 10` (mutable by default, type inferred; mandatory initialization).
  - `let y: i64 = 100` (explicit annotation).
  - `const MAX_N: i32 = 1024` (compile-time constant).
- **Explicit Casting:** Implicit narrowing/int-float mixing is forbidden. Always use `as`:
  `let f: f32 = (width as f32) / (height as f32)`
- **Strings (`str`):** 16-byte immutable UTF-8 fat pointer (`{ ptr: ptr[u8], len: i64 }`). Multiline strings use `"""..."""`.
  - Properties/methods: `s.len`, `s.ptr`, `s.cstr()` (returns null-terminated `ptr[u8]` for C FFI).
  - Concatenation: `"FPS: " + str(fps)`, `str(val, precision = 4)`.
- **Pointers (`ptr[T]`):** 8 bytes on x86-64. `null` converts to any `ptr[T]`.
  - Address-of: `&x`
  - Dereference / indexing: `*p`, `p[i]`
  - Struct pointer field access uses `.` directly (`p.field`, **no `->` operator**).
- **Built-in I/O Intrinsics (no import needed):**
  - `print(a, b, ...)` — prints space-separated values + `\n` to `stdout`.
  - `print_raw(a, b, ...)` — prints values without spaces or trailing `\n`.

---

## 3. Control Flow
- **Conditionals (`if / elif / else`):** Condition MUST strictly evaluate to `bool` (no truthy ints/pointers: write `if count > 0:`, `if p != null:`). Single-line bodies allowed: `if p == null: return`.
- **Ternary Expression:** `val_true if cond else val_false` (both branches must have identical types; compiles to `CMOV`).
- **For Loops & Ranges:**
  - `for i in 0..10:` — half-open `[0, 10)` (`0..9`).
  - `for i in 1..=10:` — inclusive `[1, 10]` (`1..10`).
  - `for i in 0..1024 step 8:` — custom step (supports negative step: `5..=1 step -1`).
- **While & Loop Control:** `while cond:`, `break`, `continue`, `pass`.

---

## 4. Functions & Modules
- **Declaration:**
`
  fn lerp(a: f32, b: f32, t: f32 = 0.5) -> f32:
      return a + (b - a) * t

`

* **Void functions:** Omit `-> Type` (`fn update(dt: f32):`).
* **Entry point:** `fn main():` (exits with 0) or `fn main() -> i32:`.
* **Default & Named Arguments:** Defaults must be compile-time constants placed after required params. Callers can use named arguments: `create_layer(128, 64, dropout = 0.15)`.
* **Inlining:** `inline fn fast_clamp(x: f32, lo: f32, hi: f32) -> f32:`
* **Modules (`import`):**
* Stdlib: `import gfx`, `import ml`, `import math`, `import mem`, `import input`, `import audio`.
* Local files: `import physics` (`src/physics.f1x`), `import ai.transformer as tf` (`src/ai/transformer.f1x`).
* C FFI headers: `import "native_lib.f1xh"`.



---

## 5. Structs & Memory Management (`mem`)

* **Structs (`struct`):** Flat C-compatible memory layout, zero hidden vtables/headers. Supports default field values and nested structs.
`
@align(32)
struct Block:
    data: arr[f32, 8]
    active: bool = true

`


* Attributes: `@align(N)` (e.g., 32 for AVX2), `@packed` (disables padding).
* Compile-time queries: `sizeof[T]() -> u64`, `alignof[T]() -> u64`.


* **Linear Arenas (`mem.Arena`):** Primary dynamic allocator (O(1) bump allocation, 32-byte aligned for AVX2).
* `let arena = mem.Arena(64 * 1024 * 1024)`
* `let arr_ptr = arena.alloc[MyStruct](1000)` -> `ptr[MyStruct]` (zero-initialized)
* `let item_ptr = arena.push[MyStruct](val)` -> `ptr[MyStruct]`
* `arena.used()`, `arena.cap()`, `arena.reset()` (O(1) frees all), `arena.destroy()`.


* **Manual Heap (`mem`):** `mem.alloc[T](count)`, `mem.realloc[T](p, new_count)`, `mem.free(p)`, `mem.copy(dst, src, bytes)`, `mem.zero(dst, bytes)`.

---

## 6. Arrays, Slices, Vectors & Math (`math`)

* **Static Arrays (`arr[T, N]`):** Fixed compile-time size `N`, stack/struct allocated.
* Init: `let a: arr[f32, 4] = [1.0, 2.0, 3.0, 4.0]` or `let buf = [0_i32; 256]`. Property: `a.len`.


* **Slices (`slice[T]`):** Non-owning 16-byte view (`{ ptr: ptr[T], len: i64 }`).
* Create: `arr[start..end]` or `slice.from_raw(raw_ptr, count)`.


* **Vectors & Matrices (`f32`-based, SIMD-accelerated):**
* `vec2(x, y)`, `vec3(x, y, z)`, `vec4(x, y, z, w)` (also broadcast constructors `vec3(0.0)` and extensions `vec4(v3, 1.0)`).
* Aliases: `.x .y .z .w` and `.r .g .b .a`. Supports GLSL swizzling (`pos.xz`, `col.bgr`).
* `mat4`: 4x4 column-major matrix (`mat4.identity()`). Matrix multiplication uses `@`: `mvp = proj @ view @ model`, `world_pt = model @ vec4(pt, 1.0)`.


* **`math` Functions:**
* Scalar/Vector: `abs`, `min`, `max`, `clamp`, `sqrt`, `floor`, `ceil`, `round`, `lerp(a, b, t)`, `smoothstep(e0, e1, x)`.
* Trig: `sin`, `cos`, `tan`, `atan2`, `radians(deg)`, `degrees(rad)`.
* Vector: `length`, `length_sq`, `normalize`, `dot`, `cross`, `distance`, `reflect`, `forward_from_yaw_pitch(yaw, pitch)`.
* Matrix: `translate(v3)`, `rotate_x/y/z(rad)`, `scale(v3)`, `look_at(eye, target, up)`, `perspective(fov_rad, aspect, near, far)`, `inverse(m)`, `transpose(m)`.



---

## 7. Tensors & AI Compute (`ml`)

* **Tensor Type:** `tensor[T, D1, D2, ...]` (up to 4D, Row-Major, 32-byte aligned buffer for `AVX2/FMA`). Dimensions are checked at compile time.
* **Creation & Access:** `ml.zeros([D1, D2])`, `ml.ones([D1, D2])`, `ml.full([D1, D2], val)`, `ml.randn([D1, D2], std = 0.05)`, `ml.xavier([In, Out])`, `ml.from_slice(s, [D1, D2])`.
* Indexing: `w[i, j]`. Properties/methods: `w.data` (`ptr[f32]`), `w.numel()`, `w.free()`.


* **Operations:** Element-wise `+`, `-`, `*`, `/` with broadcasting (e.g. `[Batch, Feat] + [1, Feat]`), matrix multiply `@`, `ml.transpose(w)`, `ml.sum(t)`, `ml.mean(t)`, `ml.max(t)`, `ml.sum_axis(t, axis = 0)`.
* **Activations & Losses:** `ml.relu`, `ml.leaky_relu(x, alpha)`, `ml.sigmoid`, `ml.tanh`, `ml.gelu`, `ml.softmax(x, axis = 1)`, `ml.mse_loss(pred, target)`, `ml.cross_entropy(logits, target)`.
* **Gradients, Optimizers & Serialization:**
* `ml.relu_backward(grad_out, z)`, `ml.sigmoid_backward(grad_out, out)`.
* In-place updates: `ml.sgd_step(&w, dw, lr)`, `ml.adam_step(...)`.
* Binary I/O: `ml.save("path.bin", tensor)` -> `bool`, `ml.load[f32, D1, D2]("path.bin")`.



---

## 8. Graphics, Immediate Mode UI, Input & Audio (`gfx`, `input`, `audio`)

* **Window & Frame Loop (`gfx`):**
`
let win = gfx.Window("Title", 1280, 720, vsync = true, fullscreen = false)
while win.is_open():
    let dt = win.delta_time()
    win.clear(gfx.rgb(10, 10, 14))
    # ... draw calls ...
    win.present()

`


* Colors: `gfx.rgb(r, g, b)`, `gfx.rgba(r, g, b, a)`, `gfx.hex(0xFF5500)`, `gfx.Color.Black/White/Red/Green/Blue/Cyan/Orange/Yellow/Gray`.
* Metrics: `win.fps()`, `win.width()`, `win.height()`, `win.lock_cursor(bool)`.


* **2D Batch Drawing (top-left `(0,0)`):**
* `win.draw_rect(x, y, w, h, color, radius = 0.0)`
* `win.draw_rect_outline(x, y, w, h, thickness, color)`
* `win.draw_circle(x, y, radius, color, segments = 32)`
* `win.draw_line(x1, y1, x2, y2, thickness, color)`, `win.draw_triangle(p1, p2, p3, color)`
* `win.text(str, x, y, size = 16.0, color = gfx.Color.White)`
* Textures: `let tex = gfx.load_texture("a.png")`, `win.draw_texture(tex, x, y, w, h, tint = gfx.Color.White)`.


* **3D Rendering (`Camera3D`, right-handed `+Y` up, `-Z` forward):**
* `let cam = gfx.Camera3D(fov = 75.0, near = 0.1, far = 1000.0)`
* `cam.update(pos, yaw, pitch)` or `cam.look_at(eye, target, up)`.
* `win.set_sun_light(dir, color, intensity)`
* `win.begin_3d(cam)` -> `win.draw_cube(pos, size, rot = vec3(0.0), color)`, `win.draw_mesh(mesh, pos, rot, scale)`, `win.draw_grid(slices, spacing, color)` -> `win.end_3d()`.
* Meshes: `let m = gfx.load_mesh("model.obj")`.


* **Immediate Mode UI:**
* `win.set_style(gfx.Style(bg_color = ..., border_color = ..., accent_color = ..., text_color = ..., border_radius = 0.0, border_width = 1.0, padding = 12.0, item_spacing = 8.0))`
* `win.begin_panel(title, x, y, w, h)` ... `win.end_panel()`
* `win.button(label, w = 0.0, h = 32.0) -> bool`
* `win.slider(label, &val_f32, min, max) -> bool`
* `win.checkbox(label, &val_bool) -> bool`
* `win.progress_bar(fraction, w, h)`


* **Input & Audio:**
* `input.key_down(Key.W)`, `input.key_pressed(Key.Space)`, `input.mouse_pos() -> vec2`, `input.mouse_delta() -> vec2`, `input.mouse_down(Mouse.Left)`, `input.mouse_pressed(Mouse.Left)`, `input.mouse_wheel() -> f32`.
* `let sfx = audio.load("sound.wav")`, `audio.play(sfx, volume = 1.0, pitch = 1.0, loop = false)`.



---

## 9. C ABI FFI, Low-Level Systems & Build CLI

* **Header Files (`.f1xh`):**
`
extern "fast_dsp":
    fn apply_filter(buf: ptr[f32], count: i32, alpha: f32)

`


* **Low-Level / Kernel-Space Extensions:**
* `syscall(num: i64, a1: i64 = 0, ..., a6: i64 = 0) -> i64` (direct Linux x86-64 `syscall` instruction: `RAX`, `RDI`, `RSI`, `RDX`, `R10`, `R8`, `R9`).
* Attributes: `@export` / `@no_mangle` (`.globl` symbol without mangling), `@section(".modinfo")` (custom ELF section).
* Build flags: `--freestanding` (no `libruntime`/`libc`, emits `.o`), `--kernel-mode` (implies `--freestanding`, disables `XMM/YMM` FPU/SIMD and `-mno-red-zone`).


* **Project Config (`project.f1xproj`) & CLI:**
* CLI: `f1ux new <name>`, `f1ux run`, `f1ux build --release`, `f1ux build --target windows-x64|linux-x64|macos-x64`, `f1ux lib src/mod.f1x -o mod.f1xlib`, `f1ux check src/main.f1x`.



---

## 10. Canonical Reference Idiom

`
import gfx
import ml
import math
import input
import mem

struct Agent:
    pos: vec3
    w1: tensor[f32, 2, 8]
    w2: tensor[f32, 8, 2]

fn step_agent(a: ptr[Agent], target: vec3, dt: f32):
    let obs = ml.zeros([1, 2])
    obs[0, 0] = target.x - a.pos.x
    obs[0, 1] = target.z - a.pos.z
    let act = ml.tanh(ml.relu(obs @ a.w1) @ a.w2)
    a.pos.x += act[0, 0] * 5.0 * dt
    a.pos.z += act[0, 1] * 5.0 * dt

fn main():
    let win = gfx.Window("F1UX AGENT", 800, 600)
    let arena = mem.Arena(1024 * 1024)
    let bot = arena.alloc[Agent](1)
    bot.pos = vec3(0.0, 0.5, 0.0)
    bot.w1 = ml.randn([2, 8], std = 0.5)
    bot.w2 = ml.randn([8, 2], std = 0.5)

    while win.is_open():
        step_agent(bot, vec3(4.0, 0.5, -3.0), win.delta_time())
        win.clear(gfx.Color.Black)
        win.draw_rect(400.0 + bot.pos.x * 20.0, 300.0 + bot.pos.z * 20.0, 16.0, 16.0, gfx.Color.Orange)
        win.present()

    arena.destroy()
## 10. v1.1 Additions (Systems, Concurrency & Tooling)
- **`enum` & `match`:** Tagged unions `{ tag: i32, payload: [...] }` with destructuring and exhaustiveness checking (`Error[E003]`).
- **`defer <stmt>`:** Scope-bound LIFO cleanup lowered automatically before `return`, `break`, `continue`, and block exit.
- **Inline `asm`:** GNU-style `asm("rdtsc" : "=a"(lo), "=d"(hi))` with register mapping (`=a`, `=d`, `=c`, `=b`, `r`).
- **`comptime const`:** Pure functions and `arr[T, N]` tables evaluated at compile time and emitted into `.rodata`.
- **Atomics:** `atomic_load`, `atomic_store`, `atomic_add` (`LOCK XADD`), `atomic_cas` (`LOCK CMPXCHG`).
- **Low-level / Kernel Mode:** `syscall(num, a1..a6)`, `@export`/`@no_mangle`, `@section(".name")`, `--freestanding`, `--kernel-mode` (`KernelModeError` on float/SIMD and `gfx`/`audio`/`ml`).
- **Stdlib Modules:** `thread`, `io`, `net`, `strings`, `os`.
- **CLI Tooling:** `f1ux check <file.f1x>` and `f1ux bench <file.f1x>` (`-O3`, AVX2, 100 runs `MIN / AVG / MAX`).
```
