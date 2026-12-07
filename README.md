# F1UX

<p align="left">
  <img src="https://img.shields.io/badge/SPEC-V1.4.1--X86__64-FF5500?style=flat-square&labelColor=0A0A0C" alt="Spec">
  <img src="https://img.shields.io/badge/GC-ZERO--GC-00E5FF?style=flat-square&labelColor=0A0A0C" alt="Zero GC">
  <img src="https://img.shields.io/badge/ABI-C%20COMPATIBLE-444444?style=flat-square&labelColor=0A0A0C" alt="C ABI">
  <img src="https://img.shields.io/badge/PLATFORM-LINUX%20%7C%20WINDOWS%20%7C%20MACOS-222222?style=flat-square&labelColor=0A0A0C" alt="Platforms">
</p>

**F1ux** is a statically-typed, compiled, zero-GC systems programming language targeting native `x86-64`. It combines clean Python-like 4-space indentation syntax with C-compatible flat memory layouts, linear arenas (`mem.Arena`), compile-time shape-checked `AVX2/FMA` tensors (`ml`), and an integrated GPU-batched 2D/3D/UI engine (`gfx`).

Designed for AI inference/training engines, real-time 3D graphics, and bare-metal / Linux kernel-level systems programming.

---

## Key Features

- **Native x86-64 & Zero-GC:** Compiles directly to native machine code (System V AMD64 & Microsoft x64 ABI) with deterministic memory control via `mem.Arena` and typed pointers `ptr[T]`.
- **Clean Indentation Syntax:** 4-space block indentation, no curly braces `{}` or semicolons `;`, strict `bool` conditions, and automatic struct pointer dereferencing via `.` (no `->`).
- **First-Class AI Tensors (`ml`):** Multi-dimensional `tensor[f32, D1, D2]` with 32-byte alignment for `YMM` registers (`AVX2/FMA`), compile-time dimension checking, broadcasting, and binary serialization.
- **Built-in GPU Graphics & Immediate UI (`gfx`):** Hardware-accelerated 2D batching, 3D rendering (`Camera3D`, `.obj` meshes, directional lighting), and styleable Immediate Mode UI (`gfx.Style`) out of the box.
- **Direct C ABI & Low-Level Mode:** Zero-overhead FFI via `.f1xh` headers (`extern "C"`), raw Linux `syscall` intrinsics, custom ELF `@section` attributes, and `--freestanding` / `--kernel-mode` compilation flags.

---

## Why F1ux?

| Feature | Python + PyTorch | C++20 | **F1ux** |
| :--- | :---: | :---: | :---: |
| **Syntax & Readability** | Clean (4-space indent) | Verbose (`{}`, `;`, headers) | **Clean (4-space indent)** |
| **Execution Speed** | Interpreted / Python overhead | Native `x86-64` | **Native `x86-64`** |
| **Memory Management** | GC + Reference Counting | Manual / RAII | **Zero-GC (`mem.Arena` + `ptr[T]`)** |
| **Tensors & SIMD** | External C++ bindings | Manual intrinsics / Eigen | **Built-in `tensor` (`AVX2/FMA`)** |
| **2D/3D Graphics & UI** | Heavy external SDKs | External libs + build setup | **Integrated `gfx` batch renderer** |
| **C ABI / Kernel-Space** | Via `ctypes` / Cython | Native | **Native (`.f1xh` + `--kernel-mode`)** |

---

## Code Examples

### 1. Minimal Console Entry Point (`hello.f1x`)
```python
fn main():
    print("Hello, F1ux!")
```

---

## What's New in v1.1 (Systems, Concurrency & Tooling)
- **Diagnostics (`DiagnosticEngine`):** `Error[E001] at file:line:col` with source line & `^^^^^` caret highlighting, plus compile-time tensor shape checks (`Error[E002]`).
- **Language Features:** Tagged `enum` + exhaustive `match` (`Error[E003]`), scope-bound `defer` (LIFO cleanup), GNU-style inline `asm(...)`, and `comptime const` evaluation into `.rodata`.
- **Atomics & Kernel Mode:** `atomic_load`, `atomic_store`, `atomic_add` (`LOCK XADD`), `atomic_cas` (`LOCK CMPXCHG`), `syscall(...)`, `@export`/`@no_mangle`, `@section("...")`, `--freestanding`, `--kernel-mode`.
- **Stdlib v1.1:** `thread` (`spawn`, `join`, `cpu_count`, `sleep_ms`, `mutex_*`), `io` (`read_file`, `write_file`, `file_exists`), `net` (`tcp_connect`, `tcp_listen`, `tcp_accept`, `send`, `recv`, `close`), `strings` (`contains`, `starts_with`, `trim`, `split`, `parse_i64`, `parse_f32`), `os` (`args`, `env`, `exit`).
- **Tooling & Examples:** `f1ux check <file.f1x>`, `f1ux bench <file.f1x>` (`-O3`, AVX2, 100 runs `MIN/AVG/MAX`), `tests/run_all.py` (26 autonomous tests), and `examples/llama.f1x`.
