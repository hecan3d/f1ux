# F1ux

Статически типизированный компилируемый язык под x86-64 с отступным синтаксисом,
встроенными тензорами (`ml`) и 2D/3D/UI (`gfx`).

## Что внутри

```
src/backend/   лексер, парсер, sema и x86-64 эмиттер (Intel asm)
src/cli/       драйвер `f1ux` и парсер project.f1xproj
runtime/       C11-рантайм: rt_mem, rt_ml, rt_io, rt_gfx (+ stb_truetype)
CMakeLists.txt
```

## Сборка

```bat
cmake -S . -B build -G Ninja
cmake --build build
```

Получается `build\bin\f1ux.exe` и `build\lib\libruntime.lib`.

Для сборки программ нужен драйвер ассемблера/линкера (`zig` или `clang`):

```bat
f1ux new hello
cd hello
f1ux run
```

Цели: `windows-x64`, `linux-x64`, `macos-x64`. Есть режимы `--freestanding`,
`--kernel-mode`, `-nostdlib`.

## Пример

```python
import gfx

fn main():
    let win = gfx.Window("HELLO", 640, 360)
    while win.is_open():
        win.clear(gfx.rgb(12, 14, 20))
        win.text("hello from F1UX", 40.0, 40.0, 21.0, gfx.rgb(255, 122, 26))
        win.present()
```
