#include "backend/codegen.hpp"
#include "cli/f1xproj.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int exec_command(const std::string& cmd) {
#if defined(_WIN32)
    const std::string wrapped = "\"" + cmd + "\"";
    return std::system(wrapped.c_str());
#else
    return std::system(cmd.c_str());
#endif
}

bool write_text_file(const fs::path& p, const std::string& content, std::string& err) {
    std::error_code ec;
    if (!p.parent_path().empty()) {
        fs::create_directories(p.parent_path(), ec);
    }
    std::ofstream ofs(p, std::ios::binary);
    if (!ofs.is_open()) {
        err = "Failed to write file: " + p.string();
        return false;
    }
    ofs << content;
    return true;
}

std::string find_libruntime(f1ux::TargetPlatform target,
                            const fs::path& cache_dir,
                            const std::string& driver,
                            std::string& out_error) {
    const bool is_host = (target == f1ux::host_default_target());

#ifdef F1UX_RUNTIME_LIB_DIR
    const fs::path build_lib_dir(F1UX_RUNTIME_LIB_DIR);
#else
    const fs::path build_lib_dir("build/lib");
#endif

    if (is_host) {
        const fs::path p_a   = build_lib_dir / "libruntime.a";
        const fs::path p_lib = build_lib_dir / "libruntime.lib";
        const fs::path p_raw = build_lib_dir / "runtime.lib";
        if (fs::exists(p_a))   return p_a.string();
        if (fs::exists(p_lib)) return p_lib.string();
        if (fs::exists(p_raw)) return p_raw.string();
    }

    const fs::path cached = cache_dir / ("libruntime_" + f1ux::target_platform_name(target) + ".a");
    if (fs::exists(cached)) {
        return cached.string();
    }

#ifdef F1UX_SOURCE_DIR
    const fs::path src_root(F1UX_SOURCE_DIR);
#else
    const fs::path src_root(".");
#endif
    const fs::path rt_inc = src_root / "runtime" / "include";
    const fs::path rt_src = src_root / "runtime" / "src";

    const bool is_zig = (driver == "zig" || fs::path(driver).stem() == "zig");
    if (!is_zig || !fs::exists(rt_src / "rt_mem.cpp")) {
        out_error = "Prebuilt libruntime not found for target '" + f1ux::target_platform_name(target) +
                    "'. Build CMake target f1ux_runtime or ensure 'zig' is on PATH for auto cross-build.";
        return "";
    }

    std::error_code ec;
    fs::create_directories(cache_dir, ec);

    const std::string triple = f1ux::Codegen::zig_target_triple(target);
    const fs::path sokol_local = src_root / "third_party" / "sokol";
    const fs::path sokol_fetch = build_lib_dir.parent_path() / "_deps" / "sokol-src";
    fs::path sokol_dir = fs::exists(sokol_local / "sokol_gfx.h") ? sokol_local : sokol_fetch;

    std::vector<std::string> objs;
    const std::vector<std::string> units = {
        "rt_mem.cpp", "rt_ml.cpp", "rt_io.cpp", "rt_gfx.cpp", "rt_gfx3d.cpp",
        "rt_audio.cpp", "rt_math.cpp", "rt_thread.cpp", "rt_net.cpp", "rt_strings.cpp", "rt_os.cpp", "rt_json.cpp",
        "third_party/ufbx.c"
    };
    for (const auto& u : units) {
        const fs::path cpp_path = rt_src / u;
        const fs::path obj_path = cache_dir / (fs::path(u).filename().string() + ".o");
        const bool is_c = (cpp_path.extension() == ".c");
        std::ostringstream cmd;
        cmd << "\"" << driver << "\" " << (is_c ? "cc -std=c11" : "c++ -std=c++20")
            << " -O2 -target " << triple
            << " -I\"" << rt_inc.string() << "\"";
        if (fs::exists(sokol_dir)) {
            cmd << " -I\"" << sokol_dir.string() << "\""
                << " -I\"" << (sokol_dir / "util").string() << "\"";
        }
        if (target == f1ux::TargetPlatform::WindowsX64) {
            cmd << " -DSOKOL_D3D11 -DSOKOL_NO_ENTRY -D_CRT_SECURE_NO_WARNINGS -DWIN32_LEAN_AND_MEAN -DNOMINMAX";
        } else if (target == f1ux::TargetPlatform::MacosX64) {
            cmd << " -DSOKOL_METAL -DSOKOL_NO_ENTRY";
            if (u == "rt_gfx.cpp") {
                cmd << " -x objective-c++";
            }
        } else {
            cmd << " -DSOKOL_GLCORE -DSOKOL_NO_ENTRY";
        }
        cmd << " -c \"" << cpp_path.string() << "\" -o \"" << obj_path.string() << "\"";
        if (exec_command(cmd.str()) != 0) {
            out_error = "Failed to cross-compile runtime unit " + u + " for " +
                        f1ux::target_platform_name(target);
            return "";
        }
        objs.push_back(obj_path.string());
    }

    std::ostringstream ar_cmd;
    ar_cmd << "\"" << driver << "\" ar rcs \"" << cached.string() << "\"";
    for (const auto& o : objs) {
        ar_cmd << " \"" << o << "\"";
    }
    if (exec_command(ar_cmd.str()) != 0) {
        out_error = "Failed to archive cross-compiled libruntime";
        return "";
    }
    return cached.string();
}

bool expr_uses_gfx(const f1ux::Expr* e) {
    if (!e) return false;
    if (e->kind == f1ux::Expr::Kind::MethodCall && e->lhs && e->lhs->kind == f1ux::Expr::Kind::Var &&
        (e->lhs->str_val == "gfx" || e->lhs->str_val == "gfx3d" || e->lhs->str_val == "input")) {
        return true;
    }
    if (e->kind == f1ux::Expr::Kind::Call || e->kind == f1ux::Expr::Kind::Var) {
        const std::string& n = e->str_val;
        if (n.rfind("f1ux_gfx_", 0) == 0 || n.rfind("f1ux_gfx3d_", 0) == 0 ||
            n.rfind("gfx_", 0) == 0 || n.rfind("f1ux_draw_", 0) == 0 ||
            n.rfind("f1ux_ui_", 0) == 0 || n.rfind("f1ux_begin_", 0) == 0 ||
            n.rfind("f1ux_end_", 0) == 0 || n.rfind("f1ux_key_", 0) == 0 ||
            n.rfind("f1ux_mouse_", 0) == 0 || n == "f1ux_delta_time" ||
            n == "f1ux_elapsed_time" || n == "f1ux_fps" || n == "f1ux_load_obj" ||
            n == "f1ux_unload_mesh" || n == "f1ux_set_cursor_locked" ||
            n == "f1ux_is_cursor_locked" || n == "f1ux_screen_width" ||
            n == "f1ux_screen_height" || n == "f1ux_color" ||
            n == "f1ux_color_hex") {
            return true;
        }
    }
    if (expr_uses_gfx(e->lhs.get()) || expr_uses_gfx(e->rhs.get())) return true;
    for (const auto& a : e->args) {
        if (expr_uses_gfx(a.get())) return true;
    }
    return false;
}

bool stmt_uses_gfx(const f1ux::Stmt* s) {
    if (!s) return false;
    if (expr_uses_gfx(s->expr.get()) || expr_uses_gfx(s->range_start.get()) || expr_uses_gfx(s->range_end.get())) {
        return true;
    }
    for (const auto& sub : s->body) {
        if (stmt_uses_gfx(sub.get())) return true;
    }
    for (const auto& sub : s->else_body) {
        if (stmt_uses_gfx(sub.get())) return true;
    }
    return false;
}

bool module_uses_gfx(const f1ux::ModuleAST& mod) {
    for (const auto& fn : mod.functions) {
        for (const auto& st : fn.body) {
            if (stmt_uses_gfx(st.get())) return true;
        }
    }
    return false;
}

bool module_uses_audio(const f1ux::ModuleAST& mod) {
    for (const auto& m : mod.imported_modules) {
        if (m == "audio") return true;
    }
    return false;
}

void append_platform_runtime_libs(std::ostringstream& cmd,
                                  f1ux::TargetPlatform target,
                                  bool with_gfx,
                                  bool with_audio) {
    if (target == f1ux::TargetPlatform::WindowsX64) {
        if (with_gfx) {
            cmd << " -ld3d11 -ldxgi -luser32 -lgdi32 -lshell32 -lole32";
        } else if (with_audio) {
            cmd << " -lole32";
        }
        cmd << " -lws2_32 -lshell32";
    } else if (target == f1ux::TargetPlatform::MacosX64) {
        if (with_gfx) {
#ifdef F1UX_RUNTIME_LIB_DIR
            const fs::path glfw_a = fs::path(F1UX_RUNTIME_LIB_DIR) / "libglfw3.a";
            if (fs::exists(glfw_a)) {
                cmd << " \"" << glfw_a.string() << "\"";
            }
#endif
            cmd << " -framework Cocoa -framework IOKit -framework CoreVideo -framework OpenGL";
        }
        if (with_audio) {
            cmd << " -framework CoreAudio -framework AudioToolbox";
        }
    } else {
        if (with_gfx) {
            cmd << " -lGL -lX11 -lXi -lXcursor";
        }
        cmd << " -lpthread -ldl -lm";
    }
}

bool link_executable(const std::string& obj_path,
                     const std::string& out_exe,
                     const std::string& runtime_lib,
                     const f1ux::F1uxProjectConfig& cfg,
                     const f1ux::ModuleAST& mod,
                     const std::string& driver,
                     std::string& out_error,
                     bool is_shared = false) {
    if (driver.empty()) {
        out_error = "No linker driver found (install 'zig' or 'clang' + 'lld')";
        return false;
    }

    const bool is_zig   = (driver == "zig" || fs::path(driver).stem() == "zig");
    const bool is_clang = (!is_zig && fs::path(driver).stem().string().find("clang") != std::string::npos);

    std::ostringstream cmd;
    if (is_zig) {
        cmd << "\"" << driver << "\" c++ -target " << f1ux::Codegen::zig_target_triple(cfg.target);
    } else {
        cmd << "\"" << driver << "\"";
        if (is_clang) {
            cmd << " -target " << f1ux::Codegen::clang_target_triple(cfg.target);
            if (cfg.target != f1ux::TargetPlatform::MacosX64) {
                cmd << " -fuse-ld=lld";
            }
        }
    }

    cmd << " -O" << std::clamp(cfg.opt_level, 0, 3);
    if (is_shared) {
        cmd << " -shared";
        if (cfg.target == f1ux::TargetPlatform::LinuxX64) {
            cmd << " -Wl,--export-dynamic";
        } else if (cfg.target == f1ux::TargetPlatform::MacosX64) {
            cmd << " -Wl,-undefined,dynamic_lookup";
        }
    }
    cmd << " \"" << obj_path << "\" \"" << runtime_lib << "\"";

    for (const auto& dir : cfg.lib_paths) {
        const fs::path p = fs::path(dir).is_absolute() ? fs::path(dir) : (fs::path(cfg.root_dir) / dir);
        cmd << " -L\"" << p.string() << "\"";
    }

    auto append_lib = [&](const std::string& lib) {
        if (lib.empty() || lib == "c" || lib == "runtime" || lib == "f1ux_runtime") {
            return;
        }
        if (lib.find('/') != std::string::npos || lib.find('\\') != std::string::npos ||
            lib.ends_with(".a") || lib.ends_with(".lib") || lib.ends_with(".so") || lib.ends_with(".dll")) {
            const fs::path lp = fs::path(lib).is_absolute() ? fs::path(lib) : (fs::path(cfg.root_dir) / lib);
            cmd << " \"" << lp.string() << "\"";
        } else {
            cmd << " -l" << lib;
        }
    };

    for (const auto& lib : cfg.libs) {
        append_lib(lib);
    }
    for (const auto& lib : mod.linked_libs) {
        if (std::find(cfg.libs.begin(), cfg.libs.end(), lib) == cfg.libs.end()) {
            append_lib(lib);
        }
    }

    if (driver == "clang") {
        cmd << " -lstdc++";
    }
    append_platform_runtime_libs(cmd, cfg.target, module_uses_gfx(mod), module_uses_audio(mod));
    cmd << " -o \"" << out_exe << "\"";

    const int rc = exec_command(cmd.str());
    if (rc != 0) {
        out_error = "Link failed (exit " + std::to_string(rc) + "):\n  " + cmd.str();
        return false;
    }
    return true;
}

bool link_freestanding_elf(const std::string& obj_path,
                           const std::string& out_elf,
                           const f1ux::F1uxProjectConfig& cfg,
                           const std::string& driver,
                           std::string& out_error) {
    if (driver.empty()) {
        out_error = "No linker driver found (install 'zig' or 'clang' + 'lld')";
        return false;
    }
    const bool is_zig   = (driver == "zig" || fs::path(driver).stem() == "zig");
    const bool is_clang = (!is_zig && fs::path(driver).stem().string().find("clang") != std::string::npos);

    std::ostringstream cmd;
    if (is_zig) {
        cmd << "\"" << driver << "\" cc -target " << f1ux::Codegen::zig_target_triple(cfg.target)
            << " -nostdlib \"" << obj_path << "\" -o \"" << out_elf << "\"";
    } else {
        cmd << "\"" << driver << "\"";
        if (is_clang) {
            cmd << " -target " << f1ux::Codegen::clang_target_triple(cfg.target);
            if (cfg.target != f1ux::TargetPlatform::MacosX64) {
                cmd << " -fuse-ld=lld";
            }
        }
        cmd << " -nostdlib \"" << obj_path << "\" -o \"" << out_elf << "\"";
    }
    const int rc = exec_command(cmd.str());
    if (rc != 0) {
        out_error = "Freestanding link failed (exit " + std::to_string(rc) + "):\n  " + cmd.str();
        return false;
    }
    return true;
}

int cmd_new(const std::string& name) {
    if (name.empty()) {
        std::cerr << "Usage: f1ux new <project_name>\n";
        return 1;
    }
    const fs::path root(name);
    if (fs::exists(root)) {
        std::cerr << "Error: directory '" << name << "' already exists.\n";
        return 1;
    }

    const std::string proj_toml =
        "[project]\n"
        "name = \"" + name + "\"\n"
        "entry = \"src/main.f1x\"\n"
        "target = \"" + f1ux::target_platform_name(f1ux::host_default_target()) + "\"\n"
        "opt_level = 2\n"
        "simd = \"auto\"\n"
        "\n"
        "[dependencies]\n"
        "libs = []\n"
        "lib_paths = []\n"
        "includes = [\"include\"]\n";

    const std::string header_f1xh =
        "# F1ux FFI Header: внешние C-функции без манглинга имён\n"
        "extern \"m\":\n"
        "    fn sqrt(x: f64) -> f64\n";

    const std::string main_f1x =
        "import \"ffi_math.f1xh\"\n"
        "\n"
        "fn main() -> i32:\n"
        "    print(\"F1ux project initialized!\")\n"
        "    let r: f64 = sqrt(144.0)\n"
        "    print(\"sqrt(144) =\", r)\n"
        "\n"
        "    let a = randn(4, 4)\n"
        "    let b = randn(4, 4)\n"
        "    let c = zeros(4, 4)\n"
        "    matmul(a, b, c)\n"
        "    relu(c, c)\n"
        "    print(c)\n"
        "\n"
        "    f1ux_tensor_destroy(a)\n"
        "    f1ux_tensor_destroy(b)\n"
        "    f1ux_tensor_destroy(c)\n"
        "    return 0\n";

    const std::string agents_md =
        "# F1ux Project Guide (for AI Agents & Developers)\n\n"
        "## Syntax Rules\n"
        "- Python-style 4-space indentation with `:`. No `{ }`, no `;`.\n"
        "- Variables: `let x: i64 = 1`, `let mut y = 2.0`.\n"
        "- Structs & methods: `struct Foo:` with `fn update(self, dt: f64):` (`self` is `ptr[Foo]`).\n"
        "- Struct literals use parentheses: `Foo(1.0, 2.0)` (never `Foo { ... }`).\n"
        "- Dynamic lists (arena-backed): `let xs: list[i64] = arena.list[i64]()` -> `.push(v)`, `.pop()`, `.len`, `.clear()`, `xs[i]`.\n"
        "- 2D tensor indexing: `t[i][j]` (never `t[i, j]`).\n\n"
        "## CLI Workflow\n"
        "- `f1ux check src/main.f1x` — fast syntax & type check\n"
        "- `f1ux doc [module]` — print exact stdlib signatures (`io`, `mem`, `json`, `net`, `archive`, `ml`, `strings`, `os`, `gfx`, `input`, `math`, `thread`)\n"
        "- `f1ux run` — compile and run project\n";

    std::string err;
    if (!write_text_file(root / "project.f1xproj", proj_toml, err) ||
        !write_text_file(root / "include" / "ffi_math.f1xh", header_f1xh, err) ||
        !write_text_file(root / "src" / "main.f1x", main_f1x, err) ||
        !write_text_file(root / "AGENTS.md", agents_md, err)) {
        std::cerr << "Error: " << err << "\n";
        return 1;
    }

    std::cout << "Created F1ux project '" << name << "':\n"
              << "  " << (root / "project.f1xproj").string() << "\n"
              << "  " << (root / "src" / "main.f1x").string() << "\n"
              << "  " << (root / "include" / "ffi_math.f1xh").string() << "\n"
              << "  " << (root / "AGENTS.md").string() << "\n";
    return 0;
}

bool build_project_internal(const f1ux::F1uxProjectConfig& cfg,
                            bool emit_asm_only,
                            bool build_lib,
                            bool link_nostdlib,
                            fs::path& out_artifact_path,
                            bool build_shared = false) {
    const fs::path root(cfg.root_dir.empty() ? "." : cfg.root_dir);
    const fs::path entry_path = fs::path(cfg.entry).is_absolute() ? fs::path(cfg.entry) : (root / cfg.entry);

    std::vector<std::string> include_dirs;
    include_dirs.push_back(root.string());
    include_dirs.push_back(entry_path.parent_path().string());
    for (const auto& inc : cfg.includes) {
        const fs::path p = fs::path(inc).is_absolute() ? fs::path(inc) : (root / inc);
        include_dirs.push_back(p.string());
    }

    f1ux::Codegen codegen;
    f1ux::ModuleAST mod;
    std::string err;
    if (!codegen.parse_file(entry_path.string(), include_dirs, mod, err)) {
        std::cerr << "Parse error: " << err << "\n";
        return false;
    }

    f1ux::CodegenOptions opts;
    opts.target           = cfg.target;
    opts.opt_level        = cfg.opt_level;
    opts.simd             = cfg.simd;
    opts.build_static_lib = build_lib || build_shared;
    opts.freestanding     = cfg.freestanding;
    opts.kernel_mode      = cfg.kernel_mode;
    opts.compiler_driver  = f1ux::Codegen::find_cross_toolchain();

    std::string asm_text;
    if (!codegen.emit_assembly(mod, opts, asm_text, err)) {
        std::cerr << "Codegen error: " << err << "\n";
        return false;
    }

    const std::string tname   = f1ux::target_platform_name(cfg.target);
    const fs::path build_dir  = root / "build" / tname;
    const fs::path asm_path   = build_dir / (cfg.name + ".s");
    const fs::path obj_path   = build_dir / (cfg.name + f1ux::Codegen::object_extension(cfg.target));

    if (!write_text_file(asm_path, asm_text, err)) {
        std::cerr << "Error: " << err << "\n";
        return false;
    }
    if (emit_asm_only) {
        out_artifact_path = asm_path;
        std::cout << "Emitted assembly: " << asm_path.string() << "\n";
        return true;
    }

    if (!codegen.assemble_object(asm_path.string(), obj_path.string(), opts, err)) {
        std::cerr << "Assemble error: " << err << "\n";
        return false;
    }

    if (build_lib) {
        const fs::path lib_path = build_dir / (cfg.name + ".f1xlib");
        if (!codegen.package_f1xlib(obj_path.string(), lib_path.string(), opts, err)) {
            std::cerr << "Archive error: " << err << "\n";
            return false;
        }
        out_artifact_path = lib_path;
        std::cout << "Built static F1ux module: " << lib_path.string() << "\n";
        return true;
    }

    if (cfg.freestanding) {
        if (link_nostdlib) {
            const fs::path elf_path = build_dir / (cfg.name + f1ux::Codegen::executable_extension(cfg.target));
            if (!link_freestanding_elf(obj_path.string(), elf_path.string(), cfg, opts.compiler_driver, err)) {
                std::cerr << "Link error: " << err << "\n";
                return false;
            }
            out_artifact_path = elf_path;
            std::cout << "Built freestanding [" << tname << ", O" << cfg.opt_level << "]: " << elf_path.string() << "\n";
            return true;
        }
        out_artifact_path = obj_path;
        std::cout << "Built freestanding object [" << tname << ", O" << cfg.opt_level << "]: " << obj_path.string() << "\n";
        return true;
    }

    const fs::path rt_cache = root / "build" / "runtime_cache";
    const std::string rt_lib = find_libruntime(cfg.target, rt_cache, opts.compiler_driver, err);
    if (rt_lib.empty()) {
        std::cerr << "Runtime error: " << err << "\n";
        return false;
    }

    std::string out_ext = f1ux::Codegen::executable_extension(cfg.target);
    if (build_shared) {
        if (cfg.target == f1ux::TargetPlatform::WindowsX64) out_ext = ".dll";
        else if (cfg.target == f1ux::TargetPlatform::MacosX64) out_ext = ".dylib";
        else out_ext = ".so";
    }
    const fs::path exe_path = build_dir / (cfg.name + out_ext);
    if (!link_executable(obj_path.string(), exe_path.string(), rt_lib, cfg, mod, opts.compiler_driver, err, build_shared)) {
        std::cerr << "Link error: " << err << "\n";
        return false;
    }

    out_artifact_path = exe_path;
    std::cout << (build_shared ? "Built shared [" : "Built [")
              << tname << ", O" << cfg.opt_level << "]: " << exe_path.string() << "\n";
    return true;
}

int cmd_doc(const std::string& mod) {
    struct ModDoc { const char* name; const char* summary; const char* body; };
    static const ModDoc docs[] = {
        {"io", "File system, hashing & diagnostics",
         "  io.read_file(path: str, arena: ptr) -> str\n"
         "  io.write_file(path: str, data: str) -> bool\n"
         "  io.file_exists(path: str) -> bool\n"
         "  io.mkdir(path: str) -> bool\n"
         "  io.is_dir(path: str) -> bool\n"
         "  io.remove(path: str) -> bool\n"
         "  io.remove_tree(path: str) -> bool\n"
         "  io.remove_tree_in(root_dir: str, path: str) -> bool\n"
         "  io.copy_file(src: str, dst: str) -> bool\n"
         "  io.list_dir(path: str, arena: ptr) -> slice[str]\n"
         "  io.sha256(path: str, arena: ptr) -> str\n"
         "  io.sha256_str(data: str, arena: ptr) -> str\n"
         "  io.mmap_open(path: str) -> ptr | io.mmap_data(mf) -> ptr | io.mmap_size(mf) -> i64 | io.mmap_close(mf)\n"
         "  io.last_error() -> str\n"},
        {"mem", "Arena allocator & dynamic list[T]",
         "  mem.arena_create(capacity_bytes: i64) -> ptr\n"
         "  arena.alloc[T](count: i64) -> ptr[T]\n"
         "  arena.list[T](cap?: i64) -> list[T]\n"
         "  mem.list[T](arena: ptr, cap?: i64) -> list[T]\n"
         "  arena.used() -> i64 | arena.reset() | arena.destroy()\n"
         "  list[T]: .push(val: T), .pop() -> T, .len() -> i64, .len, .clear(), xs[i]\n"},
        {"json", "JSON parser over mem.Arena",
         "  json.parse(text: str, arena: ptr) -> ptr\n"
         "  json.is_valid(val: ptr) -> bool\n"
         "  json.has(obj: ptr, key: str) -> bool\n"
         "  json.get(obj: ptr, key: str) -> ptr\n"
         "  json.get_str(obj: ptr, key: str) -> str\n"
         "  json.get_i64(obj: ptr, key: str) -> i64\n"
         "  json.get_f64(obj: ptr, key: str) -> f64\n"
         "  json.get_bool(obj: ptr, key: str) -> bool\n"
         "  json.len(val: ptr) -> i64\n"
         "  json.elem(arr: ptr, idx: i64) -> ptr\n"
         "  json.as_str(val: ptr) -> str | as_i64 | as_f64 | as_bool\n"
         "  json.last_error() -> str\n"},
        {"net", "HTTP(S) & TCP sockets",
         "  net.http_get(url: str, arena: ptr) -> str\n"
         "  net.download_file(url: str, dest_path: str) -> bool\n"
         "  net.tcp_connect(host: str, port: i32) -> i64\n"
         "  net.tcp_listen(port: i32) -> i64 | tcp_accept(srv: i64) -> i64\n"
         "  net.send(sock: i64, data: ptr, len: i64) -> i32\n"
         "  net.recv(sock: i64, buf: ptr, len: i64) -> i32\n"
         "  net.close(sock: i64) | net.last_error() -> str\n"},
        {"archive", "Safe tar/zip pack & extract",
         "  archive.pack(src_dir: str, archive_path: str) -> bool\n"
         "  archive.extract(archive_path: str, dest_dir: str) -> bool\n"
         "  archive.last_error() -> str\n"},
        {"ml", "Tensors, GGUF, quantized matmul, GPU & Training API",
         "  zeros(rows, cols) / randn(rows, cols) / matmul(a, b, c)\n"
         "  ml.has_cuda() -> bool | ml.has_rocm() -> bool | ml.device() -> str\n"
         "  ml.gguf_open(path: str) -> ptr | ml.gguf_tensor(gguf, name: str) -> tensor\n"
         "  ml.matmul_q4_k(x, qdata, out, M, N, K) / matmul_q6_k / matmul_q8_0\n"
         "  ml.rms_norm / ml.rope / ml.softmax / ml.silu / ml.gelu / ml.argmax\n"
         "  In-place: ml.rms_norm_into / silu_inplace / silu_mul_into / add_inplace / mul_inplace\n"
         "            ml.rope_inplace / rope_neox_inplace / softmax_inplace / attention_step_into\n"
         "            ml.matmul_q4_k_into / matmul_q6_k_into / matmul_q8_0_into | ml.gpu_sync() / to_cpu(t)\n"
         "  Views:    ml.tensor_slice(t, dim, start, end) | ml.tensor_transpose(t) | ml.tensor_reshape(t, r, c) | ml.is_contiguous(t)\n"
         "  ml.tokenizer_load(gguf: ptr) -> ptr | ml.tokenizer_encode / decode\n"
         "  Training: ml.grad(t) -> tensor | ml.zero_grad(t) | ml.seed(seed)\n"
         "  Backward: ml.matmul_backward / add_backward / bias_add_backward\n"
         "            ml.relu_backward / gelu_backward / silu_backward / softmax_backward\n"
         "            ml.rmsnorm_backward / embedding_backward / embedding_backward_batch\n"
         "  Losses:   ml.mse_loss / mse_loss_backward | ml.cross_entropy_loss / _backward\n"
         "  Optim:    ml.sgd_create / sgd_step / sgd_set_lr / sgd_destroy\n"
         "            ml.adamw_create / adamw_step / adamw_set_lr / adamw_destroy\n"
         "            ml.clip_grad_norm(params, max_norm) | ml.cosine_annealing_lr(...)\n"
         "  Init/IO:  ml.xavier_uniform / ml.kaiming_normal | ml.save_safetensors / load_safetensors_into\n"},
        {"strings", "String utilities",
         "  strings.contains(s: str, sub: str) -> bool\n"
         "  strings.starts_with(s: str, prefix: str) -> bool\n"
         "  strings.trim(s: str) -> str\n"
         "  strings.split(s: str, delim: str, arena: ptr) -> slice[str]\n"
         "  strings.parse_i64(s: str) -> i64 | strings.parse_f32(s: str) -> f32\n"
         "  strings.from_i64(val: i64, ar: ptr) -> str | strings.from_f32(val: f32, prec: i32, ar: ptr) -> str\n"
         "  strings.concat(a: str, b: str, ar: ptr) -> str\n"},
        {"os", "Process args, env & shell",
         "  os.args() -> slice[str] | os.env(name: str) -> str | os.exit(code: i32)\n"
         "  f1ux_run_command(cmd: str) -> i32\n"},
        {"gfx", "2D/3D Window, Sokol rendering & 2-pass UI Layout Engine",
         "  gfx.Window(title: str, w: i32, h: i32) -> ptr\n"
         "  win.is_open() -> bool | win.clear(color: vec4) | win.present() | win.close()\n"
         "  win.draw_rect / draw_circle / draw_line / text\n"
         "  Sprites: gfx.load_texture(path: str) -> Texture2D (.destroy())\n"
         "           win.draw_texture(tex, x, y, w, h, tint?) | win.draw_sprite(tex, sx, sy, sw, sh, dx, dy, dw, dh, rot?, tint?)\n"
         "  Cam2D:   gfx.Camera2D(target: vec2, offset: vec2, zoom=1.0, rotation=0.0) | gfx.begin_2d(cam) / gfx.end_2d()\n"
         "  Layout: gfx.begin_row(padding, gap, w, h, bg) / gfx.end_row()\n"
         "          gfx.begin_col(padding, gap, w, h, bg) / gfx.end_col()\n"
         "  Widgets: gfx.label(text, size, color) | gfx.button(id, text) -> bool\n"
         "           gfx.slider_float(id, label, val_ptr, min, max) -> bool | gfx.slider_int(...)\n"
         "           gfx.checkbox(id, label, checked_ptr) -> bool | gfx.progressbar(progress, h)\n"},
        {"gfx3d", "Native 3D rendering (OBJ, FBX, Skinning, Textures, Custom Shaders)",
         "  Structs: gfx3d.Camera(pos, target, up, fov, near, far), Mesh, SkinnedMesh, Texture, Shader\n"
         "  Frame:   gfx3d.begin(win, cam) / gfx3d.end() | gfx3d.wireframe(enabled)\n"
         "  Lights:  gfx3d.ambient(color, intensity) | light_dir(dir, color, intensity)\n"
         "           gfx3d.light_point(pos, color, radius, intensity)\n"
         "  Meshes:  mesh_create(...) | mesh_cube(size) | mesh_sphere(r, rings) | mesh_plane(w, d)\n"
         "           load_obj(path, ar) | load_fbx(path, ar) | load_skinned_fbx(path, ar) -> SkinnedMesh | load_texture(path)\n"
         "           SkinnedMesh: .update(anim_index: i32, time: f32) | .destroy()\n"
         "  Shaders: shader_load(vs, fs) | shader_from_source(vs, fs) | use_shader(sh) | use_shader_default()\n"
         "  Draw:    draw_mesh(m, pos, rot, scale, color) | draw_skinned_mesh(sm, pos, rot, scale, color)\n"
         "           draw_mesh_tex(...) | draw_mesh_mat(...) | draw_line_3d(p1, p2, color) | draw_grid(slices, spacing)\n"
         "  Raycast: gfx3d.screen_to_ray(win, cam, screen_pos: vec2) -> Ray\n"},
        {"input", "Keyboard, mouse & gamepad state",
         "  input.key_down(key: i32) -> bool | key_pressed(key: i32) -> bool\n"
         "  input.mouse_pos() -> vec2 | mouse_down(btn: i32) -> bool | mouse_pressed(btn: i32) -> bool\n"
         "  input.gamepad_connected(pad_id=0) -> bool | gamepad_button(pad_id, btn) -> bool | gamepad_axis(pad_id, axis) -> f32\n"},
        {"math", "Math, linear algebra, collisions & PRNG",
         "  sqrt, sin, cos, tan, exp, log, pow, abs, min, max, clamp, lerp, dot, cross, length, normalize\n"
         "  Collisions: AABB(min, max), Sphere(center, radius), Ray(origin, dir), RayHit(hit, distance, point, normal)\n"
         "              check_aabb(a, b) | check_sphere(a, b) | check_aabb_sphere(box, s)\n"
         "              raycast_aabb(ray, box) -> RayHit | raycast_sphere(ray, s) -> RayHit\n"
         "  PRNG:       seed(s: i64) | rand_i32(min, max) -> i32 | rand_f32() -> f32 | rand_range(min, max) -> f32\n"},
        {"thread", "OS threads & mutexes",
         "  thread.spawn(fn_ptr, arg: ptr) -> ptr | thread.join(t: ptr)\n"
         "  thread.mutex_create() -> ptr | mutex_lock | mutex_unlock | mutex_destroy\n"},
        {"audio", "Sound effects & streaming music (miniaudio)",
         "  audio.init() -> bool | audio.shutdown() | audio.set_master_volume(vol: f32)\n"
         "  audio.load_sound(path: str) -> Sound\n"
         "    Sound: .play() | .stop() | .set_volume(vol: f32) | .set_pitch(p: f32) | .destroy()\n"
         "  audio.load_music(path: str) -> Music\n"
         "    Music: .play() | .pause() | .stop() | .set_loop(loop: bool) | .set_volume(vol: f32) | .is_playing() -> bool | .destroy()\n"}
    };
    if (mod.empty()) {
        std::cout << "F1ux Standard Library Modules (run 'f1ux doc <module>' for signatures):\n\n";
        for (const auto& d : docs) {
            std::cout << "  " << d.name;
            for (size_t k = std::strlen(d.name); k < 10; ++k) std::cout << ' ';
            std::cout << " - " << d.summary << "\n";
        }
        return 0;
    }
    for (const auto& d : docs) {
        if (mod == d.name) {
            std::cout << "[" << d.name << "] " << d.summary << "\n\n" << d.body;
            return 0;
        }
    }
    std::cerr << "Unknown module '" << mod << "'. Run 'f1ux doc' to list modules.\n";
    return 1;
}

void print_usage() {
    std::cout << "F1ux Compiler & Build Driver"
#ifdef F1UX_VERSION
              << " v" << F1UX_VERSION
#endif
              << "\n\n"
              << "Usage:\n"
              << "  f1ux new <name>                                Create a new project\n"
              << "  f1ux build [--target <os-arch>] [--release]    Build project from project.f1xproj\n"
              << "             [--lib] [--shared] [--emit-asm] [--freestanding] [--kernel-mode] [-nostdlib] [--project <path>]\n"
              << "  f1ux run   [<file.f1x>] [--target <os-arch>] [--release]    Build and run project or file\n"
              << "  f1ux compile <file.f1x> [-o <out>] [--target <os-arch>] [--release]\n"
              << "             [--lib] [--shared] [--emit-asm] [--freestanding] [--kernel-mode] [-nostdlib]\n"
              << "  f1ux check   <file.f1x>                        Type-check and validate code\n"
              << "  f1ux doc     [module]                          Show stdlib module signatures\n"
              << "  f1ux bench   <file.f1x>                        Compile (-O3, AVX2) and benchmark (100 runs)\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        print_usage();
        return 0;
    }

    if (cmd == "doc") {
        return cmd_doc(argc >= 3 ? argv[2] : "");
    }

    if (cmd == "new") {
        if (argc < 3) {
            std::cerr << "Error: missing project name.\n";
            return 1;
        }
        return cmd_new(argv[2]);
    }

    if (cmd == "build" || cmd == "run") {
        std::string proj_path = "project.f1xproj";
        std::string single_file;
        std::string target_override;
        bool release       = false;
        bool build_lib     = false;
        bool build_shared  = false;
        bool emit_asm      = false;
        bool freestanding  = false;
        bool kernel_mode   = false;
        bool link_nostdlib = false;
        std::vector<std::string> app_args;

        for (int i = 2; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--") {
                for (int j = i + 1; j < argc; ++j) app_args.emplace_back(argv[j]);
                break;
            }
            if (arg == "--target" && i + 1 < argc) {
                target_override = argv[++i];
            } else if (arg == "--project" && i + 1 < argc) {
                proj_path = argv[++i];
            } else if (arg == "--release") {
                release = true;
            } else if (arg == "--lib") {
                build_lib = true;
            } else if (arg == "--shared") {
                build_shared = true;
            } else if (arg == "--emit-asm") {
                emit_asm = true;
            } else if (arg == "--freestanding") {
                freestanding = true;
            } else if (arg == "--kernel-mode") {
                kernel_mode  = true;
                freestanding = true;
            } else if (arg == "-nostdlib") {
                link_nostdlib = true;
            } else if (!arg.empty() && arg[0] != '-' && single_file.empty()) {
                single_file = arg;
            } else {
                std::cerr << "Unknown option: " << arg << "\n";
                return 1;
            }
        }

        f1ux::F1uxProjectConfig cfg;
        std::string err;
        if (!single_file.empty()) {
            const fs::path input_path(single_file);
            cfg.target    = f1ux::host_default_target();
            cfg.opt_level = 2;
            cfg.root_dir  = input_path.parent_path().empty() ? "." : input_path.parent_path().string();
            cfg.entry     = input_path.filename().string();
            cfg.name      = input_path.stem().string();
        } else if (!f1ux::load_f1xproj(proj_path, cfg, err)) {
            std::cerr << "Error: " << err << "\n";
            return 1;
        }
        if (freestanding) cfg.freestanding = true;
        if (kernel_mode) {
            cfg.kernel_mode  = true;
            cfg.freestanding = true;
        }
        if (!target_override.empty()) {
            const auto parsed = f1ux::parse_target_platform(target_override);
            if (!parsed) {
                std::cerr << "Error: invalid --target '" << target_override
                          << "' (expected linux-x64 | windows-x64 | macos-x64)\n";
                return 1;
            }
            cfg.target = *parsed;
        }
        if (release) {
            cfg.opt_level = 3;
        }

        fs::path artifact;
        if (!build_project_internal(cfg, emit_asm, build_lib, link_nostdlib, artifact, build_shared)) {
            return 1;
        }

        if (cmd == "run") {
            if (build_lib || build_shared || emit_asm) {
                std::cerr << "Error: cannot run when --lib, --shared or --emit-asm is set.\n";
                return 1;
            }
            if (cfg.target != f1ux::host_default_target()) {
                std::cerr << "Cannot execute cross-compiled binary for "
                          << f1ux::target_platform_name(cfg.target) << " on this host.\n";
                return 1;
            }
            std::ostringstream run_cmd;
            run_cmd << "\"" << fs::absolute(artifact).string() << "\"";
            for (const auto& a : app_args) {
                run_cmd << " \"" << a << "\"";
            }
            return exec_command(run_cmd.str());
        }
        return 0;
    }

    if (cmd == "compile") {
        if (argc < 3) {
            std::cerr << "Usage: f1ux compile <file.f1x> [-o <out>] [--target <os-arch>]\n";
            return 1;
        }
        f1ux::F1uxProjectConfig cfg;
        cfg.target    = f1ux::host_default_target();
        cfg.opt_level = 2;

        const fs::path input_path(argv[2]);
        cfg.root_dir = input_path.parent_path().empty() ? "." : input_path.parent_path().string();
        cfg.entry    = input_path.filename().string();
        cfg.name     = input_path.stem().string();

        std::string explicit_out;
        bool build_lib     = false;
        bool build_shared  = false;
        bool emit_asm      = false;
        bool link_nostdlib = false;

        for (int i = 3; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "-o" && i + 1 < argc) {
                explicit_out = argv[++i];
            } else if (arg == "--target" && i + 1 < argc) {
                const auto parsed = f1ux::parse_target_platform(argv[++i]);
                if (!parsed) {
                    std::cerr << "Error: invalid target\n";
                    return 1;
                }
                cfg.target = *parsed;
            } else if (arg == "--release") {
                cfg.opt_level = 3;
            } else if (arg == "--lib") {
                build_lib = true;
            } else if (arg == "--shared") {
                build_shared = true;
            } else if (arg == "--emit-asm") {
                emit_asm = true;
            } else if (arg == "--freestanding") {
                cfg.freestanding = true;
            } else if (arg == "--kernel-mode") {
                cfg.kernel_mode  = true;
                cfg.freestanding = true;
            } else if (arg == "-nostdlib") {
                link_nostdlib = true;
            } else {
                std::cerr << "Unknown option: " << arg << "\n";
                return 1;
            }
        }

        fs::path artifact;
        if (!build_project_internal(cfg, emit_asm, build_lib, link_nostdlib, artifact, build_shared)) {
            return 1;
        }
        if (!explicit_out.empty() && artifact != fs::path(explicit_out)) {
            std::error_code ec;
            fs::copy_file(artifact, explicit_out, fs::copy_options::overwrite_existing, ec);
            if (ec) {
                std::cerr << "Warning: could not copy output to " << explicit_out << ": " << ec.message() << "\n";
            }
        }
        return 0;
    }

    if (cmd == "check") {
        if (argc < 3) {
            std::cerr << "Usage: f1ux check <file.f1x>\n";
            return 1;
        }
        const fs::path input_path(argv[2]);
        std::vector<std::string> include_dirs;
        include_dirs.push_back(input_path.parent_path().empty() ? "." : input_path.parent_path().string());
        f1ux::Codegen codegen;
        f1ux::ModuleAST mod;
        std::string err;
        if (!codegen.parse_file(input_path.string(), include_dirs, mod, err)) {
            std::cerr << "Parse error: " << err << "\n";
            return 1;
        }
        f1ux::CodegenOptions opts;
        opts.target = f1ux::host_default_target();
        opts.opt_level = 2;
        std::string asm_text;
        if (!codegen.emit_assembly(mod, opts, asm_text, err)) {
            std::cerr << "Codegen error: " << err << "\n";
            return 1;
        }
        std::cout << "Check OK: " << input_path.string() << "\n";
        return 0;
    }

    if (cmd == "bench") {
        if (argc < 3) {
            std::cerr << "Usage: f1ux bench <file.f1x>\n";
            return 1;
        }
        const fs::path input_path(argv[2]);
        f1ux::F1uxProjectConfig cfg;
        cfg.target    = f1ux::host_default_target();
        cfg.opt_level = 3;
        cfg.simd      = f1ux::SimdMode::Avx2;
        cfg.root_dir  = input_path.parent_path().empty() ? "." : input_path.parent_path().string();
        cfg.entry     = input_path.filename().string();
        cfg.name      = input_path.stem().string() + "_bench";

        fs::path exe_path;
        if (!build_project_internal(cfg, false, false, false, exe_path)) {
            return 1;
        }
        const std::string run_cmd = "\"" + fs::absolute(exe_path).string() + "\" > "
#if defined(_WIN32)
            "NUL 2>&1";
#else
            "/dev/null 2>&1";
#endif
        if (exec_command(run_cmd) != 0) {
            std::cerr << "Warmup failed\n";
            return 1;
        }
        constexpr int kRuns = 100;
        double min_us = 1e18, max_us = 0.0, sum_us = 0.0;
        for (int i = 0; i < kRuns; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            const int rc = exec_command(run_cmd);
            const auto t1 = std::chrono::steady_clock::now();
            if (rc != 0) {
                std::cerr << "Benchmark run " << i << " failed\n";
                return 1;
            }
            const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            min_us = std::min(min_us, us);
            max_us = std::max(max_us, us);
            sum_us += us;
        }
        std::cout << "Bench (" << kRuns << " runs, -O3 AVX2) [" << input_path.filename().string() << "]: "
                  << "MIN = " << min_us << " us | AVG = " << (sum_us / kRuns) << " us | MAX = " << max_us << " us\n";
        return 0;
    }

    std::cerr << "Unknown command: " << cmd << "\n";
    print_usage();
    return 1;
}
