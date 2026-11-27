#pragma once

#include <optional>
#include <string>
#include <vector>

namespace f1ux {

enum class TargetPlatform {
    LinuxX64,
    WindowsX64,
    MacosX64
};

enum class SimdMode {
    Auto,
    Sse2,
    Avx2
};

struct F1uxProjectConfig {
    std::string              name       = "f1ux_app";
    std::string              entry      = "src/main.f1x";
    TargetPlatform           target       = TargetPlatform::LinuxX64;
    int                      opt_level    = 2;
    SimdMode                 simd         = SimdMode::Auto;
    bool                     freestanding = false;
    bool                     kernel_mode  = false;
    std::vector<std::string> libs;
    std::vector<std::string> lib_paths;
    std::vector<std::string> includes;
    std::string              root_dir;
};

std::optional<TargetPlatform> parse_target_platform(const std::string& text);
std::string                   target_platform_name(TargetPlatform target);
TargetPlatform                host_default_target();

bool parse_f1xproj_string(const std::string& content,
                          F1uxProjectConfig& out_config,
                          std::string& out_error);

bool load_f1xproj(const std::string& path,
                  F1uxProjectConfig& out_config,
                  std::string& out_error);

} // namespace f1ux
