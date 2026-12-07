cmake_minimum_required(VERSION 3.20)
project(F1ux VERSION 1.4.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(F1UX_BUILD_RUNTIME  "Build static libruntime library" ON)
option(F1UX_BUILD_COMPILER "Build f1ux compiler and CLI driver" ON)
option(F1UX_REQUIRE_AVX2   "Emit AVX2/FMA globally (OFF = runtime CPUID dispatch for older CPUs like Xeon X5670)" OFF)
option(F1UX_FETCH_SOKOL    "Fetch Sokol headers automatically if not present in third_party/sokol" ON)

if(WIN32)
    set(F1UX_DEFAULT_TARGET "windows-x64")
elseif(APPLE)
    set(F1UX_DEFAULT_TARGET "macos-x64")
else()
    set(F1UX_DEFAULT_TARGET "linux-x64")
endif()

set(F1UX_TARGET "${F1UX_DEFAULT_TARGET}" CACHE STRING "Default target platform (linux-x64 | windows-x64 | macos-x64)")
set_property(CACHE F1UX_TARGET PROPERTY STRINGS "linux-x64" "windows-x64" "macos-x64")

if(F1UX_BUILD_RUNTIME)
    set(F1UX_LOCAL_SOKOL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/sokol")
    if(EXISTS "${F1UX_LOCAL_SOKOL_DIR}/sokol_gfx.h" AND EXISTS "${F1UX_LOCAL_SOKOL_DIR}/sokol_app.h")
        set(F1UX_SOKOL_INCLUDE_DIRS "${F1UX_LOCAL_SOKOL_DIR}")
        if(EXISTS "${F1UX_LOCAL_SOKOL_DIR}/util/sokol_gl.h")
            list(APPEND F1UX_SOKOL_INCLUDE_DIRS "${F1UX_LOCAL_SOKOL_DIR}/util")
        endif()
        message(STATUS "F1ux: using local Sokol headers from ${F1UX_LOCAL_SOKOL_DIR}")
    elseif(F1UX_FETCH_SOKOL)
        include(FetchContent)
        FetchContent_Declare(
            sokol
            GIT_REPOSITORY https://github.com/floooh/sokol.git
            GIT_TAG        master
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(sokol)
        set(F1UX_SOKOL_INCLUDE_DIRS
            "${sokol_SOURCE_DIR}"
            "${sokol_SOURCE_DIR}/util"
        )
        message(STATUS "F1ux: using fetched Sokol headers from ${sokol_SOURCE_DIR}")
    else()
        message(FATAL_ERROR "Sokol headers not found in ${F1UX_LOCAL_SOKOL_DIR} and F1UX_FETCH_SOKOL is OFF.")
    endif()

    add_library(f1ux_runtime STATIC
        runtime/src/rt_mem.cpp
        runtime/src/rt_ml.cpp
        runtime/src/rt_gfx.cpp
        runtime/src/rt_gfx3d.cpp
        runtime/src/rt_audio.cpp
        runtime/src/rt_math.cpp
        runtime/src/third_party/ufbx.c
        runtime/src/rt_io.cpp
        runtime/src/rt_thread.cpp
        runtime/src/rt_net.cpp
        runtime/src/rt_strings.cpp
        runtime/src/rt_os.cpp
        runtime/src/rt_json.cpp
    )
    add_library(F1ux::runtime ALIAS f1ux_runtime)

    set_target_properties(f1ux_runtime PROPERTIES
        OUTPUT_NAME "runtime"
        PREFIX "lib"
        ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
        ARCHIVE_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/lib"
        ARCHIVE_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/lib"
        ARCHIVE_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/lib"
        ARCHIVE_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/lib"
    )

    target_include_directories(f1ux_runtime
        PUBLIC
            $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/runtime/include>
            $<INSTALL_INTERFACE:include>
        PRIVATE
            ${F1UX_SOKOL_INCLUDE_DIRS}
    )

    if(MSVC)
        target_compile_options(f1ux_runtime PRIVATE /W4 /permissive-)
    else()
        target_compile_options(f1ux_runtime PRIVATE -Wall -Wextra)
    endif()

    # Глобальный AVX2 выключен по умолчанию, чтобы бинарники работали и на старых CPU (напр. Xeon X5670);
    # rt_ml.cpp при этом всё равно собирает AVX2+FMA ядра с локальными target-атрибутами и диспатчит через CPUID.
    if(F1UX_REQUIRE_AVX2 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|x64)$")
        if(MSVC)
            target_compile_options(f1ux_runtime PRIVATE /arch:AVX2)
        else()
            target_compile_options(f1ux_runtime PRIVATE -mavx2 -mfma)
        endif()
    endif()

    if(WIN32)
        target_compile_definitions(f1ux_runtime PRIVATE
            SOKOL_D3D11
            SOKOL_NO_ENTRY
            _CRT_SECURE_NO_WARNINGS
            WIN32_LEAN_AND_MEAN
            NOMINMAX
        )
        target_link_libraries(f1ux_runtime PUBLIC
            d3d11
            dxgi
            user32
            gdi32
            shell32
            ole32
            ws2_32
        )
    elseif(APPLE)
        include(FetchContent)
        set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
        set(GLFW_BUILD_DOCS     OFF CACHE BOOL "" FORCE)
        set(GLFW_INSTALL        OFF CACHE BOOL "" FORCE)
        FetchContent_Declare(
            glfw
            GIT_REPOSITORY https://github.com/glfw/glfw.git
            GIT_TAG        3.4
            GIT_SHALLOW    TRUE
        )
        FetchContent_MakeAvailable(glfw)
        set_target_properties(glfw PROPERTIES
            ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
        )
        target_compile_definitions(f1ux_runtime PRIVATE
            SOKOL_GLCORE
            SOKOL_NO_ENTRY
            F1UX_MACOS_GLFW=1
        )
        target_link_libraries(f1ux_runtime PUBLIC
            glfw
            "-framework Cocoa"
            "-framework IOKit"
            "-framework CoreVideo"
            "-framework OpenGL"
            "-framework CoreAudio"
            "-framework AudioToolbox"
        )
    elseif(UNIX)
        target_compile_definitions(f1ux_runtime PRIVATE
            SOKOL_GLCORE
            SOKOL_NO_ENTRY
        )
        find_package(Threads REQUIRED)
        find_package(OpenGL REQUIRED)
        find_package(X11 REQUIRED)

        target_link_libraries(f1ux_runtime PUBLIC
            OpenGL::GL
            X11::X11
            Threads::Threads
            ${CMAKE_DL_LIBS}
            m
        )
        if(TARGET X11::Xi)
            target_link_libraries(f1ux_runtime PUBLIC X11::Xi)
        elseif(X11_Xi_FOUND)
            target_link_libraries(f1ux_runtime PUBLIC ${X11_Xi_LIB})
        else()
            target_link_libraries(f1ux_runtime PUBLIC Xi)
        endif()
        if(TARGET X11::Xcursor)
            target_link_libraries(f1ux_runtime PUBLIC X11::Xcursor)
        elseif(X11_Xcursor_FOUND)
            target_link_libraries(f1ux_runtime PUBLIC ${X11_Xcursor_LIB})
        else()
            target_link_libraries(f1ux_runtime PUBLIC Xcursor)
        endif()
    endif()
endif()

if(F1UX_BUILD_COMPILER)
    add_executable(f1ux
        src/backend/codegen.cpp
        src/cli/f1xproj.cpp
        src/cli/main.cpp
    )

    set_target_properties(f1ux PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_DEBUG "${CMAKE_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_RELWITHDEBINFO "${CMAKE_BINARY_DIR}/bin"
        RUNTIME_OUTPUT_DIRECTORY_MINSIZEREL "${CMAKE_BINARY_DIR}/bin"
    )

    target_include_directories(f1ux PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
        "${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    )

    target_compile_definitions(f1ux PRIVATE
        F1UX_VERSION="${PROJECT_VERSION}"
        F1UX_HOST_DEFAULT_TARGET="${F1UX_TARGET}"
        F1UX_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}"
        F1UX_BINARY_DIR="${CMAKE_BINARY_DIR}"
        F1UX_RUNTIME_LIB_DIR="${CMAKE_BINARY_DIR}/lib"
        F1UX_RUNTIME_INC_DIR="${CMAKE_CURRENT_SOURCE_DIR}/runtime/include"
    )

    if(MSVC)
        target_compile_options(f1ux PRIVATE /W4 /permissive-)
        target_compile_definitions(f1ux PRIVATE _CRT_SECURE_NO_WARNINGS WIN32_LEAN_AND_MEAN NOMINMAX)
    else()
        target_compile_options(f1ux PRIVATE -Wall -Wextra -Wpedantic)
    endif()

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.1)
        target_link_libraries(f1ux PRIVATE stdc++fs)
    endif()
endif()

include(GNUInstallDirs)
if(F1UX_BUILD_RUNTIME)
    install(TARGETS f1ux_runtime ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES runtime/include/f1ux_runtime.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
if(F1UX_BUILD_COMPILER)
    install(TARGETS f1ux RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
