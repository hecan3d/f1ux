#pragma once

#include "cli/f1xproj.hpp"
#include "frontend/diagnostic.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace f1ux {

enum class TypeKind {
    Void,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Str,
    Ptr,
    Vec2,
    Vec3,
    Vec4,
    Mat4,
    Tensor,
    Struct,
    Array,
    Slice,
    List,
    Enum,
    FnPtr
};

struct F1uxType {
    TypeKind                  kind = TypeKind::I64;
    std::shared_ptr<F1uxType> pointee;
    std::vector<int64_t>      tensor_dims;
    std::string               struct_name;
    int64_t                   struct_size  = 0;
    int64_t                   struct_align = 8;
    std::shared_ptr<F1uxType> elem_type;
    int64_t                   array_len    = 0;
    std::vector<F1uxType>     fn_params;
    std::shared_ptr<F1uxType> fn_ret;

    static F1uxType make(TypeKind k);
    static F1uxType make_ptr(const F1uxType& inner);
    static F1uxType make_tensor(std::vector<int64_t> dims);
    static F1uxType make_array(const F1uxType& elem, int64_t len);
    static F1uxType make_slice(const F1uxType& elem);
    static F1uxType make_list(const F1uxType& elem);
    static F1uxType make_fn(std::vector<F1uxType> params, const F1uxType& ret);

    bool    is_float() const;
    bool    is_integer() const;
    bool    is_signed_int() const;
    bool    is_unsigned_int() const;
    bool    is_aggregate() const;
    int64_t size_bytes() const;
    int64_t align_bytes() const;
    std::string to_string() const;
};

struct Expr {
    enum class Kind {
        IntLit,
        FloatLit,
        BoolLit,
        StrLit,
        Var,
        Binary,
        Unary,
        Call,
        Cast,
        VecCtor,
        TensorAlloc,
        ArrayLit,
        Index,
        SliceExpr,
        SizeOf,
        MethodCall
    };

    Kind     kind = Kind::IntLit;
    int      line = 1;
    int      col  = 1;
    int      len  = 1;
    F1uxType inferred_type;

    int64_t                            int_val    = 0;
    double                             float_val  = 0.0;
    bool                               bool_val   = false;
    bool                               has_suffix = false;
    F1uxType                           lit_type;
    std::string                        str_val;
    std::string                        op;
    std::unique_ptr<Expr>              lhs;
    std::unique_ptr<Expr>              rhs;
    std::vector<std::unique_ptr<Expr>> args;
    std::vector<std::string>           arg_names;
    F1uxType                           target_type;
};

struct Stmt {
    enum class Kind {
        Block,
        VarDecl,
        Assign,
        ExprStmt,
        If,
        While,
        ForRange,
        Break,
        Continue,
        Pass,
        Return,
        Match,
        Defer,
        InlineAsm
    };

    struct MatchArm {
        std::string                        variant_name;
        bool                               is_wildcard = false;
        std::vector<std::string>           bindings;
        std::vector<std::unique_ptr<Stmt>> body;
        int                                line = 1;
        int                                col  = 1;
    };

    struct AsmOperand {
        std::string           constraint;
        std::string           var_name;
        std::unique_ptr<Expr> expr;
    };

    Kind     kind = Kind::ExprStmt;
    int      line = 1;
    int      col  = 1;

    std::string                        var_name;
    F1uxType                           var_type;
    bool                               has_explicit_type = false;
    std::unique_ptr<Expr>              lhs_expr;
    std::string                        assign_op;
    std::unique_ptr<Expr>              expr;
    std::unique_ptr<Expr>              range_start;
    std::unique_ptr<Expr>              range_end;
    std::unique_ptr<Expr>              range_step;
    bool                               range_inclusive = false;
    std::vector<std::unique_ptr<Stmt>> body;
    std::vector<std::unique_ptr<Stmt>> else_body;
    std::vector<MatchArm>              match_arms;
    std::string                        asm_template;
    std::vector<AsmOperand>            asm_outputs;
    std::vector<AsmOperand>            asm_inputs;
    std::vector<std::string>           asm_clobbers;
};

struct ConstDecl {
    std::string           name;
    F1uxType              type;
    bool                  has_explicit_type = false;
    bool                  is_exported       = false;
    bool                  is_mutable        = false;
    std::string           section_name;
    std::unique_ptr<Expr> value;
    int                   line = 1;
};

struct ParamDecl {
    std::string           name;
    F1uxType              type;
    std::unique_ptr<Expr> default_val;
};

struct FnDecl {
    std::string                        name;
    std::vector<ParamDecl>             params;
    F1uxType                           return_type;
    bool                               is_extern   = false;
    bool                               is_inline   = false;
    bool                               is_exported = false;
    std::string                        section_name;
    std::string                        extern_lib;
    bool                               is_variadic = false;
    std::vector<std::unique_ptr<Stmt>> body;
    int                                line = 1;
};

struct StructField {
    std::string           name;
    F1uxType              type;
    int64_t               offset = 0;
    std::unique_ptr<Expr> default_val;
};

struct StructDecl {
    std::string              name;
    std::vector<StructField> fields;
    int64_t                  size_bytes  = 0;
    int64_t                  align_bytes = 8;
    bool                     is_packed   = false;
    int                      line        = 1;
};

struct EnumVariant {
    std::string              name;
    int32_t                  tag = 0;
    std::vector<StructField> fields;
};

struct EnumDecl {
    std::string              name;
    std::vector<EnumVariant> variants;
    int64_t                  payload_offset = 4;
    int64_t                  size_bytes     = 8;
    int64_t                  align_bytes    = 4;
    int                      line           = 1;
};

struct ModuleAST {
    std::string                        name = "main";
    std::string                        filename;
    std::shared_ptr<DiagnosticEngine>  diag;
    std::vector<ConstDecl>             constants;
    std::vector<StructDecl>  structs;
    std::vector<EnumDecl>    enums;
    std::vector<FnDecl>      functions;
    std::vector<std::string> linked_libs;
    std::vector<std::string> imported_files;
    std::vector<std::string> imported_modules;
};

enum class TargetABI {
    LinuxSysV,
    WindowsX64,
    MacosSysV
};

struct CodegenOptions {
    TargetPlatform target           = TargetPlatform::LinuxX64;
    int            opt_level        = 2;
    SimdMode       simd             = SimdMode::Auto;
    bool           emit_comments    = true;
    bool           build_static_lib = false;
    bool           freestanding     = false;
    bool           kernel_mode      = false;
    std::string    compiler_driver;
};

class Codegen {
public:
    bool parse_file(const std::string& path,
                    const std::vector<std::string>& include_dirs,
                    ModuleAST& out_module,
                    std::string& out_error);

    bool parse_source(const std::string& source,
                      const std::string& filename,
                      const std::vector<std::string>& include_dirs,
                      ModuleAST& out_module,
                      std::string& out_error);

    bool emit_assembly(const ModuleAST& module,
                       const CodegenOptions& opts,
                       std::string& out_asm,
                       std::string& out_error);

    bool assemble_object(const std::string& asm_path,
                         const std::string& obj_path,
                         const CodegenOptions& opts,
                         std::string& out_error);

    bool package_f1xlib(const std::string& obj_path,
                        const std::string& f1xlib_path,
                        const CodegenOptions& opts,
                        std::string& out_error);

    static TargetABI   abi_for_target(TargetPlatform target);
    static std::string zig_target_triple(TargetPlatform target);
    static std::string clang_target_triple(TargetPlatform target);
    static std::string object_extension(TargetPlatform target);
    static std::string executable_extension(TargetPlatform target);
    static std::string find_cross_toolchain(const std::string& preferred = "");
};

} // namespace f1ux
