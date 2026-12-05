require "file_utils"
require "./spec_helper"
require "../src/simd/compiler"

private module Phase4DiagnosticProbe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip
  TARGET_ISA = {% if flag?(:aarch64) %} ":neon" {% else %} ":sse2" {% end %}
  WORKERS    = 4
  BATCH_SEQ  = Atomic(Int32).new(0)

  alias Case = NamedTuple(tag: String, src: String, expected: String, forbidden: String?)
  alias Result = NamedTuple(tag: String, code: Int32, stderr: String, expected: String, forbidden: String?)

  def self.run_one(c : Case, cache_dir : String, base_dir : String) : Result
    dir = File.join(base_dir, c[:tag])
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{c[:tag]}.cr")
    out_bin = File.join(dir, "#{c[:tag]}.bin")
    File.write(src, "require \"simd/compiler\"\n#{c[:src]}\n")
    env = {
      "CRYSTAL_PATH"      => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}",
      "CRYSTAL_CACHE_DIR" => cache_dir,
    }
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, src], env: env, output: stdout, error: stderr)
    {tag: c[:tag], code: status.exit_code, stderr: "#{stdout}\n#{stderr}", expected: c[:expected], forbidden: c[:forbidden]}
  end

  def self.run_batch(cases : Array(Case)) : Array(Result)
    return [] of Result if cases.empty?

    base = ENV["TMPDIR"]? || Dir.tempdir
    run_root = File.join(base, "phase4_diag_probes_#{Process.pid}_#{BATCH_SEQ.add(1)}")
    cache_dir = File.join(run_root, "cache")
    FileUtils.mkdir_p(cache_dir)

    results = Array(Result).new(cases.size)
    # Warm shared compiler cache with the first case so parallel workers reuse parsed units.
    results << run_one(cases[0], cache_dir, run_root)

    rest = cases[1..]
    unless rest.empty?
      work_ch = Channel(Case).new(rest.size)
      res_ch = Channel(Result).new(rest.size)
      rest.each { |c| work_ch.send(c) }
      work_ch.close

      worker_count = Math.min(WORKERS, rest.size)
      worker_count.times do
        spawn do
          while c = work_ch.receive?
            res_ch.send(run_one(c, cache_dir, run_root))
          end
        end
      end

      rest.size.times do
        results << res_ch.receive
      end
    end

    results
  ensure
    FileUtils.rm_rf(run_root) if run_root
  end
end

describe "Phase 4 compiler diagnostics (P2-12, P2-13, P2-14)" do
  it "emits structured compile-time diagnostics for P2-12, P2-13, and P2-14" do
    isa = Phase4DiagnosticProbe::TARGET_ISA

    cases = [
      # P2-12: compile(..., element_type: Float32) omitting a block
      {
        tag: "p2_12_float32_missing_block",
        src: <<-CR,
          module P212MissingF32
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              element_type: Float32
          end
        CR
        expected:  "SIMD kernel: expected a sequence of operations without block arguments",
        forbidden: "undefined macro method",
      },
      # P2-12: compile(..., element_type: Float64) omitting a block
      {
        tag: "p2_12_float64_missing_block",
        src: <<-CR,
          module P212MissingF64
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Slice(Float64), input: Slice(Float64)},
              element_type: Float64
          end
        CR
        expected:  "SIMD kernel: expected a sequence of operations without block arguments",
        forbidden: "undefined macro method",
      },
      # P2-12: compile(..., element_type: Float32) with block arguments
      {
        tag: "p2_12_float32_block_args",
        src: <<-CR,
          module P212ArgsF32
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              element_type: Float32 do |ignored_arg|
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD kernel: expected a sequence of operations without block arguments",
        forbidden: nil,
      },
      # P2-12: compile(..., element_type: Float64) with block arguments
      {
        tag: "p2_12_float64_block_args",
        src: <<-CR,
          module P212ArgsF64
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Slice(Float64), input: Slice(Float64)},
              element_type: Float64 do |ignored_arg|
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD kernel: expected a sequence of operations without block arguments",
        forbidden: nil,
      },
      # P2-13: compile_family int_mixed store_sat with non-symbol destination
      {
        tag: "p2_13_store_sat_non_symbol_dest",
        src: <<-CR,
          module P213StoreSatNonSymbol
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Slice(UInt16), input: Slice(Int32)},
              element_type: Int32 do
              x = load(:input)
              store_sat(123, x)
            end
          end
        CR
        expected:  "SIMD family:",
        forbidden: "argument to []",
      },
      # P2-14 (integer): negated unsigned literal 1_u8.-
      {
        tag: "p2_14_int_negated_unsigned_literal",
        src: <<-CR,
          module P214IntNegUnsigned
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Slice(Int32), input: Slice(Int32)},
              element_type: Int32 do
              x = load(:input)
              y = add_wrap(x, 1_u8.-)
              store(:dst, y)
            end
          end
        CR
        expected:  "SIMD kernel:",
        forbidden: "undefined macro method",
      },
      # P2-14 (float): negated unsigned literal 1_u8.-
      {
        tag: "p2_14_float_negated_unsigned_literal",
        src: <<-CR,
          module P214FloatNegUnsigned
            SIMD::KernelCompiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)},
              element_type: Float32 do
              x = load(:input)
              y = add_float(x, 1_u8.-)
              store(:dst, y)
            end
          end
        CR
        expected:  "SIMD float kernel:",
        forbidden: "undefined macro method",
      },
      # P2-15: compile_family invalid parameter names (uppercase, numeric, hyphenated)
      {
        tag: "p2_15_family_param_name_uppercase",
        src: <<-CR,
          module P215FamilyParamUpper
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, Foo: UInt8},
              element_type: UInt8 do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: invalid parameter name 'Foo'",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_15_family_param_name_numeric",
        src: <<-CR,
          module P215FamilyParamNumeric
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, "123": UInt8},
              element_type: UInt8 do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: invalid parameter name '123'",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_15_family_param_name_hyphen",
        src: <<-CR,
          module P215FamilyParamHyphen
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, "a-b": UInt8},
              element_type: UInt8 do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: invalid parameter name 'a-b'",
        forbidden: "undefined macro method",
      },
      # P2-16: compile_family non-type AST nodes in params.values (even with explicit element_type)
      {
        tag: "p2_16_family_param_type_number",
        src: <<-CR,
          module P216FamilyParamTypeNum
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, x: 123},
              element_type: UInt8 do
              v = load(:input)
              store(:dst, v)
            end
          end
        CR
        expected:  "SIMD family: parameter 'x' must have a valid type",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_16_family_param_type_string",
        src: <<-CR,
          module P216FamilyParamTypeStr
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, x: "UInt8"},
              element_type: UInt8 do
              v = load(:input)
              store(:dst, v)
            end
          end
        CR
        expected:  "SIMD family: parameter 'x' must have a valid type",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_16_family_param_type_array",
        src: <<-CR,
          module P216FamilyParamTypeArr
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: Bytes, input: Bytes, x: [UInt8]},
              element_type: UInt8 do
              v = load(:input)
              store(:dst, v)
            end
          end
        CR
        expected:  "SIMD family: parameter 'x' must have a valid type",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_16_family_input_type_number",
        src: <<-CR,
          module P216FamilyInputTypeNum
            SIMD::KernelCompiler.compile_family :k,
              params: {input: 123},
              element_type: UInt8 do
              v = load(:input)
              sum_widen(v)
            end
          end
        CR
        expected:  "SIMD family: parameter 'input' must have a valid type",
        forbidden: "undefined macro method",
      },
      # P2-17: compile_family unsupported explicit element_type
      {
        tag: "p2_17_family_element_type_unsupported_path",
        src: <<-CR,
          module P217FamilyElemInt128
            SIMD::KernelCompiler.compile_family :k,
              params: {input: Bytes},
              element_type: Int128 do
              v = load(:input)
              sum_widen(v)
            end
          end
        CR
        expected:  "SIMD family: unsupported element_type Int128",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_17_family_element_type_number",
        src: <<-CR,
          module P217FamilyElemNum
            SIMD::KernelCompiler.compile_family :k,
              params: {input: Bytes},
              element_type: 123 do
              v = load(:input)
              sum_widen(v)
            end
          end
        CR
        expected:  "SIMD family: unsupported element_type 123",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_17_family_element_type_string",
        src: <<-CR,
          module P217FamilyElemStr
            SIMD::KernelCompiler.compile_family :k,
              params: {input: Bytes},
              element_type: "UInt8" do
              v = load(:input)
              sum_widen(v)
            end
          end
        CR
        expected:  "SIMD family: unsupported element_type",
        forbidden: "undefined macro method",
      },
      # P2-18: load(...) requires a SymbolLiteral source role
      {
        tag: "p2_18_load_string_source",
        src: <<-CR,
          module P218LoadStringSource
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes, src_a: Bytes},
              element_type: UInt8 do
              a = load("src_a")
              store(:dst, a)
            end
          end
        CR
        expected:  "invalid source role",
        forbidden: "undefined macro method",
      },
      {
        tag: "p2_18_load_bare_ident_source",
        src: <<-CR,
          module P218LoadBareIdentSource
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes, src_a: Bytes},
              element_type: UInt8 do
              a = load(src_a)
              store(:dst, a)
            end
          end
        CR
        expected:  "invalid source role",
        forbidden: "undefined macro method",
      },
    ] of Phase4DiagnosticProbe::Case

    results = Phase4DiagnosticProbe.run_batch(cases)
    results.each do |res|
      res[:code].should_not eq(0), "case #{res[:tag]} unexpectedly compiled!\n#{res[:stderr]}"
      res[:stderr].should contain(res[:expected]), "case #{res[:tag]} missing expected diagnostic #{res[:expected].inspect}.\nActual stderr:\n#{res[:stderr]}"
      if forbidden = res[:forbidden]
        res[:stderr].should_not contain(forbidden), "case #{res[:tag]} leaked raw macro error #{forbidden.inspect}.\nActual stderr:\n#{res[:stderr]}"
      end
    end
  end
end

private module Wave6QualifiedTypeKernels
  SIMD::KernelCompiler.compile_family :add_one_u8_qualified,
    params: {dst: ::Bytes, input: ::Bytes},
    element_type: ::UInt8 do
    x = load(:input)
    store(:dst, add_wrap(x, 1_u8))
  end

  SIMD::KernelCompiler.compile_family :scale_f32_inferred_qualified,
    params: {dst: ::Slice(::Float32), input: Slice(::Float32), scale: ::Float32} do
    x = load(:input)
    store(:dst, mul_float(x, :scale))
  end

  SIMD::KernelCompiler.compile_family :sum_i32_qualified,
    params: {input: ::Slice(::Int32)},
    element_type: ::Int32 do
    x = load(:input)
    sum_widen(x)
  end

  {% if flag?(:aarch64) %}
    SIMD::KernelCompiler.compile :add_i32_qualified_direct, :neon,
      params: {dst: ::Slice(::Int32), input: Slice(::Int32), delta: ::Int32},
      element_type: ::Int32 do
      x = load(:input)
      store(:dst, add_wrap(x, :delta))
    end

    SIMD::KernelCompiler.compile_float :scale_f64_qualified_direct, :neon,
      params: {dst: ::Slice(::Float64), input: Slice(::Float64), scale: ::Float64},
      element_type: ::Float64 do
      x = load(:input)
      store(:dst, mul_float(x, :scale))
    end

    SIMD::KernelCompiler.compile :scale_f64_via_compile_qualified, :neon,
      params: {dst: ::Slice(::Float64), input: ::Slice(::Float64)},
      element_type: ::Float64 do
      x = load(:input)
      store(:dst, add_float(x, 2.0))
    end
  {% else %}
    SIMD::KernelCompiler.compile :add_i32_qualified_direct, :sse2,
      params: {dst: ::Slice(::Int32), input: Slice(::Int32), delta: ::Int32},
      element_type: ::Int32 do
      x = load(:input)
      store(:dst, add_wrap(x, :delta))
    end

    SIMD::KernelCompiler.compile_float :scale_f64_qualified_direct, :sse2,
      params: {dst: ::Slice(::Float64), input: Slice(::Float64), scale: ::Float64},
      element_type: ::Float64 do
      x = load(:input)
      store(:dst, mul_float(x, :scale))
    end

    SIMD::KernelCompiler.compile :scale_f64_via_compile_qualified, :sse2,
      params: {dst: ::Slice(::Float64), input: ::Slice(::Float64)},
      element_type: ::Float64 do
      x = load(:input)
      store(:dst, add_float(x, 2.0))
    end
  {% end %}
end

describe "Wave 6 P2 top-level ::-qualified type paths" do
  it "accepts ::UInt8, ::Bytes, ::Slice(::Float32), ::Int32, ::Float64 in compile_family, compile, and compile_float" do
    in_u8 = Bytes[1, 2, 3, 255]
    dst_u8 = Bytes.new(4, 0_u8)
    Wave6QualifiedTypeKernels.add_one_u8_qualified(dst_u8, in_u8)
    dst_u8.to_a.should eq([2_u8, 3_u8, 4_u8, 0_u8])

    in_f32 = Slice[1.5_f32, -2.0_f32, 4.0_f32, 0.25_f32]
    dst_f32 = Slice(Float32).new(4, 0.0_f32)
    Wave6QualifiedTypeKernels.scale_f32_inferred_qualified(dst_f32, in_f32, 2.0_f32)
    dst_f32.to_a.should eq([3.0_f32, -4.0_f32, 8.0_f32, 0.5_f32])

    in_i32 = Slice[-5_i32, 10_i32, -2_i32, 7_i32]
    sum_res = Wave6QualifiedTypeKernels.sum_i32_qualified(in_i32)
    sum_res.should be_a(Int64)
    sum_res.should eq(10_i64)

    dst_i32 = Slice(Int32).new(4, 0_i32)
    Wave6QualifiedTypeKernels.add_i32_qualified_direct(dst_i32, in_i32, 3_i32)
    dst_i32.to_a.should eq([-2_i32, 13_i32, 1_i32, 10_i32])

    in_f64 = Slice[1.25_f64, -3.5_f64]
    dst_f64 = Slice(Float64).new(2, 0.0_f64)
    Wave6QualifiedTypeKernels.scale_f64_qualified_direct(dst_f64, in_f64, 4.0_f64)
    dst_f64.to_a.should eq([5.0_f64, -14.0_f64])

    dst_f64_2 = Slice(Float64).new(2, 0.0_f64)
    Wave6QualifiedTypeKernels.scale_f64_via_compile_qualified(dst_f64_2, in_f64)
    dst_f64_2.to_a.should eq([3.25_f64, -1.5_f64])
  end

  it "still rejects Foo::UInt8, ::String, and nested-qualified Slice paths with clean diagnostics" do
    isa = Phase4DiagnosticProbe::TARGET_ISA

    cases = [
      {
        tag: "w6_family_elem_foo_u8",
        src: <<-CR,
          module W6FamilyElemFooU8
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: ::Bytes, input: ::Bytes},
              element_type: Foo::UInt8 do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: unsupported element_type Foo::UInt8",
        forbidden: "undefined macro method",
      },
      {
        tag: "w6_family_elem_global_string",
        src: <<-CR,
          module W6FamilyElemGlobalString
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: ::Bytes, input: ::Bytes},
              element_type: ::String do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: unsupported element_type ::String",
        forbidden: "undefined macro method",
      },
      {
        tag: "w6_family_infer_param_global_string",
        src: <<-CR,
          module W6FamilyInferParamString
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: ::Bytes, input: ::Bytes, tag: ::String} do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: unsupported parameter type ::String for tag",
        forbidden: "undefined macro method",
      },
      {
        tag: "w6_family_infer_param_foo_slice",
        src: <<-CR,
          module W6FamilyInferParamFooSlice
            SIMD::KernelCompiler.compile_family :k,
              params: {dst: ::Slice(Foo::UInt8), input: ::Bytes} do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD family: unsupported parameter type ::Slice(Foo::UInt8) for dst",
        forbidden: "undefined macro method",
      },
      {
        tag: "w6_compile_elem_foo_u8",
        src: <<-CR,
          module W6CompileElemFooU8
            SIMD::KernelCompiler.compile :k, #{isa},
              params: {dst: ::Bytes, input: ::Bytes},
              element_type: Foo::UInt8 do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD kernel: element_type must be UInt8, Int8, UInt16, Int16, UInt32, Int32, UInt64 or Int64",
        forbidden: "undefined macro method",
      },
      {
        tag: "w6_compile_float_elem_global_string",
        src: <<-CR,
          module W6CompileFloatElemString
            SIMD::KernelCompiler.compile_float :k, #{isa},
              params: {dst: ::Slice(::Float32), input: ::Slice(::Float32)},
              element_type: ::String do
              x = load(:input)
              store(:dst, x)
            end
          end
        CR
        expected:  "SIMD float kernel: element_type must be Float32 or Float64",
        forbidden: "undefined macro method",
      },
    ] of Phase4DiagnosticProbe::Case

    results = Phase4DiagnosticProbe.run_batch(cases)
    results.each do |res|
      res[:code].should_not eq(0), "case #{res[:tag]} unexpectedly compiled!\n#{res[:stderr]}"
      res[:stderr].should contain(res[:expected]), "case #{res[:tag]} missing expected diagnostic #{res[:expected].inspect}.\nActual stderr:\n#{res[:stderr]}"
      if forbidden = res[:forbidden]
        res[:stderr].should_not contain(forbidden), "case #{res[:tag]} leaked raw macro error #{forbidden.inspect}.\nActual stderr:\n#{res[:stderr]}"
      end
    end
  end
end
