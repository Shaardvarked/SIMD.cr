require "file_utils"
require "./spec-helper"
require "../src/SIMD/compiler"

# Compile-time negative diagnostic coverage for `compile`, `compile_float`, and `compile_family`.
#
# Not covered here: the horizontal-fold scratch checks in
# `src/SIMD/compiler/kernel-compiler/74-region-folds.crfrag`. Three of them ("sum horizontal
# scratch", "sum_widen horizontal scratch" and "extremum horizontal scratch") are defensive
# checks that no graph can reach:
# - By the time lowering reaches `74-region-folds.crfrag`, all body SSA registers have been
#   released (`owners[r] = -1`), leaving only fixed invariants (`-2`) occupied.
# - Body lowering (`load(:input)` plus the terminal op) already needs at least 1 free register
#   for `sum_wrap`/`sum_widen`. `min_reduce` takes scratch on top of the loaded input
#   (`20-operation-tables.crfrag`): 1 on `:sse2` without SSE4.1 for 4-byte elements, and for 8-byte
#   elements on AVX2 and below, 2 on `:sse2` and 1 elsewhere.
# - `72-region-loops.crfrag` reserves `fold_reserve` registers (3 for an extremum reduction on
#   `:sse2` with 4-byte elements or with 8-byte elements on AVX2 and below, 1 otherwise), so
#   dynamic unrolling never takes the fold's scratch registers. A graph without them fails
#   earlier, in body allocation (`60-lower-setup.crfrag`).
# The fourth, "dot_widen horizontal scratch", is not covered either; whether a
# graph can reach it has not been worked out.

private module Probe
  REPO_ROOT  = File.expand_path("..", __DIR__)
  SRC_PATH   = File.join(REPO_ROOT, "src")
  BASE_CPATH = `crystal env CRYSTAL_PATH`.strip
  TARGET_ISA = {% if flag?(:aarch64) %} ":neon" {% else %} ":sse2" {% end %}
  FLOAT_SCAL = {% if flag?(:aarch64) %} "true" {% else %} "false" {% end %}
  WORKERS    = 4
  BATCH_SEQ  = Atomic(Int32).new(0)

  alias Case = NamedTuple(tag: String, src: String, expected: String)
  alias Result = NamedTuple(tag: String, code: Int32, stderr: String, expected: String)

  def self.run_one(c : Case, cache_dir : String, base_dir : String) : Result
    dir = File.join(base_dir, c[:tag])
    FileUtils.mkdir_p(dir)
    src = File.join(dir, "#{c[:tag]}.cr")
    out_bin = File.join(dir, "#{c[:tag]}.bin")
    File.write(src, "require \"SIMD/compiler\"\n#{c[:src]}\n")
    env = {
      "CRYSTAL_PATH"      => "#{SRC_PATH}#{Process::PATH_DELIMITER}#{BASE_CPATH}",
      "CRYSTAL_CACHE_DIR" => cache_dir,
    }
    stdout = IO::Memory.new
    stderr = IO::Memory.new
    status = Process.run("crystal", ["build", "--no-codegen", "-o", out_bin, src], env: env, output: stdout, error: stderr)
    {tag: c[:tag], code: status.exit_code, stderr: "#{stdout}\n#{stderr}", expected: c[:expected]}
  end

  def self.run_batch(cases : Array(Case)) : Array(Result)
    return [] of Result if cases.empty?

    base = ENV["TMPDIR"]? || Dir.tempdir
    run_root = File.join(base, "diag_probes_#{Process.pid}_#{BATCH_SEQ.add(1)}")
    cache_dir = File.join(run_root, "cache")
    FileUtils.mkdir_p(cache_dir)

    results = Array(Result).new(cases.size)
    # Warm shared compiler cache with the first case so parallel workers reuse parsed stdlib/compiler units.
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

  def self.balanced_tree(depth : Int32) : String
    return "x" if depth == 0
    sub = balanced_tree(depth - 1)
    "add_wrap(#{sub}, #{sub})"
  end

  def self.lookup64_table(offset : Int32) : String
    "[" + (0...64).map { |i| ((i * 7 + offset * 13) & 0xFF).to_s }.join(", ") + "]"
  end

  def self.lookup16_table(offset : Int32) : String
    "[" + (0...16).map { |i| ((i + offset) & 0xFF).to_s }.join(", ") + "]"
  end
end

describe "Compiler compile-time diagnostics coverage" do
  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "reports exact compile-time errors across desugar, graph limits, options, and register pressure" do
      isa = Probe::TARGET_ISA
      fscal = Probe::FLOAT_SCAL

      cases = [] of Probe::Case

      # Row 1: Desugar depth > 8 (float clamp, 15-desugar.crfrag)
      # Depth 0 is store, depths 1..8 are nested add_float(..., :lo); clamp(x, :lo, :hi) would be
      # depth 9, so the depth-8 add_float's child check raises, not clamp's own depth check
      clamp_nested = "clamp(x, :lo, :hi)"
      8.times { clamp_nested = "add_float(#{clamp_nested}, :lo)" }
      cases << {
        tag: "desugar_depth_float_clamp",
        src: <<-CR,
          module D1
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32), lo: Float32, hi: Float32},
              element_type: Float32, scalar_only: #{fscal} do
              x = load(:input)
              store(:dst, #{clamp_nested})
            end
          end
        CR
        expected: "expression nesting exceeds maximum depth of 8",
      }

      # Row 1b: the errors that a first kernel most often hits name the fix
      {
        {"family_input_name", "dst: Bytes, src: Bytes", "store(:dst, load(:src))", "help: name the first slice input:"},
        {"integer_ternary", "dst: Bytes, input: Bytes", "store(:dst, load(:input) > 9_u8 ? 1_u8 : 0_u8)", "help: use choose(mask, yes, no)"},
        {"float_ternary", "dst: Slice(Float32), input: Slice(Float32)", "store(:dst, load(:input) > 0.0_f32 ? 1.0_f32 : 0.0_f32)", "help: use choose(mask, yes, no)"},
        {"integer_method_call", "dst: Bytes, input: Bytes", "store(:dst, load(:input).max(9_u8))", "help: write abs_wrap(x) or min_value(x, y)"},
        {"float_method_call", "dst: Slice(Float32), input: Slice(Float32)", "store(:dst, load(:input).abs)", "help: write abs_float(x) or min_float(x, y)"},
      }.each_with_index do |(tag, params, body, help), i|
        cases << {tag: tag, src: <<-CR, expected: help}
          module F#{i}
            SIMD::Kernel::Compiler.compile_family :k, params: {#{params}} do
              #{body}
            end
          end
        CR
      end

      # Row 2: Desugar depth > 8 (general expr, 15-desugar.crfrag)
      int_nested = "x"
      9.times { int_nested = "add_wrap(#{int_nested}, x)" }
      cases << {
        tag: "desugar_depth_int_expr",
        src: <<-CR,
          module D2
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store(:dst, #{int_nested})
            end
          end
        CR
        expected: "expression nesting exceeds maximum depth of 8",
      }

      # Row 3: Desugar > 128 steps (15-desugar.crfrag)
      tree7 = Probe.balanced_tree(7)
      cases << {
        tag: "desugar_exceeds_128_steps",
        src: <<-CR,
          module D3
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes} do
              x = load(:input)
              store(:dst, #{tree7})
            end
          end
        CR
        expected: "expression is too large to desugar (exceeds 128 steps)",
      }

      # Row 4: > 64 float ops (floating-point-kernel-compiler/20-parse.crfrag)
      float_chain = String.build do |io|
        io << "x = load(:input)\n"
        io << "v0 = add_float(x, :k)\n"
        (1..64).each { |i| io << "v#{i} = add_float(v#{i - 1}, :k)\n" }
        io << "store(:dst, v64)"
      end
      cases << {
        tag: "float_exceeds_64_ops",
        src: <<-CR,
          module D4
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32), k: Float32},
              element_type: Float32, scalar_only: #{fscal} do
              #{float_chain}
            end
          end
        CR
        expected: "SIMD float kernel: graph exceeds 64 operations",
      }

      # Row 5: > 128 normalized int ops (kernel-compiler/32-parse-CSE.crfrag)
      int_chain = String.build do |io|
        io << "x = load(:input)\n"
        io << "v0 = add_wrap(x, :k)\n"
        (1..128).each { |i| io << "v#{i} = add_wrap(v#{i - 1}, :k)\n" }
        io << "store(:dst, v128)"
      end
      cases << {
        tag: "int_exceeds_128_ops",
        src: <<-CR,
          module D5
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes, k: UInt8} do
              #{int_chain}
            end
          end
        CR
        expected: "SIMD kernel: graph exceeds 128 normalized operations",
      }

      # Row 6: Reserved `backend` param (kernel-family/10-options-infer.crfrag)
      cases << {
        tag: "family_reserved_backend",
        src: <<-CR,
          module D6
            SIMD::Kernel::Compiler.compile_family :k,
              params: {input: Bytes, dst: Bytes, backend: UInt8} do
              x = load(:input)
              store(:dst, add_wrap(x, :backend))
            end
          end
        CR
        expected: "parameter name 'backend' is reserved for the dispatcher keyword argument",
      }

      # Row 7: Invalid option types - compile (kernel-compiler/10-options.crfrag)
      cases << {
        tag: "compile_bad_scalar_only",
        src: <<-CR,
          module D7a
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes}, scalar_only: 1 do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "scalar_only must be a Boolean literal",
      }

      cases << {
        tag: "compile_bad_vnni",
        src: <<-CR,
          module D7b
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes}, vnni: 1 do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "vnni must be a Boolean literal",
      }

      cases << {
        tag: "compile_bad_visibility",
        src: <<-CR,
          module D7c
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes}, visibility: :protected do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "visibility must be :public or :private",
      }

      cases << {
        tag: "compile_fuse_fma_int",
        src: <<-CR,
          module D7d
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes}, fuse_fma: true do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "fuse_fma is only supported for Float32 and Float64",
      }

      cases << {
        tag: "compile_bad_range_lowering",
        src: <<-CR,
          module D7e
            SIMD::Kernel::Compiler.compile :k, #{isa},
              params: {dst: Bytes, input: Bytes}, range_lowering: :bad do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "range_lowering must be :saturating or :minmax",
      }

      # Row 8: Invalid option types - compile_float (floating-point-kernel-compiler/10-options.crfrag)
      cases << {
        tag: "float_bad_name",
        src: <<-CR,
          module D8a
            SIMD::Kernel::Compiler.compile_float :Bad, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)}, scalar_only: #{fscal} do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "expected a literal lower-case method name",
      }

      cases << {
        tag: "float_bad_trace",
        src: <<-CR,
          module D8b
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)}, trace: 1, scalar_only: #{fscal} do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "trace and scalar_only must be Boolean literals",
      }

      cases << {
        tag: "float_bad_visibility",
        src: <<-CR,
          module D8c
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)}, visibility: :internal, scalar_only: #{fscal} do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "visibility must be :public or :private",
      }

      cases << {
        tag: "float_bad_fuse_fma",
        src: <<-CR,
          module D8d
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)}, fuse_fma: 1, scalar_only: #{fscal} do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "fuse_fma must be a Boolean literal",
      }

      cases << {
        tag: "float_bad_element_type",
        src: <<-CR,
          module D8e
            SIMD::Kernel::Compiler.compile_float :k, #{isa},
              params: {dst: Slice(Float32), input: Slice(Float32)}, element_type: Int32, scalar_only: #{fscal} do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "element_type must be Float32 or Float64",
      }

      # Row 9: Invalid option types - compile_family (kernel-family/10-options-infer.crfrag)
      cases << {
        tag: "family_bad_range_lowering",
        src: <<-CR,
          module D9a
            SIMD::Kernel::Compiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, range_lowering: :bad do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "range_lowering must be :saturating or :minmax",
      }

      cases << {
        tag: "family_bad_fold_linear",
        src: <<-CR,
          module D9b
            SIMD::Kernel::Compiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, fold_linear: 1 do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "fold_linear must be a Boolean literal",
      }

      cases << {
        tag: "family_bad_trace",
        src: <<-CR,
          module D9c
            SIMD::Kernel::Compiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, trace: :all do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "trace must be true, false, or :family",
      }

      cases << {
        tag: "family_bad_fuse_fma",
        src: <<-CR,
          module D9d
            SIMD::Kernel::Compiler.compile_family :k,
              params: {dst: Bytes, input: Bytes}, fuse_fma: 1 do
              store(:dst, load(:input))
            end
          end
        CR
        expected: "fuse_fma must be a Boolean literal",
      }

      {% if flag?(:x86_64) %}
        # Row 10: Pressure exhaustion - 50-hoist-invariants.crfrag
        cases << {
          tag: "pressure_hoisted_11",
          src: <<-CR,
            module D10a
              SIMD::Kernel::Compiler.compile :k, :sse2,
                params: {
                  dst: Bytes, input: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
                  p5: UInt8, p6: UInt8, p7: UInt8, p8: UInt8, p9: UInt8, p10: UInt8,
                } do
                x = load(:input)
                v0 = add_wrap(x, :p0)
                v1 = add_wrap(v0, :p1)
                v2 = add_wrap(v1, :p2)
                v3 = add_wrap(v2, :p3)
                v4 = add_wrap(v3, :p4)
                v5 = add_wrap(v4, :p5)
                v6 = add_wrap(v5, :p6)
                v7 = add_wrap(v6, :p7)
                v8 = add_wrap(v7, :p8)
                v9 = add_wrap(v8, :p9)
                v10 = add_wrap(v9, :p10)
                store(:dst, v10)
              end
            end
          CR
          expected: "unsupported register pressure: too many hoisted scalar/literal/bound parameters",
        }

        t16_0 = Probe.lookup16_table(0)
        t16_1 = Probe.lookup16_table(1)
        t16_2 = Probe.lookup16_table(2)
        t16_3 = Probe.lookup16_table(3)
        t16_4 = Probe.lookup16_table(4)
        t16_5 = Probe.lookup16_table(5)
        cases << {
          tag: "pressure_lookup16_6",
          src: <<-CR,
            module D10b
              SIMD::Kernel::Compiler.compile :k, :sse41,
                params: {dst: Bytes, input: Bytes} do
                x = load(:input)
                a = lookup16(x, #{t16_0})
                b = lookup16(a, #{t16_1})
                c = lookup16(b, #{t16_2})
                d = lookup16(c, #{t16_3})
                e = lookup16(d, #{t16_4})
                f = lookup16(e, #{t16_5})
                store(:dst, f)
              end
            end
          CR
          expected: "at most five distinct lookup tables",
        }

        t64_0 = Probe.lookup64_table(0)
        t64_1 = Probe.lookup64_table(1)
        t64_2 = Probe.lookup64_table(2)
        cases << {
          tag: "pressure_lookup64_3",
          src: <<-CR,
            module D10c
              SIMD::Kernel::Compiler.compile :k, :sse41,
                params: {dst: Bytes, input: Bytes} do
                x = load(:input)
                a = lookup64(x, #{t64_0})
                b = lookup64(a, #{t64_1})
                c = lookup64(b, #{t64_2})
                store(:dst, c)
              end
            end
          CR
          expected: "distinct lookup64 tables",
        }

        # Row 11: Pressure exhaustion - 54-allocate-fixed.crfrag
        # 6 hoisted params (<= 10) + 2 distinct lookup64 tables (2 shared + 8 quarter regs = 10 shuf_consts)
        # => shuf_base = 6, shuf_consts occupies 6..15, so sum_acc = 16 >= 16.
        cases << {
          tag: "pressure_alloc_fixed_sum_acc",
          src: <<-CR,
            module D11a
              SIMD::Kernel::Compiler.compile :k, :sse41,
                params: {
                  input: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8, p5: UInt8,
                } do
                x = load(:input)
                v0 = add_wrap(x, :p0)
                v1 = add_wrap(v0, :p1)
                v2 = add_wrap(v1, :p2)
                v3 = add_wrap(v2, :p3)
                v4 = add_wrap(v3, :p4)
                v5 = add_wrap(v4, :p5)
                a = lookup64(v5, #{t64_0})
                b = lookup64(a, #{t64_1})
                sum_wrap(b)
              end
            end
          CR
          expected: "unsupported register pressure: reduction accumulator",
        }

        cases << {
          tag: "pressure_alloc_fixed_min_acc",
          src: <<-CR,
            module D11b
              SIMD::Kernel::Compiler.compile :k, :sse41,
                params: {
                  input: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8, p5: UInt8,
                } do
                x = load(:input)
                v0 = add_wrap(x, :p0)
                v1 = add_wrap(v0, :p1)
                v2 = add_wrap(v1, :p2)
                v3 = add_wrap(v2, :p3)
                v4 = add_wrap(v3, :p4)
                v5 = add_wrap(v4, :p5)
                a = lookup64(v5, #{t64_0})
                b = lookup64(a, #{t64_1})
                min_reduce(b)
              end
            end
          CR
          expected: "unsupported register pressure: extremum accumulator",
        }

        cases << {
          tag: "pressure_alloc_fixed_widen_zero",
          src: <<-CR,
            module D11c
              SIMD::Kernel::Compiler.compile :k, :sse41,
                params: {
                  input: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8,
                } do
                x = load(:input)
                v0 = add_wrap(x, :p0)
                v1 = add_wrap(v0, :p1)
                v2 = add_wrap(v1, :p2)
                v3 = add_wrap(v2, :p3)
                v4 = add_wrap(v3, :p4)
                a = lookup64(v4, #{t64_0})
                b = lookup64(a, #{t64_1})
                sum_widen(b)
              end
            end
          CR
          expected: "unsupported register pressure: widened/byte zero invariant",
        }
      {% elsif flag?(:aarch64) %}
        # NEON 54-allocate-fixed.crfrag (7 hoisted params + 6 lookup64 tables at 4 registers each
        # plus 1 shared = 7 + 25 = 32 NEON registers -> no register left for sum_acc)
        t64_0 = Probe.lookup64_table(0)
        t64_1 = Probe.lookup64_table(1)
        t64_2 = Probe.lookup64_table(2)
        t64_3 = Probe.lookup64_table(3)
        t64_4 = Probe.lookup64_table(4)
        t64_5 = Probe.lookup64_table(5)
        cases << {
          tag: "pressure_alloc_fixed_neon_acc",
          src: <<-CR,
            module D11n
              SIMD::Kernel::Compiler.compile :k, :neon,
                params: {
                  input: Bytes,
                  p0: UInt8, p1: UInt8, p2: UInt8, p3: UInt8, p4: UInt8, p5: UInt8, p6: UInt8,
                } do
                x = load(:input)
                v0 = add_wrap(x, :p0)
                v1 = add_wrap(v0, :p1)
                v2 = add_wrap(v1, :p2)
                v3 = add_wrap(v2, :p3)
                v4 = add_wrap(v3, :p4)
                v5 = add_wrap(v4, :p5)
                v6 = add_wrap(v5, :p6)
                a = lookup64(v6, #{t64_0})
                b = lookup64(a, #{t64_1})
                c = lookup64(b, #{t64_2})
                d = lookup64(c, #{t64_3})
                e = lookup64(d, #{t64_4})
                f = lookup64(e, #{t64_5})
                sum_widen(f)
              end
            end
          CR
          expected: "unsupported register pressure: reduction accumulator",
        }
      {% end %}

      results = Probe.run_batch(cases)
      results.size.should eq(cases.size)
      results.each do |res|
        res[:code].should_not eq(0), "expected probe '#{res[:tag]}' to fail compilation, but it succeeded"
        res[:stderr].should contain(res[:expected]), "probe '#{res[:tag]}' stderr did not contain #{res[:expected].inspect}:\n#{res[:stderr]}"
      end
    end
  end
end
