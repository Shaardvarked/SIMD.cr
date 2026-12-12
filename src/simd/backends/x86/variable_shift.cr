module SIMD::X86::AVX2
  # Each kernel is a slice method, inlined where it is called, around one that
  # takes the pointers and the length (`stream_loops`, avx2/numeric.cr). The
  # counts are the second input, so `dest` may be `counts` itself.
  macro variable_shift(name, type, opcode)
    @[AlwaysInline]
    def self.{{name.id}}(dst : Slice({{type}}), input : Slice({{type}}), counts : Slice(UInt32)) : Nil
      {{name.id}}_avx2(dst.to_unsafe, input.to_unsafe, counts.to_unsafe, dst.size)
    end

    @[TargetFeature("+avx2", cpu: "x86-64")]
    def self.{{name.id}}_avx2(dest : Pointer({{type}}), left : Pointer({{type}}), right : Pointer(UInt32), n : Int32) : Nil
      i = 0_i64
      stream_loops {{type}}, 4, 2, "{{opcode.id}} %M, %A, %A"
      SIMD::Loops.shift_tail({{name}}, {{type}}, dest, left, right, i, n, per_lane: true)
    end
  end

  variable_shift shift_left, UInt32, vpsllvd
  variable_shift shift_right, UInt32, vpsrlvd
  variable_shift shift_right_arithmetic, Int32, vpsravd
end
