# Round 10 (X10b.1): a tier variant's feature string replaces --mattr but
# keeps --mcpu, so under `--mcpu=x86-64-v3 --mattr=-avx2` the +sse4.1
# variant regains AVX2 from the CPU. `cpu: "x86-64"` pins the variant's
# CPU, so it gets exactly its tier's features whatever the build names.
# Cross-compile for x86_64-unknown-linux-gnu with --release --emit asm,
# with and without `--mcpu=x86-64-v3 --mattr=-avx2`; read with scan_r12.py.
macro clamp_variant(name, attr)
  @[NoInline]
  {{attr.id}}
  def {{name.id}}(d : Pointer(Int32), v : Pointer(Int32), l : Pointer(Int32), h : Pointer(Int32), n : Int64) : Nil
    i = 0_i64
    while i < n
      x = (v + i).value
      lo = (l + i).value
      hi = (h + i).value
      t = x < lo ? lo : x
      (d + i).value = t > hi ? hi : t
      i &+= 1
    end
  end
end

clamp_variant clamp_base, ""
clamp_variant clamp_sse41, %(@[TargetFeature("+sse4.1")])
clamp_variant clamp_sse41_pinned, %(@[TargetFeature("+sse4.1", cpu: "x86-64")])
clamp_variant clamp_avx2_pinned, %(@[TargetFeature("+avx2", cpu: "x86-64")])

n = (ARGV.size + 64).to_i64
p = Pointer(Int32).malloc(n * 4)
clamp_base(p, p + n, p + 2 * n, p + 3 * n, n)
clamp_sse41(p, p + n, p + 2 * n, p + 3 * n, n)
clamp_sse41_pinned(p, p + n, p + 2 * n, p + 3 * n, n)
clamp_avx2_pinned(p, p + n, p + 2 * n, p + 3 * n, n)
puts p[0]
