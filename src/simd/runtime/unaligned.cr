# :nodoc:
# A Slice(T) may start at any byte. Typed pointer reads and writes would
# promise natural alignment to LLVM. A constant-size byte copy preserves
# the bits and lets the optimizer choose an unaligned load or store.
module SIMD::Unaligned
  # Kernel callers validate ranges and writability before entering a loop.
  # Expand in place so attributed kernels never call an external helper.
  macro load(pointer, type)
    begin
      %value = uninitialized {{type}}
      LibIntrinsics.memcpy(pointerof(%value).as(Void*), ({{pointer}}).as(Void*), sizeof({{type}}).to_u64!, false)
      %value
    end
  end

  macro store(pointer, type, value)
    begin
      %value = ({{value}}).as({{type}})
      LibIntrinsics.memcpy(({{pointer}}).as(Void*), pointerof(%value).as(Void*), sizeof({{type}}).to_u64!, false)
    end
  end

  # Check all input extents and writability before changing any lane.
  # Fetch all inputs before the store, including when two views share the
  # destination. The block supplies the independent Scalar arithmetic.
  # Mixed-width transforms index each pointer in its own element type.
  def self.transform(dst : Slice(R), a : Slice(T), & : T -> R) : Nil forall T, R
    n = dst.size
    return if n <= 0
    raise IndexError.new if n > a.size
    raise "Can't write to read-only Slice" if dst.read_only?
    n.times do |i|
      x = SIMD::Unaligned.load(a.to_unsafe + i, T)
      SIMD::Unaligned.store(dst.to_unsafe + i, R, (yield x))
    end
  end

  def self.transform(dst : Slice(R), a : Slice(T), b : Slice(U), & : T, U -> R) : Nil forall T, U, R
    n = dst.size
    return if n <= 0
    raise IndexError.new if n > a.size || n > b.size
    raise "Can't write to read-only Slice" if dst.read_only?
    n.times do |i|
      x = SIMD::Unaligned.load(a.to_unsafe + i, T)
      y = SIMD::Unaligned.load(b.to_unsafe + i, U)
      SIMD::Unaligned.store(dst.to_unsafe + i, R, (yield x, y))
    end
  end

  def self.transform(dst : Slice(T), a : Slice(T), b : Slice(T), c : Slice(T), & : T, T, T -> T) : Nil forall T
    n = dst.size
    return if n <= 0
    raise IndexError.new if n > a.size || n > b.size || n > c.size
    raise "Can't write to read-only Slice" if dst.read_only?
    n.times do |i|
      x = SIMD::Unaligned.load(a.to_unsafe + i, T)
      y = SIMD::Unaligned.load(b.to_unsafe + i, T)
      z = SIMD::Unaligned.load(c.to_unsafe + i, T)
      SIMD::Unaligned.store(dst.to_unsafe + i, T, (yield x, y, z))
    end
  end
end
