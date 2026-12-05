module SIMDTestSupport
  CANARY_BYTE = 0x5a_u8

  # Allocates a slice prefilled with a canary pattern (default 0x5a).
  def self.canary_buffer(t : T.class, size : Int32, fill : Int32 = 0x5a) : Slice(T) forall T
    Slice(T).new(size) { T.new!(fill) }
  end

  # Allocates a padded slice of `offset + n + pad` elements prefilled with a
  # canary pattern (default 0x5a).
  def self.padded_canary_buffer(t : T.class, n : Int32, pad : Int32, offset : Int32 = 0, fill : Int32 = 0x5a) : Slice(T) forall T
    Slice(T).new(offset + n + pad) { T.new!(fill) }
  end

  # Allocates a destination buffer of `n + pad` elements with a recognisable
  # non-constant pattern (`i * 37 + salt`) so out-of-bounds writes are caught.
  def self.dest_canary(t : T.class, n : Int32, pad : Int32, salt : Int32 = 11) : Slice(T) forall T
    Slice(T).new(n + pad) { |i| T.new!(i &* 37 &+ salt) }
  end

  # Returns true if every element outside `[offset, offset + n)` still equals
  # the canary value.
  def self.canary_intact?(buf : Slice(T), offset : Int32, n : Int32, fill : Int32 = 0x5a) : Bool forall T
    sentinel = T.new!(fill)
    (0...offset).all? { |i| buf[i] == sentinel } &&
      ((offset + n)...buf.size).all? { |i| buf[i] == sentinel }
  end

  # Bit-exact float comparison treating any NaN as matching any NaN.
  def self.same_bits?(a : Float32, b : Float32) : Bool
    (a.nan? && b.nan?) || a.unsafe_as(UInt32) == b.unsafe_as(UInt32)
  end

  def self.same_bits?(a : Float64, b : Float64) : Bool
    (a.nan? && b.nan?) || a.unsafe_as(UInt64) == b.unsafe_as(UInt64)
  end

  def self.same_bits?(a : Slice(T), b : Slice(T)) : Bool forall T
    a.size == b.size && (0...a.size).all? { |i| same_bits?(a[i], b[i]) }
  end

  def self.same_bits?(a, b) : Bool
    a == b
  end
end
