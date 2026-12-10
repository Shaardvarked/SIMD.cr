module SIMD
  # :nodoc:
  module Validation
    # Compute byte length in UInt64 without Slice#bytesize Int32 overflow on >= 2 GiB slices.
    def self.bytesize_u64(slice : Slice(T)) : UInt64 forall T
      raise ArgumentError.new("slice length must be non-negative") if slice.size < 0
      slice.size.to_u64 * sizeof(T).to_u64
    end

    # Union-typed slices (e.g. `Slice(Float32) | Bytes`, the block variable when
    # family validation iterates a mixed-type Tuple) cannot bind the `T` above:
    # Crystal rejects the union instead of dispatching per member. Pointer
    # arithmetic is an instance call, so it does dispatch per member and yields
    # each runtime element size; `sizeof` of the union type would not.
    def self.bytesize_u64(slice : Slice) : UInt64
      raise ArgumentError.new("slice length must be non-negative") if slice.size < 0
      return 0_u64 if slice.empty?
      elem_bytes = ((slice.to_unsafe + 1).address &- slice.to_unsafe.address).to_u64
      slice.size.to_u64 * elem_bytes
    end

    # Compare byte intervals without forming a potentially overflowing end pointer.
    def self.regions_overlap?(left : Slice(L), right : Slice(R)) : Bool forall L, R
      raise ArgumentError.new("slice length must be non-negative") if left.size < 0 || right.size < 0
      return false if left.empty? || right.empty?
      a, b = left.to_unsafe.address.to_u64, right.to_unsafe.address.to_u64
      # The comparison orders the subtraction, so it cannot wrap; a checked
      # `-` left an overflow branch in every validator.
      a <= b ? b &- a < bytesize_u64(left) : a &- b < bytesize_u64(right)
    end

    def self.regions_overlap?(left : Slice, right : Slice) : Bool
      raise ArgumentError.new("slice length must be non-negative") if left.size < 0 || right.size < 0
      return false if left.empty? || right.empty?
      a, b = left.to_unsafe.address.to_u64, right.to_unsafe.address.to_u64
      a <= b ? b &- a < bytesize_u64(left) : a &- b < bytesize_u64(right)
    end

    # Raw SIMD stores bypass Slice#[]=, so enforce its write-permission boundary
    # once before dispatch, including empty read-only slices.
    def self.validate_writable!(dst : Slice(T)) : Nil forall T
      raise ArgumentError.new("slice length must be non-negative") if dst.size < 0
      if dst.read_only?
        raise ArgumentError.new("destination slice is read-only")
      end
    end

    def self.validate_writable!(dst : Slice) : Nil
      raise ArgumentError.new("slice length must be non-negative") if dst.size < 0
      if dst.read_only?
        raise ArgumentError.new("destination slice is read-only")
      end
    end
  end

  private def self.validate_writable!(dst : Slice(T)) : Nil forall T
    Validation.validate_writable!(dst)
  end

  private def self.regions_overlap?(left : Slice(L), right : Slice(R)) : Bool forall L, R
    Validation.regions_overlap?(left, right)
  end

  # Packed mask storage: logical lane i maps to bit (i & 7) of byte (i >> 3).
  # A canonical mask contains ceil(n/8) bytes and has zero unused high bits.
  # All consumer operations check canonical padding before writing.
  private def self.packed_byte_count(length : Int32) : Int32
    raise ArgumentError.new("negative logical mask length") if length < 0
    ((length.to_i64 + 7) // 8).to_i32
  end

  private def self.validate_packed_mask!(packed : Bytes, length : Int32) : Nil
    expected = packed_byte_count(length)
    raise ArgumentError.new("packed mask length mismatch") unless packed.size == expected
    rem = length & 7
    if rem != 0 && (packed[expected - 1] & ~(0xff_u8 >> (8 - rem))) != 0
      raise ArgumentError.new("nonzero packed mask padding")
    end
  end
end
