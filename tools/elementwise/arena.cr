module Pilot
  ALIGNMENT_BYTES = 16384

  # Keep pointer order, stride and residues identical across workers.
  # Independent allocations can reverse the comparisons in the alias checks.
  class Arena(T)
    @storage : Slice(T)
    @start : Int32
    @stride : Int32

    def initialize(@n : Int32, count : Int32)
      # Reserve two 16-element guards and room for an eight-byte offset.
      alignment = ALIGNMENT_BYTES // sizeof(T)
      span = @n + 32 + 8 // sizeof(T)
      @stride = ((span + alignment - 1) // alignment) * alignment
      @storage = Slice(T).new(count * @stride + alignment, Buffer(T).guard)
      residue = (@storage.to_unsafe + 16).address % ALIGNMENT_BYTES
      @start = 16 + ((ALIGNMENT_BYTES - residue) % ALIGNMENT_BYTES).to_i // sizeof(T)
    end

    def buffer(slot, offset = 0)
      Buffer(T).new(@storage, @start + slot * @stride + offset // sizeof(T), @n, offset)
    end
  end

  class Buffer(T)
    getter data : Slice(T)

    def self.guard : T
      T.new(sizeof(T) == 1 ? 89 : 999)
    end

    def initialize(@arena : Slice(T), @front : Int32, n, offset)
      @data = @arena[@front, n]
      raise "placement" unless @data.to_unsafe.address % ALIGNMENT_BYTES == offset
    end

    def check_guards
      tail = @front + @data.size
      guard = Buffer(T).guard
      raise "overrun" unless @arena[@front - 16, 16].all?(&.==(guard)) && @arena[tail, 16].all?(&.==(guard))
    end
  end
end
