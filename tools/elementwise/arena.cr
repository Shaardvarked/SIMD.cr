module Pilot
  # Keep pointer order, stride and residues identical across workers.
  # Independent allocations can reverse the comparisons in the alias checks.
  class Arena(T)
    @storage : Slice(T)
    @start : Int32
    @stride : Int32

    def initialize(@n : Int32, count : Int32)
      @stride = ((@n + 34 + 4095) // 4096) * 4096
      @storage = Slice(T).new(count * @stride + 4096, T.new(999))
      @start = 16 + ((16384 - (@storage.to_unsafe + 16).address % 16384) % 16384).to_i // sizeof(T)
    end

    def buffer(slot, offset = 0)
      Buffer(T).new(@storage, @start + slot * @stride + offset // sizeof(T), @n, offset)
    end
  end

  class Buffer(T)
    getter data : Slice(T)

    def initialize(@arena : Slice(T), @front : Int32, n, offset)
      @data = @arena[@front, n]
      raise "placement" unless @data.to_unsafe.address % 16384 == offset
    end

    def check_guards
      tail = @front + @data.size
      raise "overrun" unless @arena[@front - 16, 16].all?(&.==(999)) && @arena[tail, 16].all?(&.==(999))
    end
  end
end
