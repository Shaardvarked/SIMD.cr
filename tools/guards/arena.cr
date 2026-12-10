require "c/sys/mman"
require "c/unistd"

{% if flag?(:linux) && flag?(:x86_64) %}
  module CompilerGuard
    PAGE = LibC.sysconf(LibC::SC_PAGESIZE).to_i

    # A reusable multi-page guard arena: [PROT_NONE | @usable_pages * RW | PROT_NONE].
    struct GuardArena
      getter base : Pointer(UInt8)
      getter usable_pages : Int32

      def initialize(@usable_pages : Int32 = 1)
        total = (@usable_pages + 2) * PAGE
        mem = LibC.mmap(nil, total, LibC::PROT_NONE, LibC::MAP_PRIVATE | LibC::MAP_ANONYMOUS, -1, 0)
        raise "mmap failed" if mem == LibC::MAP_FAILED
        @base = mem.as(Pointer(UInt8))
        middle = @base + PAGE
        unless LibC.mprotect(middle.as(Void*), @usable_pages * PAGE, LibC::PROT_READ | LibC::PROT_WRITE) == 0
          LibC.munmap(mem, total)
          raise "mprotect failed"
        end
      end

      def slice(type : T.class, count : Int32, edge : Symbol) : Slice(T) forall T
        usable_bytes = @usable_pages * PAGE
        bytes = count * sizeof(T)
        raise "invalid guard slice: #{bytes} > #{usable_bytes}" unless bytes >= 0 && bytes <= usable_bytes
        middle = @base + PAGE
        start = edge == :right ? middle + usable_bytes - bytes : middle
        Slice(T).new(start.as(T*), count)
      end

      def release : Nil
        raise "munmap failed" unless LibC.munmap(@base.as(Void*), (@usable_pages + 2) * PAGE) == 0
      end
    end
  end
{% end %}
