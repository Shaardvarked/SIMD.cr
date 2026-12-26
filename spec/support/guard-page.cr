{% if flag?(:win32) %}
  require "c/memoryapi"
{% elsif flag?(:unix) %}
  require "c/sys/mman"
  require "c/unistd"
{% end %}

module Test::Support
  # The bytes before the guard page that `guarded_end` and `guarded_start`
  # can hand out: two OS pages (8 KiB on Windows and most Linux, 32 KiB on
  # macOS on Apple silicon).
  def self.guarded_bytes : Int32
    {% if flag?(:win32) %}
      2 * 4096
    {% else %}
      2 * LibC.sysconf(LibC::SC_PAGESIZE).to_i32
    {% end %}
  end

  # Allocates two readable/writable OS pages immediately followed by one
  # inaccessible guard page, returning a pointer to the first byte of the
  # inaccessible page (the end of the second writable page).
  def self.guarded_end : UInt8*
    {% if flag?(:win32) %}
      page = 4096
      base = LibC.VirtualAlloc(
        Pointer(Void).null,
        LibC::SizeT.new(3 * page),
        (LibC::MEM_COMMIT | LibC::MEM_RESERVE).to_u32,
        LibC::PAGE_READWRITE.to_u32
      )
      raise "VirtualAlloc failed" if base.null?
      old_protect = LibC::DWORD.new(0)
      ok = LibC.VirtualProtect(
        (base.as(UInt8*) + 2 * page).as(Void*),
        LibC::SizeT.new(page),
        LibC::DWORD.new(0x01), # PAGE_NOACCESS (not exported in Crystal winnt.cr)
        pointerof(old_protect)
      )
      if ok == 0
        LibC.VirtualFree(base, LibC::SizeT.new(0), LibC::DWORD.new(0x8000)) # MEM_RELEASE
        raise "VirtualProtect failed"
      end
      base.as(UInt8*) + 2 * page
    {% elsif flag?(:unix) %}
      page = LibC.sysconf(LibC::SC_PAGESIZE)
      raise "sysconf(_SC_PAGESIZE) failed" if page <= 0
      total = LibC::SizeT.new(3) * page
      base = LibC.mmap(nil, total, LibC::PROT_READ | LibC::PROT_WRITE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0)
      raise "mmap failed" if base == LibC::MAP_FAILED
      unless LibC.mprotect(base.as(UInt8*) + 2 * page, LibC::SizeT.new(page), LibC::PROT_NONE) == 0
        LibC.munmap(base, total)
        raise "mprotect failed"
      end
      base.as(UInt8*) + 2 * page
    {% else %}
      raise "Test::Support.guarded_end is unsupported on this platform"
    {% end %}
  end

  # Allocates one inaccessible guard page immediately followed by two
  # readable/writable OS pages, returning a pointer to the first byte of the
  # writable region (immediately after the guard page).
  def self.guarded_start : UInt8*
    {% if flag?(:win32) %}
      page = 4096
      base = LibC.VirtualAlloc(
        Pointer(Void).null,
        LibC::SizeT.new(3 * page),
        (LibC::MEM_COMMIT | LibC::MEM_RESERVE).to_u32,
        LibC::PAGE_READWRITE.to_u32
      )
      raise "VirtualAlloc failed" if base.null?
      old_protect = LibC::DWORD.new(0)
      ok = LibC.VirtualProtect(
        base,
        LibC::SizeT.new(page),
        LibC::DWORD.new(0x01), # PAGE_NOACCESS (not exported in Crystal winnt.cr)
        pointerof(old_protect)
      )
      if ok == 0
        LibC.VirtualFree(base, LibC::SizeT.new(0), LibC::DWORD.new(0x8000)) # MEM_RELEASE
        raise "VirtualProtect failed"
      end
      base.as(UInt8*) + page
    {% elsif flag?(:unix) %}
      page = LibC.sysconf(LibC::SC_PAGESIZE)
      raise "sysconf(_SC_PAGESIZE) failed" if page <= 0
      total = LibC::SizeT.new(3) * page
      base = LibC.mmap(Pointer(Void).null, total, LibC::PROT_READ | LibC::PROT_WRITE, LibC::MAP_PRIVATE | LibC::MAP_ANON, -1, 0)
      raise "mmap failed" if base == LibC::MAP_FAILED
      unless LibC.mprotect(base, LibC::SizeT.new(page), LibC::PROT_NONE) == 0
        LibC.munmap(base, total)
        raise "mprotect failed"
      end
      base.as(UInt8*) + page
    {% else %}
      raise "Test::Support.guarded_start is unsupported on this platform"
    {% end %}
  end

  # Unmaps a 3-page mapping previously returned by `guarded_end`.
  def self.release_guarded_end(ptr : UInt8*) : Nil
    {% if flag?(:win32) %}
      page = 4096
      base = (ptr - 2 * page).as(Void*)
      ok = LibC.VirtualFree(base, LibC::SizeT.new(0), LibC::DWORD.new(0x8000)) # MEM_RELEASE
      raise "VirtualFree failed" if ok == 0
    {% elsif flag?(:unix) %}
      page = LibC.sysconf(LibC::SC_PAGESIZE)
      raise "sysconf(_SC_PAGESIZE) failed" if page <= 0
      base = (ptr - 2 * page).as(Void*)
      raise "munmap failed" unless LibC.munmap(base, LibC::SizeT.new(3) * page) == 0
    {% else %}
      raise "Test::Support.release_guarded_end is unsupported on this platform"
    {% end %}
  end

  # Unmaps a 3-page mapping previously returned by `guarded_start`.
  def self.release_guarded_start(ptr : UInt8*) : Nil
    {% if flag?(:win32) %}
      page = 4096
      base = (ptr - page).as(Void*)
      ok = LibC.VirtualFree(base, LibC::SizeT.new(0), LibC::DWORD.new(0x8000)) # MEM_RELEASE
      raise "VirtualFree failed" if ok == 0
    {% elsif flag?(:unix) %}
      page = LibC.sysconf(LibC::SC_PAGESIZE)
      raise "sysconf(_SC_PAGESIZE) failed" if page <= 0
      base = (ptr - page).as(Void*)
      raise "munmap failed" unless LibC.munmap(base, LibC::SizeT.new(3) * page) == 0
    {% else %}
      raise "Test::Support.release_guarded_start is unsupported on this platform"
    {% end %}
  end

  # Block-scoped helper around `guarded_end` that unmaps the region on exit.
  def self.with_guarded_end(& : UInt8* ->)
    ptr = guarded_end
    begin
      yield ptr
    ensure
      release_guarded_end(ptr)
    end
  end

  # Block-scoped helper around `guarded_start` that unmaps the region on exit.
  def self.with_guarded_start(& : UInt8* ->)
    ptr = guarded_start
    begin
      yield ptr
    ensure
      release_guarded_start(ptr)
    end
  end

  # Yields four pointers that each start after a guard page, and `false`. Then four
  # that each end at one, and `true`.
  def self.with_four_guards(& : UInt8*, UInt8*, UInt8*, UInt8*, Bool ->)
    with_guarded_start do |p1|
      with_guarded_start do |p2|
        with_guarded_start do |p3|
          with_guarded_start do |p4|
            yield p1, p2, p3, p4, false
          end
        end
      end
    end
    with_guarded_end do |p1|
      with_guarded_end do |p2|
        with_guarded_end do |p3|
          with_guarded_end do |p4|
            yield p1, p2, p3, p4, true
          end
        end
      end
    end
  end

  {% unless flag?(:win32) || flag?(:bits32) %}
    # Element 2**29 is byte 2**31 and element 2**30 is byte 2**32, so an offset
    # scaled in 32 bits would reach the wrong place. The mapping is longer than
    # that, but only the pages a test touches take memory.
    FAR_COUNT  = (1 << 30) + 16
    FAR_PLACES = [0, 1 << 29, (1 << 29) + 1, (1 << 29) - 1, 1 << 30, FAR_COUNT - 1, 5]

    def self.with_far_memory(& : Slice(UInt32) ->)
      flags = LibC::MAP_PRIVATE | LibC::MAP_ANON {% if flag?(:linux) %} | 0x4000 {% end %} # MAP_NORESERVE
      map = LibC.mmap(nil, LibC::SizeT.new(FAR_COUNT) * 4, LibC::PROT_READ | LibC::PROT_WRITE, flags, -1, 0)
      raise "mmap failed" if map == LibC::MAP_FAILED
      begin
        yield Slice(UInt32).new(map.as(UInt32*), FAR_COUNT)
      ensure
        LibC.munmap(map, LibC::SizeT.new(FAR_COUNT) * 4)
      end
    end
  {% end %}
end
