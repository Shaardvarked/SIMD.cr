require "../src/SIMD"

# Compares SIMD.cr with hand-written C for the same work: comparing rows
# of 16-byte blocks or inputs under 16 bytes, and byte and byte-set search.
# SIMD.cr should not be slower. docs/WHY-IT-MATCHES-C.md explains the results.
#
# Run it with tools/benchmark-versus-C.sh, which compiles the C files.
# This program prints one line per case, name, C ns and SIMD.cr ns, or with
# `summary FILE...` the medians over several such runs. Both sides run in
# this process, sample by sample, and must agree before being timed.
{% raise "run tools/benchmark-versus-C.sh" unless env("SIMD_VERSUS_C_OBJECTS") %}
{% begin %}
@[Link(ldflags: {{ env("SIMD_VERSUS_C_OBJECTS") }})]
lib DirectC
  fun c_first_block(a : UInt8*, b : UInt8*, blocks : Int32) : Int32
  fun c_any_change(a : UInt8*, b : UInt8*, blocks : Int32) : Int32
  fun c_fill_blocks(buffer : UInt8*, block : UInt8*, blocks : Int32) : Void
  fun c_short_first(a : UInt8*, b : UInt8*, size : Int64) : Int64
  fun c_short_equal(a : UInt8*, b : UInt8*, size : Int64) : Int32
  fun c_library_first(a : UInt8*, b : UInt8*, size : Int64) : Int64
  fun c_words_first(a : UInt8*, b : UInt8*, size : Int64) : Int64
  fun c_find_byte(input : UInt8*, size : Int64, needle : UInt8) : Int64
  fun c_find_in_set(input : UInt8*, size : Int64, set : UInt8*) : Int64
  {% if flag?(:x86_64) %}
    fun c_rows_tier(tier : Int32) : Void
    fun c_search_tier(tier : Int32) : Void
  {% end %}
end
{% end %}

# A case counts as slower when SIMD.cr takes over 10% longer and over 0.2 ns
# more. Unchanged code moves by about that much between builds.
SLOWER_RATIO  = 1.10
SLOWER_NS     =  0.2
SLOWER_CYCLES =  0.8

# Marks the cases that time a plain Crystal loop, which are not counted.
PLAIN_LOOP = "(plain loop)"

# With CYCLES=1, on macOS: medians of cycles and instructions per call instead,
# for each kind of core.
if ARGV[0]? == "summary" && ENV["CYCLES"]?
  samples = Hash({String, String}, Array(Array(Float64))).new { |hash, key| hash[key] = [] of Array(Float64) }
  ARGV[1..].each do |path|
    File.each_line(path) do |line|
      name, core, *counts = line.split('\t')
      samples[{name, core}] << counts.map(&.to_f)
    end
  end
  puts "%-38s %-5s %17s %17s" % {"cycles (instructions) per call", "cores", "C", "SIMD.cr"}
  samples.keys.map(&.[0]).uniq!.each do |name|
    {"fast", "slow"}.each do |core|
      next unless counts = samples[{name, core}]?
      c, c_run, simd, simd_run = (0..3).map { |i| counts.map(&.[i]).sort![counts.size // 2] }
      behind = !name.ends_with?(PLAIN_LOOP) && simd > SLOWER_RATIO * c && simd - c > SLOWER_CYCLES
      puts "%-38s %-5s %8.1f (%6.0f) %8.1f (%6.0f)%s" % {name, core, c, c_run, simd, simd_run, behind ? "  slower" : ""}
    end
  end
  exit
end

# The median of the runs with SWAP=1 and that of the others, and the mean of the two.
def middle(runs : Array(Float64)) : Float64
  halves = {0, 1}.map { |half| runs.each_with_index.select { |(_, run)| run % 2 == half }.map(&.[0]).to_a }.reject(&.empty?)
  halves.sum { |half| half.sort[half.size // 2] } / halves.size
end

if ARGV[0]? == "summary"
  runs = Hash(String, Array({Float64, Float64})).new { |hash, key| hash[key] = [] of {Float64, Float64} }
  ARGV[1..].each do |path|
    File.each_line(path) do |line|
      name, c, simd = line.split('\t')
      runs[name] << {c.to_f, simd.to_f}
    end
  end
  slower = 0
  counted = 0
  puts "%-38s %9s %9s %8s" % {"median ns per call", "C", "SIMD.cr", "ratio"}
  runs.each do |name, times|
    c = middle(times.map(&.[0]))
    simd = middle(times.map(&.[1]))
    ratio = middle(times.map { |pair| pair[1] / pair[0] })
    plain = name.ends_with?(PLAIN_LOOP)
    behind = !plain && ratio > SLOWER_RATIO && simd - c > SLOWER_NS
    counted += 1 unless plain
    slower += 1 if behind
    puts "%-38s %9.2f %9.2f %8.2f%s" % {name, c, simd, ratio, behind ? "  slower" : ""}
  end
  puts "#{slower} of #{counted} cases slower than the C (#{runs.size - counted} plain loops not counted)"
  exit
end

struct Block
  getter low : UInt64
  getter high : UInt64

  def initialize(@low, @high)
  end
end

record Rows, previous : Pointer(UInt8), current : Pointer(UInt8), width : Int32, count : Int32
alias Work = Array(Bytes)
alias Pairs = Array({Bytes, Bytes})

# SIMD.cr's side of each comparison. LLVM inlines these into the timed loop,
# which it cannot do with C. `-Dcalled` keeps them out of line for comparison.
macro library(function)
  {% if flag?(:called) %}
    @[NoInline]
  {% else %}
    @[AlwaysInline]
  {% end %}
  {{function}}
end

library def first_block(a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int32) : Int32
  (SIMD.first_mismatch(Slice.new(a, bytes), Slice.new(b, bytes)) || bytes) // 16
end

library def any_change(a : Pointer(UInt8), b : Pointer(UInt8), bytes : Int32) : Int32
  SIMD.equal_bytes?(Slice.new(a, bytes), Slice.new(b, bytes)) ? 0 : 1
end

library def short_first(a : Bytes, b : Bytes) : Int64
  (SIMD.first_mismatch(a, b) || -1).to_i64
end

library def short_equal(a : Bytes, b : Bytes) : Int32
  SIMD.equal_bytes?(a, b) ? 1 : 0
end

library def find_byte(input : Bytes, needle : UInt8) : Int64
  (SIMD.find_byte(input, needle) || -1).to_i64
end

library def find_in_set(input : Bytes, set : SIMD::Byte::Set) : Int64
  (SIMD.find_any_of(input, set) || -1).to_i64
end

# Each pair of loops differs only in the call, so both pay the same overhead.
macro rows_loop(name, &call)
  @[NoInline]
  def {{name.id}}(rows : Rows, repeats : Int32) : Int64
    total = 0_i64
    bytes = rows.width
    blocks = bytes // 16
    repeats.times do
      rows.count.times do |y|
        a = rows.previous + y &* bytes
        b = rows.current + y &* bytes
        total = total &* 31 &+ ({{call.body}})
      end
    end
    total
  end
end

rows_loop(:first_c) { DirectC.c_first_block(a, b, blocks) }
rows_loop(:first_simd) { first_block(a, b, bytes) }
rows_loop(:changed_c) { DirectC.c_any_change(a, b, blocks) }
rows_loop(:changed_simd) { any_change(a, b, bytes) }

macro pairs_loop(name, &call)
  @[NoInline]
  def {{name.id}}(pairs : Pairs, repeats : Int32) : Int64
    total = 0_i64
    repeats.times { pairs.each { |(a, b)| total = total &* 31 &+ ({{call.body}}) } }
    total
  end
end

pairs_loop(:short_first_c) { DirectC.c_short_first(a, b, a.size.to_i64) }
pairs_loop(:short_first_simd) { short_first(a, b) }
pairs_loop(:short_equal_c) { DirectC.c_short_equal(a, b, a.size.to_i64) }
pairs_loop(:short_equal_simd) { short_equal(a, b) }
pairs_loop(:library_first) { DirectC.c_library_first(a, b, a.size.to_i64) }
pairs_loop(:words_first) { DirectC.c_words_first(a, b, a.size.to_i64) }
pairs_loop(:library_equal) { 0_i64 &- DirectC.c_library_first(a, b, a.size.to_i64) }

# Counts every match in every input by searching again after each one.
macro search_loop(name, needle_type, &call)
  @[NoInline]
  def {{name.id}}(work : Work, needle : {{needle_type}}, repeats : Int32) : Int64
    total = 0_i64
    repeats.times do
      work.each do |input|
        position = 0
        while position < input.size
          rest = Slice.new(input.to_unsafe + position, input.size &- position)
          hit = ({{call.body}})
          break if hit < 0
          total = total &* 31 &+ hit
          position = position &+ hit.to_i32! &+ 1
        end
      end
    end
    total
  end
end

search_loop(:byte_c, UInt8) { DirectC.c_find_byte(rest.to_unsafe, rest.size.to_i64, needle) }
search_loop(:byte_simd, UInt8) { find_byte(rest, needle) }

# Searches one input from match to match, with the place of every next search also in `nexts`.
# `chained` goes on from the result, as a program does. `replayed` goes on from `nexts`, so the
# CPU can start a search before the last one ends. Both do the same work.
macro chain_loop(name, used, unused, &call)
  @[NoInline]
  def {{name.id}}(input : Bytes, nexts : Pointer(Int32), needle : UInt8, repeats : Int32) : Int64
    total = 0_i64
    repeats.times do
      position = 0
      at = nexts
      while position < input.size
        rest = Slice.new(input.to_unsafe + position, input.size &- position)
        hit = ({{call.body}})
        break if hit < 0
        total = total &* 31 &+ hit
        result = position &+ hit.to_i32! &+ 1
        known = at.value
        at += 1
        asm({{flag?(:x86_64) ? "movl $1, $0" : "mov ${0:w}, ${1:w}"}} : "=r"(position) : "r"({{used}}), "r"({{unused}}) : "cc" : "volatile")
      end
    end
    total
  end
end

chain_loop(:chained_c, result, known) { DirectC.c_find_byte(rest.to_unsafe, rest.size.to_i64, needle) }
chain_loop(:chained_simd, result, known) { find_byte(rest, needle) }
chain_loop(:replayed_c, known, result) { DirectC.c_find_byte(rest.to_unsafe, rest.size.to_i64, needle) }
chain_loop(:replayed_simd, known, result) { find_byte(rest, needle) }

# `byte_simd` as a program would write it: a test for `nil`, and no -1 as in the C. Making the
# -1 takes two steps that the next search waits for.
@[NoInline]
def byte_simd_nil(work : Work, needle : UInt8, repeats : Int32) : Int64
  total = 0_i64
  repeats.times do
    work.each do |input|
      position = 0
      while position < input.size
        break unless hit = SIMD.find_byte(Slice.new(input.to_unsafe + position, input.size &- position), needle)
        total = total &* 31 &+ hit
        position = position &+ hit &+ 1
      end
    end
  end
  total
end

{% if flag?(:x86_64) %}
  # The C library's own search, which hand-written code on Linux can call.
  search_loop(:memchr, UInt8) do
    found = LibC.memchr(rest.to_unsafe.as(Void*), needle.to_i32, LibC::SizeT.new(rest.size)).as(UInt8*)
    found.null? ? -1_i64 : found - rest.to_unsafe
  end
{% end %}
search_loop(:set_c, SIMD::Byte::Set) { DirectC.c_find_in_set(rest.to_unsafe, rest.size.to_i64, needle.bitmap_ptr.as(UInt8*)) }
search_loop(:set_simd, SIMD::Byte::Set) { find_in_set(rest, needle) }
search_loop(:any2_simd, SIMD::Byte::Set) { (SIMD.find_any2(rest, needle.uniq_ptr[0], needle.uniq_ptr[1]) || -1).to_i64 }

@[NoInline]
def fill_c(buffer : Pointer(Block), block : Block, blocks : Int32, repeats : Int32) : Int64
  repeats.times { DirectC.c_fill_blocks(buffer.as(UInt8*), pointerof(block).as(UInt8*), blocks) }
  buffer[blocks - 1].high.to_i64!
end

# SIMD.cr has no fill for a 16-byte pattern. This is the plain loop.
@[NoInline]
def fill_crystal(buffer : Pointer(Block), block : Block, blocks : Int32, repeats : Int32) : Int64
  repeats.times do
    i = 0
    while i < blocks
      buffer[i] = block
      i &+= 1
    end
    asm("" :: "r"(buffer) : "memory" : "volatile")
  end
  buffer[blocks - 1].high.to_i64!
end

SAMPLES = 25

# With SWAP=1 SIMD.cr goes first and takes the inputs that the C has without it, in the cases
# whose samples have inputs of their own. In one of the two sets a search for one byte has 3%
# fewer bytes per match. tools/benchmark-versus-C.sh swaps them in every second run.
SWAP = ENV["SWAP"]? == "1" ? 1 : 0

# Repeats both sides until the C takes about 25 us a sample, then alternates.
def compare(name : String, calls : Int32, c : Int32 -> Int64, simd : Int32 -> Int64) : Nil
  # Only on this bench branch: ONLY=REGEX picks cases by name.
  return if (only = ENV["ONLY"]?) && !name.matches?(Regex.new(only))
  raise "#{name}: C and SIMD.cr disagree" unless c.call(1) == simd.call(1)
  repeats = 1
  # The fastest of three, as an interrupted call would look long enough and
  # leave samples too short for the clock.
  while (time = Array.new(3) { elapsed { c.call(repeats) } }.min) < 25_000 && repeats < 1 << 24
    repeats = {repeats * 2, (repeats * 25_000 / {time, 100.0}.max).to_i + 1}.min
  end
  per = repeats.to_f * calls
  if ENV["CYCLES"]?
    SAMPLES.times do
      c_cycles, c_instructions, c_core = counted { c.call(repeats) }
      cycles, instructions, core = counted { simd.call(repeats) }
      next if core.nil? || core != c_core
      puts "#{name}\t#{core}\t#{c_cycles / per}\t#{c_instructions / per}\t#{cycles / per}\t#{instructions / per}"
    end
    return
  end
  direct = [] of Float64
  library = [] of Float64
  SAMPLES.times do
    direct << elapsed { c.call(repeats) }
    library << elapsed { simd.call(repeats) }
  end
  puts "#{name}\t#{direct.sort![SAMPLES // 2] / per}\t#{library.sort![SAMPLES // 2] / per}"
end

# As `compare`, but each sample searches its own piece of `texts` once. The piece is read
# first, so that it comes from the cache. The last one is only for the check.
def compare_new_text(name : String, texts : Array(Bytes), match : UInt8 -> Bool, c : Work -> Int64, simd : Work -> Int64) : Nil
  # Only on this bench branch: ONLY=REGEX picks cases by name.
  return if (only = ENV["ONLY"]?) && !name.matches?(Regex.new(only))
  raise "#{name}: C and SIMD.cr disagree" unless c.call([texts.last]) == simd.call([texts.last])
  sides = {c, simd}
  times = {[] of Float64, [] of Float64}
  SAMPLES.times do |sample|
    counts = {0, 1}.map do |turn|
      side, text = sides[turn ^ SWAP], texts[2 * sample + turn]
      calls = text.count { |byte| match.call(byte) } + 1
      if ENV["CYCLES"]?
        cycles, instructions, core = counted { side.call([text]) }
        {cycles / calls, instructions / calls, core}
      else
        {elapsed { side.call([text]) } / calls, 0.0, nil}
      end
    end
    counts = counts.reverse if SWAP == 1
    if ENV["CYCLES"]?
      next if counts[0][2].nil? || counts[0][2] != counts[1][2]
      puts "#{name}\t#{counts[0][2]}\t#{counts[0][0]}\t#{counts[0][1]}\t#{counts[1][0]}\t#{counts[1][1]}"
    else
      counts.each_with_index { |count, i| times[i] << count[0] }
    end
  end
  return if ENV["CYCLES"]?
  puts "#{name}\t#{times[0].sort![SAMPLES // 2]}\t#{times[1].sort![SAMPLES // 2]}"
end

# As `compare`, but each sample has its own list of inputs, because a CPU learns
# which lengths follow each other in a list that repeats.
def compare_new_lengths(name : String, lists : Array(T), c : T -> Int64, simd : T -> Int64) : Nil forall T
  return if ((only = ENV["ONLY"]?) && !name.matches?(Regex.new(only))) || ENV["CYCLES"]?
  raise "#{name}: C and SIMD.cr disagree" unless c.call(lists.last) == simd.call(lists.last)
  times = {[] of Float64, [] of Float64}
  SAMPLES.times do |sample|
    2.times do |turn|
      side, list = turn ^ SWAP, lists[2 * sample + turn]
      # Reads every input, so that it comes from the cache.
      raise "wrong input" if list.sum { |input| input.is_a?(Bytes) ? input.sum(0_i64) : input[0].sum(0_i64) &+ input[1].sum(0_i64) } < 0
      times[side] << elapsed { {c, simd}[side].call(list) } / list.size
    end
  end
  puts "#{name}\t#{times[0].sort![SAMPLES // 2]}\t#{times[1].sort![SAMPLES // 2]}"
end

def elapsed(&) : Float64
  start = Time.instant
  yield
  (Time.instant - start).total_nanoseconds
end

{% if flag?(:darwin) && flag?(:aarch64) %}
  lib Counters
    fun proc_pid_rusage(pid : Int32, flavor : Int32, buffer : UInt64*) : Int32
  end
{% end %}

# The cycles and instructions the block took, and which kind of core ran it, or
# `nil` if macOS moved it from one to the other. The kernel counts both for
# every process, so this needs no special rights.
def counted(&) : {Float64, Float64, String?}
  {% if flag?(:darwin) && flag?(:aarch64) %}
    # Fields of `struct rusage_info_v6` by position, in 8-byte words.
    before = StaticArray(UInt64, 64).new(0_u64)
    after = before
    Counters.proc_pid_rusage(Process.pid.to_i32, 6, before)
    yield
    Counters.proc_pid_rusage(Process.pid.to_i32, 6, after)
    instructions, cycles, fast_instructions = {31, 32, 40}.map { |field| (after[field] - before[field]).to_f }
    core = fast_instructions == 0 ? "slow" : (fast_instructions > 0.98 * instructions ? "fast" : nil)
    {cycles, instructions, core}
  {% else %}
    raise "CYCLES=1 needs macOS on Apple silicon"
  {% end %}
end

{% if flag?(:x86_64) %}
  # The C uses the widest vectors that SIMD.cr may, so SIMD_DISABLE_FEATURES
  # narrows both sides.
  raise "the C needs SSSE3" unless SIMD::CPU.ssse3?
  tier = SIMD::CPU.avx512_vbmi? ? 4 : SIMD::CPU.avx512? ? 3 : SIMD::CPU.features.avx2? ? 2 : 1
  DirectC.c_rows_tier(tier)
  DirectC.c_search_tier(tier)
{% end %}

# Kept in one place, as the C remembers the set it searched last by address.
SETS = { {1, "<"}, {2, "<&"}, {3, "<>&"}, {4, "<>&\\"}, {6, "{}[]:,"}, {26, ('A'..'Z').join} }.map do |members, bytes|
  {members, SIMD::Byte::Set.new(bytes)}
end

def same(name : String, c : Int64, simd : Int64) : Nil
  raise "#{name}: C and SIMD.cr disagree" unless c == simd
end

# Compares the answers on every short length, as the timed cases take few. It
# goes through the timed loops: a second call of a function elsewhere can stop
# LLVM from inlining it into them.
def check_answers : Nil
  random = Random.new(8)
  (1..40).each do |blocks|
    a = random.random_bytes(blocks * 16)
    (-1...blocks).each do |changed|
      b = a.dup
      b[changed * 16 + random.rand(16)] ^= 1 if changed >= 0
      set = Rows.new(a.to_unsafe, b.to_unsafe, a.size, 1)
      same("first_block of #{blocks}", first_c(set, 1), first_simd(set, 1))
      same("any_change in #{blocks}", changed_c(set, 1), changed_simd(set, 1))
    end
  end
  (1..15).each do |size|
    a = random.random_bytes(size)
    (-1...size).each do |changed|
      b = a.dup
      b[changed] ^= 0x80 if changed >= 0
      pairs = [{a, b}]
      same("first difference in #{size} B", short_first_c(pairs, 1), short_first_simd(pairs, 1))
      same("equality of #{size} B", short_equal_c(pairs, 1), short_equal_simd(pairs, 1))
    end
  end
  sets = SETS.map(&.[1]).to_a
  # Twelve high nibbles, each with its own low nibble, which needs the bitmap.
  # The NEON C with IDEAS=3 cannot hold it.
  sets << SIMD::Byte::Set.new(Bytes.new(12) { |i| (i &* 17 &+ 65).to_u8! }) if {{ flag?(:x86_64) }}
  sets.each do |set|
    members, others = (0_u8..255_u8).to_a.partition { |byte| set.includes?(byte) }
    301.times do |size|
      # No match, or a first match with more after it.
      {-1, 0, size - 1, random.rand(size + 1), random.rand(size + 1)}.each do |match|
        input = Bytes.new(size) do |i|
          i == match || (0 <= match < i && random.rand(4) == 0) ? members.sample(random) : others.sample(random)
        end
        same("set of #{set.size} in #{size} B", set_c([input], set, 1), set_simd([input], set, 1))
        same("find_byte in #{size} B", byte_c([input], members[0], 1), byte_simd([input], members[0], 1))
      end
    end
  end
end

check_answers
random = Random.new(7)

def rows(blocks : Int32, count : Int32, &differs : Int32 -> Int32?) : Rows
  bytes = blocks * 16
  a = Bytes.new(bytes * count) { |i| (i &* 31).to_u8! }
  b = a.dup
  count.times { |y| differs.call(y).try { |block| b[y * bytes + block * 16 + 5] ^= 1 } }
  Rows.new(a.to_unsafe, b.to_unsafe, bytes, count)
end

# Only on this bench branch. `first_mismatch` is slow on Granite Rapids at 256 bytes with
# the 4 rows a pass used below. If the CPU mispredicts the end of each pass, the
# extra time per call falls as the rows grow. If running C in between matters,
# "mixed" differs from "alone". Medians of 41 samples, in ns per call.
# `rows BLOCKS ROWS` only runs one case of `first_mismatch`, for the branch counter.
if ARGV[0]? == "rows" && ARGV.size == 3
  set = rows(ARGV[1].to_i, ARGV[2].to_i) { nil }
  first_simd(set, 40_000_000 // set.count)
  exit
end
if ARGV[0]? == "rows"
  counts = {1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32, 64}
  puts "%-20s%s" % {"rows per pass", counts.map { |count| "%6d" % count }.join}
  {8, 16, 40}.each do |blocks|
    sets = counts.map { |count| rows(blocks, count) { nil } }
    loops = {
      "C first"     => ->(set : Rows, n : Int32) { first_c(set, n) },
      "first alone" => ->(set : Rows, n : Int32) { first_simd(set, n) },
      "first mixed" => ->(set : Rows, n : Int32) { first_simd(set, n) },
      "C equal"     => ->(set : Rows, n : Int32) { changed_c(set, n) },
      "equal alone" => ->(set : Rows, n : Int32) { changed_simd(set, n) },
    }
    loops.each do |name, call|
      cells = sets.map do |set|
        passes = 12_000 // set.count
        call.call(set, passes)
        samples = Array.new(41) do
          first_c(set, passes) if name == "first mixed"
          elapsed { call.call(set, passes) } / (passes * set.count)
        end
        "%6.2f" % samples.sort![20]
      end
      puts "%-20s%s" % {"#{16 * blocks} B #{name}", cells.join}
    end
  end
  exit
end

# Only on this bench branch, with ORDER=1: does it matter for equal inputs with new lengths
# which comparison comes first, what ran before it, or how often a list was read?
if ENV["ORDER"]?
  runs = {
    "first"  => ->(list : Pairs) { short_first_simd(list, 1) },
    "equal"  => ->(list : Pairs) { short_equal_simd(list, 1).to_i64 },
    "memcmp" => ->(list : Pairs) { library_first(list, 1) },
  }
  { {33, 64}, {65, 128} }.each do |(least, most)|
    { {"memcmp", %w(first equal first equal)}, {"memcmp", %w(equal first equal first)},
     {"", %w(first equal first equal)}, {"", %w(equal first equal first)}, {"", %w(memcmp first memcmp first)} }.each do |(before, order)|
      lists = Array.new(2 * SAMPLES) do
        Array.new(1024) do
          a = Bytes.new(least + random.rand(most - least + 1)) { random.rand(256).to_u8! }
          {a, a.dup}
        end
      end
      cells = order.map do |name|
        passes = Array.new(3) { [] of Float64 }
        SAMPLES.times do |sample|
          unless before.empty?
            other = lists[2 * sample]
            raise "wrong input" if other.sum { |(a, b)| a.sum(0_i64) &+ b.sum(0_i64) } < 0
            runs[before].call(other)
          end
          list = lists[2 * sample + 1]
          raise "wrong input" if list.sum { |(a, b)| a.sum(0_i64) &+ b.sum(0_i64) } < 0
          passes.each { |times| times << elapsed { runs[name].call(list) } / list.size }
        end
        "#{name} " + passes.map { |times| "%.2f" % times.sort![SAMPLES // 2] }.join(" ")
      end
      puts "#{least}-#{most} B, before: #{before.empty? ? "nothing" : before} | #{cells.join(" | ")}"
    end
  end
  exit
end

compare_rows = ->(name : String, set : Rows) do
  compare("first_block #{name}", set.count, ->(n : Int32) { first_c(set, n) }, ->(n : Int32) { first_simd(set, n) })
  compare("any_change #{name}", set.count, ->(n : Int32) { changed_c(set, n) }, ->(n : Int32) { changed_simd(set, n) })
end
{1, 2, 3, 4, 6, 8, 10, 12, 16, 17, 18, 20, 24, 28, 31, 33, 36, 40, 80, 200}.each do |blocks|
  compare_rows.call("#{blocks} blocks, equal", rows(blocks, 4) { nil })
end
compare_rows.call("80 blocks, change at 0", rows(80, 4) { 0 })
compare_rows.call("80 blocks, change at 40", rows(80, 4) { 40 })
compare_rows.call("80 blocks, change anywhere", rows(80, 256) { random.rand(80) })
compare_rows.call("200 blocks x 60, 1 in 10 changed", rows(200, 60) { |y| y % 10 == 3 ? random.rand(200) : nil })

# 1,024 pairs, so that the CPU cannot learn random lengths by heart.
compare_pairs = ->(name : String, differ : Bool, size : -> Int32) do
  pairs = Array.new(1024) do
    a = Bytes.new(size.call) { random.rand(256).to_u8! }
    b = a.dup
    b[random.rand(b.size)] ^= 0x20 if differ
    {a, b}
  end
  compare("first difference #{name}", 1024, ->(n : Int32) { short_first_c(pairs, n) }, ->(n : Int32) { short_first_simd(pairs, n) })
  compare("equality #{name}", 1024, ->(n : Int32) { short_equal_c(pairs, n) }, ->(n : Int32) { short_equal_simd(pairs, n) })
end
{1, 2, 3, 4, 8, 12, 15}.each { |size| compare_pairs.call("#{size} B, equal", false, -> { size }) }
compare_pairs.call("1-15 B, equal", false, -> { 1 + random.rand(15) })
compare_pairs.call("1-15 B, one byte off", true, -> { 1 + random.rand(15) })

# The same, with pairs of its own in every sample.
compare_new_pairs = ->(name : String, differ : Bool, most : Int32) do
  lists = Array.new(2 * SAMPLES + 1) do
    Array.new(1024) do
      a = Bytes.new(1 + random.rand(most)) { random.rand(256).to_u8! }
      b = a.dup
      b[random.rand(b.size)] ^= 0x20 if differ
      {a, b}
    end
  end
  compare_new_lengths("first difference #{name}", lists, ->(pairs : Pairs) { short_first_c(pairs, 1) }, ->(pairs : Pairs) { short_first_simd(pairs, 1) })
  compare_new_lengths("equality #{name}", lists, ->(pairs : Pairs) { short_equal_c(pairs, 1).to_i64 }, ->(pairs : Pairs) { short_equal_simd(pairs, 1).to_i64 })
end
compare_new_pairs.call("1-3 B, equal, new lengths", false, 3)
compare_new_pairs.call("1-15 B, equal, new lengths", false, 15)
compare_new_pairs.call("1-15 B, one byte off, new lengths", true, 15)

# One byte off, against C that compares words, or against memcmp when only equality counts. The
# byte is anywhere, or more often near the start.
{ {16, 32}, {33, 64}, {33, 128}, {129, 512} }.each do |(least, most)|
  {false, true}.each do |early|
    lists = Array.new(2 * SAMPLES + 1) do
      Array.new(1024) do
        a = Bytes.new(least + random.rand(most - least + 1)) { random.rand(256).to_u8! }
        b = a.dup
        b[random.rand(early ? random.rand(b.size) + 1 : b.size)] ^= 0x20
        {a, b}
      end
    end
    pairs = lists.last
    name = "#{least}-#{most} B, one #{early ? "early " : ""}byte off"
    compare("first difference #{name}", 1024, ->(n : Int32) { words_first(pairs, n) }, ->(n : Int32) { short_first_simd(pairs, n) })
    compare_new_lengths("first difference #{name}, new lengths", lists, ->(list : Pairs) { words_first(list, 1) }, ->(list : Pairs) { short_first_simd(list, 1) })
    next if early
    compare("equality #{name}", 1024, ->(n : Int32) { library_equal(pairs, n) }, ->(n : Int32) { short_equal_simd(pairs, n).to_i64 })
    compare_new_lengths("equality #{name}, new lengths", lists, ->(list : Pairs) { library_equal(list, 1) }, ->(list : Pairs) { short_equal_simd(list, 1).to_i64 })
  end
end

# Longer equal inputs of mixed lengths against memcmp, in one order that repeats and with
# pairs of their own in every sample.
{ {16, 32}, {16, 64}, {33, 64}, {33, 128}, {129, 512} }.each do |(least, most)|
  lists = Array.new(2 * SAMPLES + 1) do
    Array.new(1024) do
      a = Bytes.new(least + random.rand(most - least + 1)) { random.rand(256).to_u8! }
      {a, a.dup}
    end
  end
  pairs = lists.last
  name = "#{least}-#{most} B, equal"
  compare("first difference #{name}", 1024, ->(n : Int32) { library_first(pairs, n) }, ->(n : Int32) { short_first_simd(pairs, n) })
  compare("equality #{name}", 1024, ->(n : Int32) { library_equal(pairs, n) }, ->(n : Int32) { short_equal_simd(pairs, n).to_i64 })
  compare_new_lengths("first difference #{name}, new lengths", lists, ->(list : Pairs) { library_first(list, 1) }, ->(list : Pairs) { short_first_simd(list, 1) })
  compare_new_lengths("equality #{name}, new lengths", lists, ->(list : Pairs) { library_equal(list, 1) }, ->(list : Pairs) { short_equal_simd(list, 1).to_i64 })
end

{1, 4, 10, 80, 200, 2000}.each do |blocks|
  buffer = Pointer(Block).malloc(blocks)
  block = Block.new(0x20_u64, 0x0102030405060708_u64)
  compare("fill #{blocks} blocks #{PLAIN_LOOP}", 1,
    ->(n : Int32) { fill_c(buffer, block, blocks, n) }, ->(n : Int32) { fill_crystal(buffer, block, blocks, n) })
end

# Words of 1 to 9 letters with the punctuation of source code between them.
text = String.build do |io|
  while io.bytesize < 16_384
    (1 + random.rand(9)).times { io << ('a'.ord + random.rand(26)).unsafe_chr }
    io << (random.rand(5) == 0 ? "\n{}[]:,<>&\"'\\ABC"[random.rand(16)] : ' ')
  end
end.to_slice
# Text that is searched once, in a piece of its own for every sample. When a text comes
# again the CPU learns where its matches are, after a few passes even in 1 MiB, and no
# program that reads new text gets those times.
NEW_TEXT_SIZE = 256 * 1024
new_random = Random.new(7)
new_text = Array.new(2 * SAMPLES + 1) do
  String.build do |io|
    while io.bytesize < NEW_TEXT_SIZE
      (1 + new_random.rand(9)).times { io << ('a'.ord + new_random.rand(26)).unsafe_chr }
      io << (new_random.rand(5) == 0 ? "\n{}[]:,<>&\"'\\ABC"[new_random.rand(16)] : ' ')
    end
  end.to_slice[0, NEW_TEXT_SIZE]
end
plain = Bytes.new(16_384) { |i| (byte = text[i]) >= 97 && byte <= 122 ? byte : 101_u8 }
lengths = Array.new(256) { 1 + random.rand(31) }
sizes = {4, 8, 12, 15, 16, 24, 32, 48, 64, 65, 80, 96, 127, 128, 136, 144, 159, 160, 192, 224, 255, 256, 300, 400, 511, 700, 1024, 1100, 1500, 2048, 8192}
short = ->(from : Bytes) do
  start = 0
  lengths.map { |size| start += size; from[start - size, size] }
end

compare_byte = ->(name : String, work : Work, calls : Int32) do
  needle = ','.ord.to_u8
  compare("find_byte #{name}", calls, ->(n : Int32) { byte_c(work, needle, n) }, ->(n : Int32) { byte_simd(work, needle, n) })
  {% if flag?(:x86_64) %}
    compare("memchr #{name}", calls, ->(n : Int32) { memchr(work, needle, n) }, ->(n : Int32) { byte_simd(work, needle, n) })
  {% end %}
end
sizes.each { |size| compare_byte.call("#{size} B, no match", [plain[100, size]], 1) }
# Only on this bench branch: lengths in random order around the limits for AVX-512.
mixed = ->(low : Int32, high : Int32) { Array.new(256) { plain[100, random.rand(low..high)] } }
near_64, near_256 = mixed.call(64, 127), mixed.call(256, 511)
new_lengths = [{1, 31}, {16, 96}, {64, 127}, {129, 255}, {200, 400}, {256, 511}, {512, 1023}].map do |low, high|
  {"#{low}-#{high} B, new lengths", Array.new(2 * SAMPLES + 1) { Array.new(2048) { plain[100, random.rand(low..high)] } }}
end
near_16 = mixed.call(16, 96)
short_pieces = Array.new(4096) { |i| text[i * 71 % (text.size - 64), random.rand(16..64)] }
compare_byte.call("64-127 B, no match", near_64, 256)
compare_byte.call("256-511 B, no match", near_256, 256)
compare_byte.call("129-255 B, no match", mixed.call(129, 255), 256)
new_lengths.each do |name, lists|
  compare_new_lengths("find_byte #{name}", lists, ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
end
# Long searches of new lengths. With one length the CPU can learn when the wide loop ends.
{ {1024, 2047}, {2048, 4095}, {4096, 8191} }.each do |low, high|
  lists = Array.new(2 * SAMPLES + 1) { Array.new(512) { plain[100, random.rand(low..high)] } }
  compare_new_lengths("find_byte #{low}-#{high} B, new lengths", lists, ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
end
# An input with one match, at a random place or last. All are parts of one buffer, which has a
# single match in it, so that they stay in the first cache. With memory of their own the
# first read of each took most of the time.
buffers = Hash(UInt8, Bytes).new do |hash, member|
  hash[member] = Bytes.new(2048, 'e'.ord.to_u8).tap { |buffer| buffer[1024] = member }
end
around = ->(member : UInt8, size : Int32, last : Bool) do
  buffers[member][1024 - (last ? size - 1 : random.rand(size)), size]
end
# Every search returns a position.
{ {64, 128, true}, {129, 256, true}, {64, 128, false}, {129, 256, false} }.each do |low, high, last|
  lists = Array.new(2 * SAMPLES + 1) do
    Array.new(1024) { around.call(','.ord.to_u8, random.rand(low..high), last) }
  end
  compare_new_lengths("find_byte #{low}-#{high} B, #{last ? "last byte" : "a byte anywhere"}, new lengths", lists, ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
end
compare_byte.call("1-31 B, no match", short.call(plain), 256)
compare_byte.call("16-96 B, no match", mixed.call(16, 96), 256)
pieces = Array.new(4096) { |i| text[i * 71 % (text.size - 64), random.rand(32..64)] }
compare_byte.call("32-64 B text, per input", pieces, 4096)
compare_byte.call("8 KiB text, per match", [text[0, 8192]], text[0, 8192].count(','.ord.to_u8) + 1)
chain = text[0, 8192]
nexts = chain.each_with_index.select { |(byte, _)| byte == ','.ord }.map { |(_, i)| i + 1 }.to_a
compare("find_byte 8 KiB text chained, per match", nexts.size + 1,
  ->(n : Int32) { chained_c(chain, nexts.to_unsafe, ','.ord.to_u8, n) }, ->(n : Int32) { chained_simd(chain, nexts.to_unsafe, ','.ord.to_u8, n) })
compare("find_byte 8 KiB text replayed, per match", nexts.size + 1,
  ->(n : Int32) { replayed_c(chain, nexts.to_unsafe, ','.ord.to_u8, n) }, ->(n : Int32) { replayed_simd(chain, nexts.to_unsafe, ','.ord.to_u8, n) })
compare("find_byte 8 KiB text, nil tested, per match", text[0, 8192].count(','.ord.to_u8) + 1,
  ->(n : Int32) { byte_c([text[0, 8192]], ','.ord.to_u8, n) }, ->(n : Int32) { byte_simd_nil([text[0, 8192]], ','.ord.to_u8, n) })
compare_new_text("find_byte new text, nil tested, per match", new_text, ->(byte : UInt8) { byte == ','.ord.to_u8 },
  ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd_nil(work, ','.ord.to_u8, 1) })
compare_new_text("find_byte new text, per match", new_text, ->(byte : UInt8) { byte == ','.ord.to_u8 },
  ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
{% if flag?(:x86_64) %}
  compare_new_text("memchr new text, per match", new_text, ->(byte : UInt8) { byte == ','.ord.to_u8 },
    ->(work : Work) { memchr(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
{% end %}

# Inputs from the first cache to the last.
long = Bytes.new((1 << 20) + 100, 'e'.ord.to_u8)
{16_384, 32_768, 65_536, 262_144, 1 << 20}.each { |size| compare_byte.call("#{size} B, no match", [long[100, size]], 1) }

# Matches a random distance apart, each sample with its own. Shows which part of the search a distance pays for.
{ {1, 64}, {65, 256}, {257, 512}, {513, 1024}, {1025, 2048}, {2049, 4096} }.each do |low, high|
  apart = Array.new(2 * SAMPLES + 1) do
    Bytes.new(NEW_TEXT_SIZE // 2, 'e'.ord.to_u8).tap do |bytes|
      at = -1
      while (at += random.rand(low..high)) < bytes.size
        bytes[at] = ','.ord.to_u8
      end
    end
  end
  compare_new_text("find_byte matches #{low}-#{high} B apart, per match", apart, ->(byte : UInt8) { byte == ','.ord.to_u8 },
    ->(work : Work) { byte_c(work, ','.ord.to_u8, 1) }, ->(work : Work) { byte_simd(work, ','.ord.to_u8, 1) })
  next if high < 512
  ampersands = apart.map { |bytes| bytes.map { |byte| byte == 0x2c_u8 ? 0x26_u8 : byte } }
  compare_new_text("find_any2 matches #{low}-#{high} B apart, per match", ampersands, ->(byte : UInt8) { byte == 0x26_u8 },
    ->(work : Work) { set_c(work, SETS[1][1], 1) }, ->(work : Work) { any2_simd(work, SETS[1][1], 1) })
  compare_new_text("set of 3, matches #{low}-#{high} B apart, per match", ampersands, ->(byte : UInt8) { byte == 0x26_u8 },
    ->(work : Work) { set_c(work, SETS[2][1], 1) }, ->(work : Work) { set_simd(work, SETS[2][1], 1) })
  capitals = apart.map { |bytes| bytes.map { |byte| byte == 0x2c_u8 ? 0x41_u8 : byte } }
  compare_new_text("set of 26, matches #{low}-#{high} B apart, per match", capitals, ->(byte : UInt8) { byte == 0x41_u8 },
    ->(work : Work) { set_c(work, SETS[5][1], 1) }, ->(work : Work) { set_simd(work, SETS[5][1], 1) })
end
{32_768, 262_144}.each do |size|
  compare("find_any2 #{size} B, no match", 1, ->(n : Int32) { set_c([long[100, size]], SETS[1][1], n) }, ->(n : Int32) { any2_simd([long[100, size]], SETS[1][1], n) })
  compare("set of 3, #{size} B, no match", 1, ->(n : Int32) { set_c([long[100, size]], SETS[2][1], n) }, ->(n : Int32) { set_simd([long[100, size]], SETS[2][1], n) })
end

# `find_any2` itself, against the C for a set.
pair = SETS[1][1]
{1, 3, 5, 8, 12, 16, 24, 32, 48, 64, 65, 96, 128, 136, 160, 192, 256, 300, 400, 511, 700, 1024, 2048, 8192}.each do |size|
  work = [plain[100, size]]
  compare("find_any2 #{size} B, no match", 1, ->(n : Int32) { set_c(work, pair, n) }, ->(n : Int32) { any2_simd(work, pair, n) })
end
any2_lists = ->(name : String, lists : Array(Work)) do
  compare_new_lengths("find_any2 #{name}, new lengths", lists, ->(work : Work) { set_c(work, pair, 1) }, ->(work : Work) { any2_simd(work, pair, 1) })
end
{ {1, 7}, {1, 31}, {16, 96}, {64, 127}, {129, 255}, {200, 400}, {256, 511}, {512, 1023} }.each do |low, high|
  any2_lists.call("#{low}-#{high} B", Array.new(2 * SAMPLES + 1) { Array.new(2048) { plain[100, random.rand(low..high)] } })
end
{ {1, 64, true}, {1, 64, false}, {64, 128, false}, {129, 256, true}, {129, 256, false} }.each do |low, high, last|
  any2_lists.call("#{low}-#{high} B, #{last ? "last byte" : "a byte anywhere"}", Array.new(2 * SAMPLES + 1) do
    Array.new(1024) { around.call(pair.uniq_ptr[1], random.rand(low..high), last) }
  end)
end
any2_lists.call("16-64 B text", Array.new(2 * SAMPLES + 1) { |i| Array.new(1024) { new_text[i][random.rand(NEW_TEXT_SIZE - 64), random.rand(16..64)] } })
compare("find_any2 8 KiB text, per match", text[0, 8192].count { |byte| pair.includes?(byte) } + 1,
  ->(n : Int32) { set_c([text[0, 8192]], pair, n) }, ->(n : Int32) { any2_simd([text[0, 8192]], pair, n) })
compare_new_text("find_any2 new text, per match", new_text, ->(byte : UInt8) { pair.includes?(byte) },
  ->(work : Work) { set_c(work, pair, 1) }, ->(work : Work) { any2_simd(work, pair, 1) })

SETS.each do |members, set|
  compare_set = ->(name : String, work : Work, calls : Int32) do
    compare("set of #{members}, #{name}", calls, ->(n : Int32) { set_c(work, set, n) }, ->(n : Int32) { set_simd(work, set, n) })
  end
  sizes.each { |size| compare_set.call("#{size} B, no match", [plain[100, size]], 1) }
  compare_set.call("64-127 B, no match", near_64, 256)
  compare_set.call("256-511 B, no match", near_256, 256)
  compare_set.call("1-31 B, no match", short.call(plain), 256)
  compare_set.call("16-96 B, no match", near_16, 256)
  compare_set.call("16-64 B text, per input", short_pieces, 4096)
  # The only member is the last byte, so that every search returns a position.
  ends = Array.new(2 * SAMPLES + 1) do
    Array.new(1024) { around.call(set.uniq_ptr[0], random.rand(64..128), true) }
  end
  compare_new_lengths("set of #{members}, 64-128 B, last byte, new lengths", ends, ->(work : Work) { set_c(work, set, 1) }, ->(work : Work) { set_simd(work, set, 1) })
  { {129, 256, true}, {129, 256, false} }.each do |low, high, last|
    lists = Array.new(2 * SAMPLES + 1) do
      Array.new(1024) { around.call(set.uniq_ptr[0], random.rand(low..high), last) }
    end
    compare_new_lengths("set of #{members}, #{low}-#{high} B, #{last ? "last byte" : "a byte anywhere"}, new lengths", lists, ->(work : Work) { set_c(work, set, 1) }, ->(work : Work) { set_simd(work, set, 1) })
  end
  # Short pieces of text, with and without members, that no other sample has.
  fresh = Array.new(2 * SAMPLES + 1) do |i|
    Array.new(2048) { new_text[i][random.rand(NEW_TEXT_SIZE - 32), random.rand(1..31)] }
  end
  compare_new_lengths("set of #{members}, 1-31 B text, new pieces", fresh, ->(work : Work) { set_c(work, set, 1) }, ->(work : Work) { set_simd(work, set, 1) })
  new_lengths.each do |name, lists|
    compare_new_lengths("set of #{members}, #{name}", lists, ->(work : Work) { set_c(work, set, 1) }, ->(work : Work) { set_simd(work, set, 1) })
  end
  compare_set.call("1-31 B text, per input", short.call(text), 256)
  compare_set.call("8 KiB text, per match", [text[0, 8192]], text[0, 8192].count { |byte| set.includes?(byte) } + 1)
  compare_new_text("set of #{members}, new text, per match", new_text, ->(byte : UInt8) { set.includes?(byte) },
    ->(work : Work) { set_c(work, set, 1) }, ->(work : Work) { set_simd(work, set, 1) })
end
