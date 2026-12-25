require "json"
require "./spec-helper"

describe "String zero-copy byte-scanner overloads" do
  samples = [
    "",
    "a",
    "hello, world!",
    "   \t\r\n  SELECT id, name FROM items WHERE price >= 42;  ",
    ("abcdefghijklmnopqrstuvwxyz0123456789_-:,; \t\n" * 6),
    "caf\u00e9",
    "\u00e9clair",
    "ascii prefix before \u{1F680} rocket and \u65E5\u672C\u8A9E text",
    ("a" * 31) + "\u00ff" + ("b" * 33),
    ("x" * 64) + "\r\n\t0123456789" + "\u2603" + ("Z" * 70),
  ]

  backends = [SIMD::Backend::Auto] + explicit_backends

  it "matches Bytes results for find_byte, count_byte, and first_non_ascii" do
    needles = ['a'.ord.to_u8, '9'.ord.to_u8, ','.ord.to_u8, '\n'.ord.to_u8, 0xc3_u8, 0xff_u8]
    samples.each do |str|
      bytes = str.to_slice
      backends.each do |backend|
        SIMD.first_non_ascii(str, backend: backend).should eq(SIMD.first_non_ascii(bytes, backend: backend))
        needles.each do |needle|
          SIMD.find_byte(str, needle, backend: backend).should eq(SIMD.find_byte(bytes, needle, backend: backend))
          SIMD.count_byte(str, needle, backend: backend).should eq(SIMD.count_byte(bytes, needle, backend: backend))
        end
      end
    end
  end

  it "matches Bytes results for find_any2 and find_any3" do
    pairs = [
      {','.ord.to_u8, ';'.ord.to_u8},
      {'\r'.ord.to_u8, '\n'.ord.to_u8},
      {'0'.ord.to_u8, '9'.ord.to_u8},
      {0xc3_u8, 0xf0_u8},
      {0x00_u8, 0x01_u8},
    ]
    triples = [
      {' '.ord.to_u8, '\t'.ord.to_u8, '\n'.ord.to_u8},
      {','.ord.to_u8, ':'.ord.to_u8, ';'.ord.to_u8},
      {'A'.ord.to_u8, 'Z'.ord.to_u8, 0xe6_u8},
      {0x00_u8, 0x01_u8, 0x02_u8},
    ]

    samples.each do |str|
      bytes = str.to_slice
      backends.each do |backend|
        pairs.each do |first, second|
          SIMD.find_any2(str, first, second, backend: backend).should eq(
            SIMD.find_any2(bytes, first, second, backend: backend)
          )
        end
        triples.each do |first, second, third|
          SIMD.find_any3(str, first, second, third, backend: backend).should eq(
            SIMD.find_any3(bytes, first, second, third, backend: backend)
          )
        end
      end
    end
  end

  it "matches Bytes results for find_byte_range and count_byte_range" do
    ranges = [
      {'0'.ord.to_u8, '9'.ord.to_u8},
      {'A'.ord.to_u8, 'Z'.ord.to_u8},
      {'a'.ord.to_u8, 'z'.ord.to_u8},
      {0x80_u8, 0xff_u8},
      {0x00_u8, 0xff_u8},
      {','.ord.to_u8, ','.ord.to_u8},
    ]

    samples.each do |str|
      bytes = str.to_slice
      backends.each do |backend|
        ranges.each do |low, high|
          SIMD.find_byte_range(str, low, high, backend: backend).should eq(
            SIMD.find_byte_range(bytes, low, high, backend: backend)
          )
          SIMD.count_byte_range(str, low, high, backend: backend).should eq(
            SIMD.count_byte_range(bytes, low, high, backend: backend)
          )
        end
      end
    end

    expect_raises(ArgumentError, /invalid byte range/) do
      SIMD.find_byte_range("abc", 'z'.ord.to_u8, 'a'.ord.to_u8)
    end
    expect_raises(ArgumentError, /invalid byte range/) do
      SIMD.count_byte_range("abc", 'z'.ord.to_u8, 'a'.ord.to_u8)
    end
  end

  it "matches Bytes results for find_byte_class and count_byte_class" do
    classes = SIMD::Byte::Class.values

    # Include a long string (>= 4096 bytes) to exercise the AVX2 POPCNT path too.
    long_sample = ("token_1234 ABCD \t\n caf\u00e9 " * 200)
    (samples + [long_sample]).each do |str|
      bytes = str.to_slice
      backends.each do |backend|
        classes.each do |byte_class|
          SIMD.find_byte_class(str, byte_class, backend: backend).should eq(
            SIMD.find_byte_class(bytes, byte_class, backend: backend)
          )
          SIMD.count_byte_class(str, byte_class, backend: backend).should eq(
            SIMD.count_byte_class(bytes, byte_class, backend: backend)
          )
        end
      end
    end
  end

  it "returns the last differing UTF-8 byte offset within a string" do
    ([SIMD::Backend::Auto] + explicit_backends).each do |backend|
      SIMD.last_mismatch("xéy", "xèy", backend: backend).should eq(2)
      SIMD.last_mismatch("α\0x!🌊", "β\0x?🌊", backend: backend).should eq(4)
      SIMD.last_mismatch("α\0x", "α\0x", backend: backend).should be_nil
      SIMD.last_mismatch("", "", backend: backend).should be_nil
    end
  end

  if ENV["SIMD_SKIP_COMPILE_PROBES"]?.to_s.empty?
    it "documents raw UTF-8 byte semantics on all 18 String overloads across 15 SIMD methods" do
      repo_root = File.expand_path("..", __DIR__)
      out_io = IO::Memory.new
      err_io = IO::Memory.new
      status = Process.run("crystal", ["docs", "--format=json", "src/SIMD.cr", "src/SIMD/compiler.cr"], chdir: repo_root, output: out_io, error: err_io)
      status.success?.should be_true, err_io.to_s

      docs = JSON.parse(out_io.to_s)
      simd_doc = docs["program"]["types"].as_a.find { |t| t["full_name"]?.try(&.as_s?) == "SIMD" }.not_nil!

      string_overloads = (simd_doc["class_methods"]?.try(&.as_a) || [] of JSON::Any).select do |m|
        (m["args"]?.try(&.as_a) || [] of JSON::Any).any? { |a| a["restriction"]?.try(&.as_s?) == "String" }
      end

      string_overloads.size.should eq(18)

      expected_methods = Set{
        "find_byte",
        "count_byte",
        "first_non_ascii",
        "find_any2",
        "find_any3",
        "first_mismatch",
        "last_mismatch",
        "equal_bytes?",
        "find_byte_range",
        "count_byte_range",
        "find_byte_class",
        "count_byte_class",
        "find_any_of",
        "crc32c",
        "valid_utf8?",
      }
      documented_methods = string_overloads.map(&.["name"].as_s).to_set
      documented_methods.should eq(expected_methods)

      string_overloads.each do |m|
        name = m["name"].as_s
        doc = m["doc"]?.try(&.as_s?) || ""
        doc.empty?.should be_false, "missing doc comment on String overload SIMD.#{name}"
        doc.should contain("UTF-8"), "missing UTF-8 mention on String overload SIMD.#{name}"
        doc.downcase.should contain("byte"), "missing byte mention on String overload SIMD.#{name}"

        args = m["args"]?.try(&.as_a) || [] of JSON::Any
        if name == "find_any_of" && args.any? { |a| a["name"]?.try(&.as_s?) == "needles" && a["restriction"]?.try(&.as_s?) == "String" }
          doc.should contain("independently"), "find_any_of needles : String overload must document independent byte matching"
        end
      end
    end
  end
end
