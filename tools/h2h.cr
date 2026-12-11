# Head-to-head: the same timing loop built against SIMD.cr (default) or
# spider-gazelle/simd (-Dsg). Both shards are `simd`, so one binary each.
require "simd"

module H
  {% if flag?(:sg) %}
    @@i : SIMD::Base = SIMD.instance
    def self.name; "sg:#{@@i.class}"; end
    def self.add(d, a, b); @@i.add(d, a, b); end
    def self.mul(d, a, b); @@i.mul(d, a, b); end
    def self.dot(a : Slice(Float32), b); @@i.dot(a, b); end
    def self.dot(a : Slice(Float64), b); @@i.dot(a, b); end
  {% else %}
    def self.name; "ours"; end
    def self.add(d, a, b); SIMD.add(d, a, b); end
    def self.mul(d, a, b); SIMD.mul(d, a, b); end
    def self.dot(a : Slice(Float32), b); SIMD.dot_f32(a, b); end
    def self.dot(a : Slice(Float64), b); SIMD.dot_f64(a, b); end
  {% end %}
end

LENS = (ENV["LENS"]? || "16,64,256,1024,4096,16384,65536").split(',').map(&.to_i)
BATCHES = 9
BUDGET  = (ENV["BUDGET"]? || "4000000").to_i # elements per batch

def median(xs : Array(Float64)) : Float64
  s = xs.sort
  s[s.size // 2]
end

def time_op(n : Int32, &blk : -> _) : Float64
  reps = Math.max(BUDGET // n, 16)
  blk.call # warm
  samples = Array(Float64).new(BATCHES) do
    t0 = Time.instant
    reps.times { blk.call }
    (Time.instant - t0).total_nanoseconds / reps
  end
  median(samples)
end

def check(op : String, n : Int32, ok : Bool)
  abort "MISMATCH #{H.name} #{op} n=#{n}" unless ok
end

class Sink
  class_property v = 0.0
end

def run_float(tag : String, n : Int32, a : Slice(T), b : Slice(T)) forall T
  d = Slice(T).new(n)
  H.add(d, a, b); check("add_#{tag}", n, (0...n).all? { |i| d[i] == a[i] + b[i] })
  H.mul(d, a, b); check("mul_#{tag}", n, (0...n).all? { |i| d[i] == a[i] * b[i] })
  ref = 0.0
  n.times { |i| ref += a[i].to_f64 * b[i].to_f64 }
  got = H.dot(a, b).to_f64
  check("dot_#{tag}", n, (got - ref).abs <= 1e-3 * Math.max(1.0, ref.abs))
  puts "add_#{tag} #{n} #{time_op(n) { H.add(d, a, b) }.round(2)}"
  puts "mul_#{tag} #{n} #{time_op(n) { H.mul(d, a, b) }.round(2)}"
  puts "dot_#{tag} #{n} #{time_op(n) { Sink.v += H.dot(a, b) }.round(2)}"
end

def run_int(tag : String, n : Int32, a : Slice(T), b : Slice(T)) forall T
  d = Slice(T).new(n)
  H.add(d, a, b); check("add_#{tag}", n, (0...n).all? { |i| d[i] == a[i] &+ b[i] })
  puts "add_#{tag} #{n} #{time_op(n) { H.add(d, a, b) }.round(2)}"
end

STDERR.puts H.name
LENS.each do |n|
  run_float("f32", n, Slice(Float32).new(n) { |i| ((i * 7 % 13) - 6).to_f32 * 0.25_f32 }, Slice(Float32).new(n) { |i| ((i * 5 % 11) - 5).to_f32 * 0.5_f32 })
  run_float("f64", n, Slice(Float64).new(n) { |i| ((i * 7 % 13) - 6).to_f64 * 0.25 }, Slice(Float64).new(n) { |i| ((i * 5 % 11) - 5).to_f64 * 0.5 })
  run_int("u8", n, Slice(UInt8).new(n) { |i| (i * 37 + 11).to_u8! }, Slice(UInt8).new(n) { |i| (i * 91 + 200).to_u8! })
  run_int("u16", n, Slice(UInt16).new(n) { |i| (i * 37 + 11).to_u16! }, Slice(UInt16).new(n) { |i| (i * 91 + 200).to_u16! })
  run_int("u32", n, Slice(UInt32).new(n) { |i| (i * 37 + 11).to_u32! }, Slice(UInt32).new(n) { |i| (i * 91 + 200).to_u32! })
end
STDERR.puts Sink.v
