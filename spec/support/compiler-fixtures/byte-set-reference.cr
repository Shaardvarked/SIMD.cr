# Independent development oracle: build a 256-entry set by enumeration, rather
# than copying saturation/compare assembly or the compiler's scalar projection.
module Test::Ownership::Reference
  def self.select(dst : Bytes, input : Bytes, low_a : UInt8, high_a : UInt8, low_b : UInt8, high_b : UInt8, yes : Bytes, no : Bytes, exclude : Bool) : Int32?
    accepted = Array(Bool).new(256, false)
    (low_a.to_i..high_a.to_i).each { |i| accepted[i] = true }
    (low_b.to_i..high_b.to_i).each { |i| accepted[i] = !exclude }
    first = nil.as(Int32?)
    input.each_with_index do |value, i|
      hit = accepted[value]
      first ||= i if hit
      dst[i] = hit ? yes[i] : no[i]
    end
    first
  end
end
