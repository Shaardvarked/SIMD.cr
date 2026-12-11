# Does Crystal keep @[NoInline] on a method with a keyword or default argument?
module P
  @[NoInline]
  def self.kw(x : Int32, *, k : Int32 = 1) : Int32
    x &+ k
  end

  @[NoInline]
  def self.dflt(x : Int32, k : Int32 = 1) : Int32
    x &+ k
  end

  @[NoInline]
  def self.pos(x : Int32, k : Int32) : Int32
    x &+ k
  end
end

v = ARGV.size
puts P.kw(v)
puts P.kw(v, k: v)
puts P.dflt(v)
puts P.pos(v, v)
