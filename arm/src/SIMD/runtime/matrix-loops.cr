# :nodoc:
module SIMD::Loops
  # Matrix dimensions may reach Int32::MAX. Advance to the actual end of
  # each block so even the final increment fits. For nonnegative bounds
  # and a positive step, every yielded pair satisfies first < stop <= limit.
  # The active count `stop &- first` is then exact and at most step.
  @[AlwaysInline]
  def self.each_matrix_block(first : Int32, limit : Int32, step : Int32, &) : Nil
    while first < limit
      stop = first + ::Math.min(step, limit - first)
      yield first, stop
      first = stop
    end
  end

  # Yield whole four-row groups and return the first remaining row.
  @[AlwaysInline]
  def self.each_four_rows(row : Int32, limit : Int32, &) : Int32
    while limit - row >= 4
      yield row
      row += 4
    end
    row
  end
end
