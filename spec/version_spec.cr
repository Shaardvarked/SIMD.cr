require "./spec_helper"

describe SIMD::VERSION do
  it "matches the published shard version" do
    File.read(File.join(__DIR__, "..", "shard.yml")).lines.should contain("version: #{SIMD::VERSION}")
  end
end
