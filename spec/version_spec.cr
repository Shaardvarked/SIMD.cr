require "./spec_helper"

# A Windows checkout may convert line endings to CRLF; `$` in a multiline
# regex does not match before "\r", so the docs are read with LF endings.
private def repo_file(path : String) : String
  File.read(File.join(__DIR__, "..", path)).gsub("\r\n", "\n")
end

# Every place that states the current release must move with SIMD::VERSION, so
# a release cannot ship with stale docs. Historical mentions (e.g. "the v0.2.0
# private_kernels default") are deliberately not checked.
describe SIMD::VERSION do
  it "matches the published shard version" do
    repo_file("shard.yml").lines.should contain("version: #{SIMD::VERSION}")
  end

  it "matches the README's current-release line and install snippet" do
    readme = repo_file("README.md")
    readme.should contain("Current release: **v#{SIMD::VERSION}**")
    # The dependency snippet pins the current minor series (`~> 0.2.0` allows 0.2.x).
    major, minor = SIMD::VERSION.split('.')
    readme.should match(/^\s+version: ~> #{major}\.#{minor}\.\d+$/m)
  end

  it "matches docs/API.md's header and SIMD::VERSION row" do
    api = repo_file("docs/API.md")
    api.should contain(%((`SIMD::VERSION = "#{SIMD::VERSION}"`)))
    api.should match(/^\| `SIMD::VERSION` +\| `"#{Regex.escape(SIMD::VERSION)}"` +\|/m)
  end
end
