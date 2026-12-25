require "./spec-helper"

# A Windows checkout may convert line endings to CRLF; `$` in a multiline
# regex does not match before "\r", so the docs are read with LF endings.
private def repo_file(path : String) : String
  File.read(File.join(__DIR__, "..", path)).gsub("\r\n", "\n")
end

# The source version and the Git revision used for installation are independent.
describe SIMD::VERSION do
  it "uses the same spelling for the shard and its source entrypoint" do
    repo_file("shard.yml").lines.should contain("name: SIMD")
    # Compare actual directory entries even on case-insensitive volumes.
    entries = Dir.children(File.join(__DIR__, "..", "src"))
    entries.should contain("SIMD.cr")
    entries.should contain("SIMD")
  end

  it "matches the shard manifest" do
    repo_file("shard.yml").lines.should contain("version: #{SIMD::VERSION}")
  end

  it "matches the source version in the README" do
    repo_file("README.md").should contain(%(`SIMD::VERSION = "#{SIMD::VERSION}"`))
  end

  it "shows the README dependency on a checkout, then on this repository's main branch" do
    installation = repo_file("README.md").partition("## Installation & Granular Imports")[2]
    snippets = installation.split("```yaml\n")[1, 2].map(&.partition("\n```")[0])
    checkout = <<-YAML
      dependencies:
        SIMD:
          path: /path/to/SIMD.cr
      YAML
    github = <<-YAML
      dependencies:
        SIMD:
          github: Shaardvarked/SIMD.cr
          branch: main
      YAML
    # Crystal preserves the spec file's line endings in the heredocs.
    snippets.should eq([checkout, github].map(&.gsub("\r\n", "\n")))
  end

  it "matches docs/API.md's header and SIMD::VERSION row" do
    api = repo_file("docs/API.md")
    api.should contain(%((`SIMD::VERSION = "#{SIMD::VERSION}"`)))
    api.should match(/^\| `SIMD::VERSION` +\| `"#{Regex.escape(SIMD::VERSION)}"` +\|/m)
  end
end
