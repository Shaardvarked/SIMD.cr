# Round 15 re-check (X15.4): what a dispatcher's macro can see of the target.
# Cross-compile with --emit llvm-ir for x86_64-unknown-linux-gnu,
# x86_64-pc-windows-msvc and x86_64-unknown-freebsd, and read the two strings.
{% if flag?(:freebsd) %}
  OS = "os=freebsd"
{% elsif flag?(:win32) %}
  OS = "os=win32"
{% elsif flag?(:linux) %}
  OS = "os=linux"
{% elsif flag?(:darwin) %}
  OS = "os=darwin"
{% else %}
  OS = "os=other"
{% end %}
{% begin %}
  LLVM_SEEN = "llvm={{ Crystal::LLVM_VERSION.id }}"
{% end %}
puts OS, LLVM_SEEN
