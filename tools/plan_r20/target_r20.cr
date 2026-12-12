# Round 16 re-check (X16.1): what a dispatcher's macro can see of the target
# beyond r19's OS flags. Cross-compile with --emit llvm-ir for
# x86_64-pc-windows-msvc, x86_64-w64-windows-gnu, x86_64-unknown-linux-gnu
# and x86_64-unknown-linux-musl, and read the strings.
{% begin %}
  SEEN = "seen win32={{ flag?(:win32) }} linux={{ flag?(:linux) }} gnu={{ flag?(:gnu) }} msvc={{ flag?(:msvc) }} musl={{ flag?(:musl) }} llvm={{ Crystal::LLVM_VERSION.id }} triple={{ Crystal::TARGET_TRIPLE.id }} msvc_triple={{ Crystal::TARGET_TRIPLE == "x86_64-pc-windows-msvc" }}"
{% end %}
puts SEEN
