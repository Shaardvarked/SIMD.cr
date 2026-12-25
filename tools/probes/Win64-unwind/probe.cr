# Link the actual single-module probe with the Windows context checker.
{% if flag?(:adjacent_probe) %}
  require "../../elementwise/adjacent"
{% else %}
  require "../../elementwise/code-generation"
{% end %}

lib Probe::Frame
  fun check_frames : Int32
end

exit Probe::Frame.check_frames
