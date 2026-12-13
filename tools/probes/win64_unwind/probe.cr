# Link the actual single-module probe with the Windows context checker.
{% if flag?(:adjacent_probe) %}
  require "../../elementwise/adjacent"
{% else %}
  require "../../elementwise/codegen"
{% end %}

lib LibFrameProbe
  fun check_frames : Int32
end

exit LibFrameProbe.check_frames
