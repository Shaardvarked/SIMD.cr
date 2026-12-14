# Static W1b consumers. Keep the native recovery driver separate.
{% if flag?(:w1b_distances) && !flag?(:w1b_codegen) && !flag?(:w1b_adjacent) %}
  require "./distances"
{% elsif flag?(:w1b_codegen) && !flag?(:w1b_distances) && !flag?(:w1b_adjacent) %}
  require "../../elementwise/codegen"
{% elsif flag?(:w1b_adjacent) && !flag?(:w1b_codegen) && !flag?(:w1b_distances) %}
  require "../../elementwise/adjacent"
{% else %}
  {% raise "Select exactly one Win64 static probe" %}
{% end %}
