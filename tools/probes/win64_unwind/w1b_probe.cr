# Static W1b consumers. Keep the native recovery driver separate.
{% if [flag?(:w1b_distances), flag?(:w1b_codegen), flag?(:w1b_adjacent), flag?(:w1b_half_float)].select { |enabled| enabled }.size != 1 %}
  {% raise "Select exactly one Win64 static probe" %}
{% elsif flag?(:w1b_distances) %}
  require "./distances"
{% elsif flag?(:w1b_codegen) %}
  require "../../elementwise/codegen"
{% elsif flag?(:w1b_adjacent) %}
  require "../../elementwise/adjacent"
{% else %}
  require "./half_float"
{% end %}
