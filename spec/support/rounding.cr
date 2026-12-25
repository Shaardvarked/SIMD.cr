{% if flag?(:x86_64) %}
  lib Test::Rounding
    fun fesetround(mode : Int32) : Int32
    fun fegetround : Int32
  end
{% end %}
