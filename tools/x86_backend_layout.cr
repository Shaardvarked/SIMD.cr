# Splits an x86-64 domain backend, src/simd/backends/x86/<domain>.cr, by tier
# into backends/x86/{sse2,avx2,avx512}/<domain>.cr as a pure move, and checks
# a split against the file it came from (docs/PLAN.md, D1, D2 and D6).
#
#   crystal run tools/x86_backend_layout.cr -- --plan DOMAIN
#   crystal run tools/x86_backend_layout.cr -- --apply DOMAIN
#   crystal run tools/x86_backend_layout.cr -- --check DOMAIN [--base REV]
#   crystal run tools/x86_backend_layout.cr -- --lint
#
# --plan prints each top-level item of the domain's file with its lines and
# destination. --apply writes the files and the domain's `require` lines.
# --check proves the working tree's split is a partition of the file at REV
# (default HEAD): every item's bytes in exactly one new file, in original
# order, with nothing added; it also runs the lints. --lint checks every
# domain already split (tools/verify.sh runs it).
#
# An item is a top-level node of the module body with its annotations and
# every blank or comment line above it, back to the previous item's code.
# Destinations follow docs/PLAN.md D2; the first rule that matches decides.
# Constants never move (rule 6): Crystal initialises them at startup in
# definition order, so moving one would change the program.
require "compiler/crystal/syntax"

module X86Layout
  ROOT    = File.expand_path("..", __DIR__)
  X86_DIR = "src/simd/backends/x86"
  DOMAINS = %w(math norm half_float distances linalg compress complex quant clmul base64 json utf8)
  FOLDERS = %w(sse2 avx2 avx512) # tiers 1-2, 3 and 4; "shared" stays at the old path
  RANK    = {"shared" => 0, "sse2" => 1, "avx2" => 2, "avx512" => 3}

  # Reviewed exceptions, by domain and item key (as --plan prints it), each
  # with the reason it cannot follow D2. Empty until a move needs one.
  EXCEPTIONS = {} of String => Hash(String, String)

  # Tokens whose meaning depends on the file they sit in (D6).
  FILE_TOKENS = /__FILE__|__DIR__|__END_LINE__|__LINE__|\bread_file\b|\{[{%]\s*run\(/

  class Fail < Exception
  end

  class Item
    getter index : Int32
    getter module_index : Int32
    getter first_line : Int32
    getter last_line : Int32
    getter text : String
    getter kind : String
    getter name : String
    getter features : Array(String)
    getter node : Crystal::ASTNode
    getter macro_args : Array(String)
    property tier : String? = nil
    property reason : String = ""

    def initialize(@index, @module_index, @first_line, @last_line, @text, @kind, @name, @features, @node, @macro_args)
    end

    def key : String
      @kind == "call" ? "call #{@name}(#{@macro_args.join(", ")})" : "#{@kind} #{@name}"
    end
  end

  # A parsed backend file: the text outside its module bodies (`outside`, one
  # piece before each module body and one after the last) and each body's
  # items and trailing trivia.
  class Parsed
    getter module_name : String
    getter items : Array(Item)
    getter outside : Array(String)
    getter trailing : Array(String)

    def initialize(@module_name, @items, @outside, @trailing)
    end
  end

  def self.code_line?(line : String) : Bool
    stripped = line.strip
    !stripped.empty? && !stripped.starts_with?('#')
  end

  def self.unwrap(node : Crystal::ASTNode) : Crystal::ASTNode
    node.is_a?(Crystal::VisibilityModifier) ? node.exp : node
  end

  def self.parse(text : String, label : String) : Parsed
    lines = text.lines(chomp: false)
    root = Crystal::Parser.parse(text)
    tops = root.is_a?(Crystal::Expressions) ? root.expressions : [root]
    modules = tops.select(Crystal::ModuleDef)
    raise Fail.new("#{label}: no module") if modules.empty?
    names = modules.map(&.name.to_s).uniq
    raise Fail.new("#{label}: modules #{names.join(", ")}; expected one module, opened any number of times") if names.size != 1
    tops.each do |top|
      next if top.is_a?(Crystal::ModuleDef) || top.is_a?(Crystal::Require) || top.is_a?(Crystal::Nop)
      raise Fail.new("#{label}:#{top.location.try(&.line_number)}: top-level #{top.class.name.split("::").last} outside the module")
    end

    items = [] of Item
    outside = [] of String
    trailing = [] of String
    cursor = 1 # next line (1-based) not yet assigned
    modules.each_with_index do |mod, mi|
      open_line = mod.location.not_nil!.line_number
      end_line = mod.end_location.not_nil!.line_number
      outside << lines[(cursor - 1)...open_line].join
      body = mod.body
      nodes = body.is_a?(Crystal::Expressions) ? body.expressions : (body.is_a?(Crystal::Nop) ? [] of Crystal::ASTNode : [body])
      groups = [] of Array(Crystal::ASTNode)
      pending = [] of Crystal::ASTNode
      nodes.each do |n|
        pending << n
        next if n.is_a?(Crystal::Annotation)
        groups << pending
        pending = [] of Crystal::ASTNode
      end
      raise Fail.new("#{label}: annotation with nothing after it") unless pending.empty?

      starts = groups.map { |g| g.first.location.not_nil!.line_number }
      lead = starts.map_with_index do |start, gi|
        floor = gi == 0 ? open_line + 1 : starts[gi - 1] + 1
        line = start
        while line - 1 >= floor && !code_line?(lines[line - 2])
          line -= 1
        end
        line
      end
      trail_start = end_line
      while trail_start - 1 > open_line && !code_line?(lines[trail_start - 2])
        trail_start -= 1
      end
      groups.each_with_index do |group, gi|
        first = gi == 0 ? open_line + 1 : lead[gi]
        last = gi + 1 < groups.size ? lead[gi + 1] - 1 : trail_start - 1
        if gi > 0 && starts[gi] == starts[gi - 1]
          raise Fail.new("#{label}:#{starts[gi]}: two items share a line")
        end
        node = unwrap(group.last)
        features = group.select(Crystal::Annotation).compact_map do |ann|
          next unless ann.path.to_s == "TargetFeature"
          arg = ann.args.first?
          arg.is_a?(Crystal::StringLiteral) ? arg.value : nil
        end
        kind, name, macro_args = describe(node)
        items << Item.new(items.size, mi, first, last, lines[(first - 1)...last].join, kind, name, features, node, macro_args)
      end
      if groups.empty?
        trail_start = open_line + 1
      end
      trailing << lines[(trail_start - 1)...(end_line - 1)].join
      cursor = end_line
    end
    outside << lines[(cursor - 1)..].join
    Parsed.new(names.first, items, outside, trailing)
  end

  def self.describe(node : Crystal::ASTNode) : {String, String, Array(String)}
    case node
    when Crystal::Def
      {"def", (node.receiver ? "self." : "") + node.name, [] of String}
    when Crystal::Macro
      {"macro", node.name, [] of String}
    when Crystal::Assign
      {"const", node.target.to_s, [] of String}
    when Crystal::Call
      {"call", node.name, node.args.map(&.to_s)}
    when Crystal::MacroIf, Crystal::MacroFor, Crystal::MacroExpression, Crystal::MacroLiteral
      defs = node.to_s.scan(/\bdef\s+(?:self\.)?(\w+)/).map(&.[1])
      {"macro-block", defs.empty? ? "without defs" : "#{defs.first} (#{defs.size} defs)", [] of String}
    else
      {node.class.name.split("::").last.downcase, node.to_s.lines.first? || "", [] of String}
    end
  end

  # D2 rules 1-3: a TargetFeature string's tier.
  def self.feature_tier(feature : String) : String
    # Only enabled features raise the tier. For example, -avx keeps a
    # baseline SSE2 tail from being vectorized with YMM registers.
    names = feature.split(',').map { |f| f.strip.lchop('+') }
    return "avx512" if names.any?(&.starts_with?("avx512"))
    return "avx2" if names.any? { |f| {"avx", "avx2", "fma", "f16c", "avxvnni"}.includes?(f) }
    "sse2"
  end

  TARGET_FEATURE = /TargetFeature\(\s*"([^"{}]*)"\s*\)/

  # The TargetFeature strings a piece of text generates: literal ones, and
  # those of every domain macro it calls, with literal arguments substituted
  # (D2 rule 7). Returns nil when a string cannot be resolved.
  def self.generated_features(text : String, macros : Hash(String, Item), depth = 0) : Array(String)?
    return nil if depth > 4
    found = text.scan(TARGET_FEATURE).map(&.[1])
    return nil if text =~ /TargetFeature\(\s*\{\{/
    macros.each do |name, mac|
      # A call with or without parentheses: `name(a, b)` or `name a, b`.
      text.scan(/(?<![\w.])#{Regex.escape(name)}(?:\(([^()]*)\)|[ \t]+([^\n#]*)|(?=[ \t]*(?:\n|\z)))/) do |m|
        inner = macro_features(mac, split_args(m[1]? || m[2]? || ""), macros, depth)
        return nil unless inner
        found.concat(inner)
      end
    end
    found
  end

  # The TargetFeature strings one call of a domain macro generates.
  def self.macro_features(mac : Item, args : Array(String), macros : Hash(String, Item), depth : Int32) : Array(String)?
    mdef = mac.node.as(Crystal::Macro)
    expanded = mdef.body.to_s
    mdef.args.each_with_index do |arg, ai|
      value = args[ai]? || next
      expanded = expanded.gsub(/\{\{\s*#{Regex.escape(arg.name)}\.id\s*\}\}/, value.strip('"'))
      expanded = expanded.gsub(/\{\{\s*#{Regex.escape(arg.name)}\s*\}\}/, value)
    end
    generated_features(expanded, macros.reject { |k, _| k == mac.name }, depth + 1)
  end

  # Splits a macro call's argument text on commas outside quotes and brackets.
  def self.split_args(text : String) : Array(String)
    args = [] of String
    depth = 0
    quote = nil.as(Char?)
    current = String::Builder.new
    text.each_char do |c|
      if quote
        quote = nil if c == quote
      elsif c == '"' || c == '\''
        quote = c
      elsif "([{".includes?(c)
        depth += 1
      elsif ")]}".includes?(c)
        depth -= 1
      elsif c == ',' && depth == 0
        args << current.to_s.strip
        current = String::Builder.new
        next
      end
      current << c
    end
    last = current.to_s.strip
    args << last unless last.empty?
    args
  end

  def self.suffix_tier(name : String) : String?
    return "avx512" if name =~ /_avx512/
    return "avx2" if name =~ /_avx2|_fma\b|_f16c|_avx_vnni|_avx\b/
    return "sse2" if name =~ /_sse\d*|_ssse3/
    nil
  end

  def self.references?(text : String, name : String) : Bool
    bare = name.lchop("self.")
    !!(text =~ /(?<![\w@$])#{Regex.escape(bare)}(?![\w?!=])/)
  end

  # Assigns every item its folder by D2, and records why.
  def self.classify(domain : String, items : Array(Item)) : Nil
    macros = {} of String => Item
    items.each { |item| macros[item.name] = item if item.kind == "macro" }
    exceptions = EXCEPTIONS[domain]? || {} of String => String
    items.each do |item|
      if tier = exceptions[item.key]?
        item.tier, item.reason = tier, "reviewed exception"
        next
      end
      unless item.features.empty?
        tiers = item.features.map { |f| feature_tier(f) }.uniq
        raise Fail.new("#{domain}: #{item.key}: annotations name several tiers") if tiers.size > 1
        item.tier, item.reason = tiers.first, "rule 1-3: @[TargetFeature(\"#{item.features.first}\")]"
        next
      end
      if item.kind == "const"
        item.tier, item.reason = "shared", "rule 6: constants stay shared, in order (startup initialises them in definition order)"
        next
      end
      case item.kind
      when "call", "macro-block"
        mac = item.kind == "call" ? macros[item.name]? : nil
        found = mac ? macro_features(mac, item.macro_args, macros, 0) : generated_features(item.text, macros)
        if found.nil?
          raise Fail.new("#{domain}: #{item.key}: cannot resolve its TargetFeature strings; add a reviewed exception")
        end
        tiers = found.map { |f| feature_tier(f) }.uniq
        if tiers.size > 1
          raise Fail.new("#{domain}: #{item.key}: generates kernels for #{tiers.join(", ")}; add a reviewed exception")
        end
        defs = item.text.scan(/\bdef\s+(?:self\.)?(\w+)/).map(&.[1])
        def_tiers = defs.map { |d| suffix_tier(d) }
        if tiers.size == 1
          item.tier, item.reason = tiers.first, "rule 7: generates @[TargetFeature(\"#{found.first}\")]"
        elsif item.kind == "macro-block" && !defs.empty? && def_tiers.all? && def_tiers.uniq.size == 1
          item.tier, item.reason = def_tiers.first.not_nil!, "rule 5: names of the defs it holds"
        elsif item.kind == "call" && (tier = suffix_tier(item.name))
          item.tier, item.reason = tier, "rule 7: macro name"
        end
      when "def"
        if tier = suffix_tier(item.name)
          item.tier, item.reason = tier, "rule 5: name suffix"
        end
      end
    end
    # Rules 5-7, reference test, to a fixpoint: an item with no tier of its
    # own goes to the one tier every referring item is in, else shared.
    loop do
      changed = false
      items.each do |item|
        next if item.tier
        referrers = items.reject(&.same?(item)).select { |other| references?(other.text, item.name) }
        if referrers.empty?
          item.tier, item.reason = "shared", "rules 5-7: no reference from this domain's items"
          changed = true
          next
        end
        next if referrers.any? { |r| r.tier.nil? }
        tiers = referrers.map(&.tier.not_nil!).uniq
        if tiers.size == 1 && tiers.first != "shared"
          item.tier, item.reason = tiers.first, "rules 5-7: referenced only from #{tiers.first}"
        else
          item.tier, item.reason = "shared", "rules 5-7: referenced from #{tiers.join(", ")}"
        end
        changed = true
      end
      break unless changed
    end
    items.each do |item|
      item.tier, item.reason = "shared", "rules 5-7: mutual references only" unless item.tier
    end
  end

  def self.read(path : String) : String
    File.read(File.join(ROOT, path))
  end

  def self.git_show(rev : String, path : String) : String
    output = IO::Memory.new
    error = IO::Memory.new
    status = Process.run("git", ["show", "#{rev}:#{path}"], chdir: ROOT, output: output, error: error)
    raise Fail.new("git show #{rev}:#{path}: #{error.to_s.strip}") unless status.success?
    output.to_s
  end

  def self.domain_path(domain : String, folder : String) : String
    folder == "shared" ? "#{X86_DIR}/#{domain}.cr" : "#{X86_DIR}/#{folder}/#{domain}.cr"
  end

  def self.check_domain!(domain : String) : Nil
    raise Fail.new("unknown domain #{domain}; expected one of #{DOMAINS.join(", ")}") unless DOMAINS.includes?(domain)
  end

  def self.plan(domain : String) : Parsed
    parsed = parse(read(domain_path(domain, "shared")), domain_path(domain, "shared"))
    raise Fail.new("#{domain}: already split") if FOLDERS.any? { |f| File.exists?(File.join(ROOT, domain_path(domain, f))) }
    classify(domain, parsed.items)
    parsed
  end

  def self.print_plan(domain : String, parsed : Parsed) : Nil
    parsed.items.each do |item|
      printf("%4d  %5d-%-5d  %-7s %-50s %s\n", item.index, item.first_line, item.last_line, item.tier, item.key[0, 50], item.reason)
    end
    counts = parsed.items.group_by(&.tier.not_nil!).transform_values(&.size)
    puts "#{domain}: #{parsed.items.size} items; " + (["shared"] + FOLDERS).map { |f| "#{f} #{counts[f]? || 0}" }.join(", ")
  end

  def self.tier_header(domain : String, folder : String) : String
    <<-TEXT
    # x86-64 #{domain} kernels for the #{folder} tier, originally split from
    # backends/x86/#{domain}.cr by tools/x86_backend_layout.cr (see
    # docs/ARCHITECTURE.md, "Backend Directory Layout").

    TEXT
  end

  # The one change to an item's bytes: an item that becomes the first in a
  # module body loses its leading blank lines, as `crystal tool format` would.
  def self.lstrip_blank_lines(text : String) : String
    text.sub(/\A(?:[ \t]*\n)+/, "")
  end

  # Whether `moved` is `original` as `crystal tool format` may rewrite it:
  # the same text apart from horizontal whitespace and blank lines (constant
  # alignment, a blank line the formatter adds or removes), and the same
  # syntax tree, so no whitespace inside a literal changed.
  def self.equivalent?(original : String, moved : String) : Bool
    return true if original == moved
    return false unless squeeze(original) == squeeze(moved)
    syntax(original) == syntax(moved)
  end

  def self.squeeze(text : String) : String
    text.lines.map { |l| l.strip.gsub(/[ \t]+/, " ") }.reject(&.empty?).join("\n")
  end

  def self.syntax(text : String) : String
    Crystal::Parser.parse("module LayoutProbe\n#{text}\nend\n").to_s
  end

  def self.render(domain : String, parsed : Parsed) : Hash(String, String)
    out = {} of String => String
    shared = String.build do |io|
      parsed.outside.each_with_index do |piece, mi|
        io << piece
        next if mi == parsed.trailing.size
        kept = parsed.items.select { |item| item.module_index == mi && item.tier == "shared" }
        kept.each_with_index { |item, ki| io << (ki == 0 ? lstrip_blank_lines(item.text) : item.text) }
        io << parsed.trailing[mi]
      end
    end
    out["shared"] = shared
    FOLDERS.each do |folder|
      moved = parsed.items.select { |item| item.tier == folder }
      next if moved.empty?
      out[folder] = String.build do |io|
        io << tier_header(domain, folder)
        io << "module " << parsed.module_name << "\n"
        moved.each_with_index { |item, ki| io << (ki == 0 ? lstrip_blank_lines(item.text) : item.text) }
        io << "end\n"
      end
    end
    out
  end

  def self.require_line(domain : String, folder : String) : String
    folder == "shared" ? %(require "./backends/x86/#{domain}") : %(require "./backends/x86/#{folder}/#{domain}")
  end

  def self.apply(domain : String) : Nil
    parsed = plan(domain)
    files = render(domain, parsed)
    files.each do |folder, text|
      path = File.join(ROOT, domain_path(domain, folder))
      Dir.mkdir_p(File.dirname(path))
      File.write(path, text)
    end
    paths = files.keys.map { |f| domain_path(domain, f) }
    status = Process.run("crystal", ["tool", "format"] + paths, chdir: ROOT, output: STDOUT, error: STDERR)
    raise Fail.new("crystal tool format failed") unless status.success?
    dispatch = "src/simd/#{domain}.cr"
    text = read(dispatch)
    old = require_line(domain, "shared")
    matches = text.lines.select { |l| l.strip == old }
    raise Fail.new("#{dispatch}: expected one `#{old}` line, found #{matches.size}") unless matches.size == 1
    indent = matches.first[/^\s*/]
    replacement = ([old] + FOLDERS.select { |f| files.has_key?(f) }.map { |f| require_line(domain, f) }).map { |l| indent + l }.join("\n")
    File.write(File.join(ROOT, dispatch), text.sub(matches.first, replacement))
    print_plan(domain, parsed)
    puts "#{domain}: wrote #{files.keys.map { |f| domain_path(domain, f) }.join(", ")}; updated #{dispatch}"
  end

  # The partition proof (D6): the working tree's files for `domain` hold
  # exactly the items of the file at `base`, each once, in original order,
  # plus the fixed tier headers, and nothing else.
  def self.check(domain : String, base : String) : Nil
    original_path = domain_path(domain, "shared")
    original = parse(git_show(base, original_path), "#{base}:#{original_path}")
    classify(domain, original.items)
    present = (["shared"] + FOLDERS).select { |f| File.exists?(File.join(ROOT, domain_path(domain, f))) }
    used = Array(Bool).new(original.items.size, false)
    reformatted = 0
    placed = {} of Int32 => String
    present.each do |folder|
      path = domain_path(domain, folder)
      text = read(path)
      parsed = parse(text, path)
      raise Fail.new("#{path}: module #{parsed.module_name}, expected #{original.module_name}") if parsed.module_name != original.module_name
      if folder == "shared"
        raise Fail.new("#{path}: text outside the module changed") if parsed.outside != original.outside
        raise Fail.new("#{path}: trailing text inside a module changed") if parsed.trailing != original.trailing
      else
        expected = tier_header(domain, folder) + "module #{original.module_name}\n"
        raise Fail.new("#{path}: header differs from the tool's") unless parsed.outside == [expected, "end\n"]
        raise Fail.new("#{path}: text after the last item") unless parsed.trailing.all?(&.empty?)
      end
      last = -1
      parsed.items.each do |item|
        index = (0...original.items.size).find do |i|
          !used[i] && original.items[i].key == item.key && equivalent?(original.items[i].text, item.text)
        end
        reformatted += 1 if index && original.items[index].text != item.text
        raise Fail.new("#{path}:#{item.first_line}: #{item.key} is not an unused item of #{base}:#{original_path}") unless index
        raise Fail.new("#{path}:#{item.first_line}: #{item.key} is out of original order") if index < last
        used[index] = true
        placed[index] = folder
        last = index
      end
    end
    missing = original.items.reject { |item| used[item.index] }
    raise Fail.new("#{domain}: items missing from the split: #{missing.map(&.key).join(", ")}") unless missing.empty?
    misplaced = original.items.reject { |item| placed[item.index] == item.tier }
    unless misplaced.empty?
      raise Fail.new("#{domain}: items not where D2 puts them: " + misplaced.map { |i| "#{i.key} in #{placed[i.index]}, D2 says #{i.tier}" }.join("; "))
    end
    lint(domain, present)
    requires = read("src/simd/#{domain}.cr").lines.map(&.strip).select(&.starts_with?(%(require "./backends/x86/)))
    want = present.map { |f| require_line(domain, f) }
    got = requires.select { |r| r.ends_with?("/#{domain}\"") }
    raise Fail.new("src/simd/#{domain}.cr: requires #{got}, expected #{want} in that order") unless got == want
    sizes = present.map { |f| "#{domain_path(domain, f)} #{original.items.count { |i| placed[i.index] == f }}" }
    puts "#{domain}: partition PASS against #{base}: #{original.items.size} items, each once and in order (#{sizes.join(", ")}); " \
         "#{original.items.size - reformatted} byte-identical, #{reformatted} re-spaced by crystal tool format with the same syntax tree"
  end

  # Lints for a domain's current files (D6): no `flag?` or file-dependent
  # token in a tier file, no two definitions with one signature, and every
  # macro defined before its first use in `require` order.
  def self.lint(domain : String, present : Array(String)) : Nil
    all = [] of {String, Item}
    present.each do |folder|
      path = domain_path(domain, folder)
      text = read(path)
      if folder != "shared"
        raise Fail.new("#{path}: contains flag?") if text.includes?("flag?")
        if m = text.match(FILE_TOKENS)
          raise Fail.new("#{path}: contains #{m[0]}, whose meaning depends on the file")
        end
      end
      parse(text, path).items.each { |item| all << {folder, item} }
    end
    seen = {} of String => String
    all.each do |folder, item|
      node = item.node
      next unless node.is_a?(Crystal::Def)
      signature = "#{node.receiver ? "self." : ""}#{node.name}(#{node.args.map { |a| "#{a.name} : #{a.restriction}" }.join(", ")})"
      if previous = seen[signature]?
        raise Fail.new("#{domain}: #{signature} is defined in #{previous} and #{folder}; redefinition order would matter")
      end
      seen[signature] = folder
    end
    all.each_with_index do |(folder, item), position|
      next unless item.kind == "macro"
      all.each_with_index do |(other_folder, other), other_position|
        next if other_position >= position || other.same?(item)
        if references?(other.text, item.name)
          raise Fail.new("#{domain}: macro #{item.name} (#{folder}) is used by #{other.key} (#{other_folder}) before it is defined")
        end
      end
    end
  end

  def self.lint_all : Nil
    split = DOMAINS.select { |d| FOLDERS.any? { |f| File.exists?(File.join(ROOT, domain_path(d, f))) } }
    split.each do |domain|
      present = (["shared"] + FOLDERS).select { |f| File.exists?(File.join(ROOT, domain_path(domain, f))) }
      lint(domain, present)
      items = present.flat_map { |f| parse(read(domain_path(domain, f)), domain_path(domain, f)).items.map { |i| {f, i} } }
      classify(domain, items.map(&.[1]))
      wrong = items.reject { |folder, item| item.tier == folder }
      unless wrong.empty?
        raise Fail.new("#{domain}: items not where D2 puts them: " + wrong.map { |f, i| "#{i.key} in #{f}, D2 says #{i.tier}" }.join("; "))
      end
    end
    puts "x86 backend layout lint PASS (#{split.size} of #{DOMAINS.size} domains split#{split.empty? ? "" : ": " + split.join(", ")})"
  end

  def self.main(args : Array(String)) : Nil
    case args.first?
    when "--plan"
      domain = args[1]? || raise Fail.new("usage: --plan DOMAIN")
      check_domain!(domain)
      print_plan(domain, plan(domain))
    when "--apply"
      domain = args[1]? || raise Fail.new("usage: --apply DOMAIN")
      check_domain!(domain)
      apply(domain)
    when "--check"
      domain = args[1]? || raise Fail.new("usage: --check DOMAIN [--base REV]")
      check_domain!(domain)
      base = args[2]? == "--base" ? (args[3]? || raise Fail.new("--base needs a revision")) : "HEAD"
      check(domain, base)
    when "--lint"
      lint_all
    else
      raise Fail.new("usage: --plan DOMAIN | --apply DOMAIN | --check DOMAIN [--base REV] | --lint")
    end
  end
end

begin
  X86Layout.main(ARGV)
rescue ex : X86Layout::Fail
  STDERR.puts "x86_backend_layout: #{ex.message}"
  exit 1
end
