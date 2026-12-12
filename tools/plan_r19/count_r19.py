"""Per-function instruction counts, zmm references and outgoing transfers
in an LLVM --emit asm file (ELF or COFF). python3 -I count_r19.py file.s"""
import re, sys
text = open(sys.argv[1]).read().splitlines()
label = re.compile(r'^("?[^\s:"]+"?|"[^"]+"):\s*(#.*)?$')
funcs, cur = {}, None
for line in text:
    m = label.match(line)
    if m and not line.startswith((".L", "\t")):
        name = m.group(1).strip('"')
        if not name.startswith(".L") and not name.startswith("L"):
            cur = name
            funcs[cur] = []
            continue
    if cur is None:
        continue
    t = line.strip()
    if not t or t.startswith((".", "#")) or t.endswith(":"):
        continue
    funcs[cur].append(t)
want = sys.argv[2:] or ["call_shl_base", "call_rotl_base", "call_avgf_base",
                        "call_avgc_base", "call_clamp_base", "shl_base_cold",
                        "avgf_avx512", "avgc_avx512", "rotl_avx2"]
for w in want:
    hits = [k for k in funcs if re.search(r'(^|[^A-Za-z_])' + re.escape(w) + r'([^A-Za-z_0-9]|$)', k)]
    for k in hits:
        ins = funcs[k]
        ops = [i.split()[0] for i in ins]
        zmm = sum(i.count("%zmm") for i in ins)
        xfer = [i for i in ins if re.match(r'(call|jmp)\w*\s', i) and not re.search(r'\s\.L|\sLBB', i)]
        saves = [i for i in ins if re.match(r'(push|movaps|vmovaps)\w*\s.*(%rsi|%rdi|%xmm6|%xmm7|%rsp\))', i) and ('push' in i or '%xmm6' in i or '%xmm7' in i)]
        vec = sorted({o for o in ops if o.startswith(("vp", "p")) and o not in ("push", "pushq", "pop", "popq")})
        print(f"{w}: {len(ins)} instructions, zmm refs {zmm}, transfers {xfer[:3]}, saves {[s.split()[-1] for s in saves][:4]}, vector ops {vec[:8]}")
