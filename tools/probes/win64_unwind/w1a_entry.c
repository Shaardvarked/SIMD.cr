// Cross-object relocations must name two distinct twins before linking.
extern unsigned bridge(unsigned), twin_a(unsigned), twin_b(unsigned), different(unsigned);

__declspec(noinline) unsigned w1a_entry(unsigned n) {
    unsigned h = bridge(n);
    unsigned a = twin_a(n);
    unsigned b = twin_b(n);
    unsigned d = different(n);
    return h + a + b + d;
}
