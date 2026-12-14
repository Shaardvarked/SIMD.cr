// Compile independently with -ffunction-sections, without LTO. Neither of
// the identical functions is address-taken. Both are called from w1a_entry.
#define CONTROL __declspec(noinline)
static const unsigned table[4] = {101, 103, 107, 109};

static CONTROL unsigned hidden(unsigned n) {
    volatile unsigned value = n + table[n & 3];
    return value;
}

CONTROL unsigned bridge(unsigned n) { return hidden(n) + 2; }
CONTROL unsigned twin_a(unsigned n) { return n + 7; }
CONTROL unsigned twin_b(unsigned n) { return n + 7; }
CONTROL unsigned different(unsigned n) { return n + 9; }
CONTROL unsigned unused(unsigned n) { return n + 11; }
