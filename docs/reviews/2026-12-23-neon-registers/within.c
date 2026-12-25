#define _DARWIN_C_SOURCE 1
#include <sys/resource.h>
#include <libproc.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

typedef uint64_t pair_fn(uint64_t, uint64_t);
extern pair_fn slot0, slot1, slot2, slot3, slot4, slot5;
static pair_fn *const slot[] = {slot0, slot1, slot2, slot3, slot4, slot5};

enum { VARIANTS = 12, COUNT = VARIANTS * VARIANTS };
struct reading {
    unsigned code;
    uint64_t result, instructions, cycles;
};

static int inspect(pid_t pid, struct rusage_info_v6 *usage) {
    return proc_pid_rusage(pid, RUSAGE_INFO_V6, (rusage_info_t *)usage);
}

int main(int argc, char **argv) {
    static const char codes[] = "0123456789ab";
    if (argc != 2 || strlen(argv[1]) != COUNT)
        return 1;
    struct reading rows[COUNT] = {0};
    for (int i = 0; i < COUNT; i++) {
        const char *p = strchr(codes, argv[1][i]);
        if (!p)
            return 2;
        rows[i].code = (unsigned)(p - codes);
    }
    const pid_t pid = getpid();
    struct rusage_info_v6 before = {0}, after = {0};
    if (inspect(pid, &before))
        return 3;
    uint64_t warm = 0;
    for (int i = 0; i < VARIANTS; i++)
        warm += slot[i % 6](65536, i < 6 ? 3 : 11);
    if ((uint32_t)warm != VARIANTS * 65536)
        return 4;
    for (int i = 0; i < COUNT; i++) {
        const unsigned code = rows[i].code;
        pair_fn *f = slot[code % 6];
        const uint64_t outer = code < 6 ? 3 : 11;
        if (inspect(pid, &before))
            return 5;
        const uint64_t answer = f(1000000, outer);
        if (inspect(pid, &after))
            return 6;
        if (before.ri_cycles >= after.ri_cycles || before.ri_instructions >= after.ri_instructions)
            return 7;
        rows[i].result = answer;
        rows[i].cycles = after.ri_cycles - before.ri_cycles;
        rows[i].instructions = after.ri_instructions - before.ri_instructions;
    }
    puts("code,result,instructions,cycles");
    for (int i = 0; i < COUNT; i++)
        printf("%u,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", rows[i].code,
            rows[i].result, rows[i].instructions, rows[i].cycles);
    return 0;
}
