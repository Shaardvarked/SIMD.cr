// Only on this bench branch. Runs a command and prints its instructions and mispredicted
// branches in user mode, or says that this machine has no such counters.
#include <errno.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static int counter(uint64_t config) {
    struct perf_event_attr a;
    memset(&a, 0, sizeof a);
    a.type = PERF_TYPE_HARDWARE;
    a.size = sizeof a;
    a.config = config;
    a.inherit = 1;
    a.exclude_kernel = 1;
    a.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
}

int main(int argc, char **argv) {
    int instructions = counter(PERF_COUNT_HW_INSTRUCTIONS), misses = counter(PERF_COUNT_HW_BRANCH_MISSES);
    if (instructions < 0 || misses < 0) {
        printf("no counters here: %s\n", strerror(errno));
        return 0;
    }
    if (argc < 2) return 0;
    pid_t child = fork();
    if (child == 0) {
        execvp(argv[1], argv + 1);
        _exit(127);
    }
    int status = 0;
    waitpid(child, &status, 0);
    uint64_t i = 0, m = 0;
    if (read(instructions, &i, sizeof i) < 0 || read(misses, &m, sizeof m) < 0) return 1;
    printf("instructions %llu mispredicted %llu\n", (unsigned long long)i, (unsigned long long)m);
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
