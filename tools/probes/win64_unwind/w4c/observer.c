/* Standalone control observer. No Crystal, library or dispatch entry. */
#include <string.h>

int w1a_start(int argc, char **argv);

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--check-controls")) return 90;
    w1a_start(argc, argv);
    return 91;  /* A handled request always exits in the reader. */
}
