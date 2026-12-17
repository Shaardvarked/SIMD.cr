/* Keep the W3 consumer unchanged. Only its two frame paths may exit before init. */
static int w4_read_frames(int, char **);
#define w1a_start w4_read_frames
#include "../w1c_check.c"
#undef w1a_start
#include "baseline_identity.h"

int w1a_start(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "--check-frames") && strcmp(argv[1], "--check-controls")))
        return -1;
    if (!w4_identify_child(!strcmp(argv[1], "--check-controls") ? 1 : 2)) exit(94);
    return w4_read_frames(argc, argv);
}
