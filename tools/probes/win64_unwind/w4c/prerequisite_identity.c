/* Numeric companion launch. The reviewed Crystal observer owns stdout. */
#include <windows.h>
#include <bcrypt.h>
#include <stdint.h>
#include <string.h>
#include "w4_cpu.h"
#include "../w1_image.h"

int w4_pair_identity(unsigned char *output, const char *challenge, const char *image) {
    struct {
        char magic[8];
        DWORD pid, reserved;
        FILETIME creation;
        W4Cpu cpu;
        char plan[64], image[64];
    } header = {0};
    FILETIME end, kernel, user;
    _Static_assert(sizeof(header) == 208, "pair identity extent");
    (void)contains;
    if (!image_matches(image) ||
        !GetProcessTimes(GetCurrentProcess(), &header.creation, &end, &kernel, &user) ||
        !w4_read_cpu(&header.cpu)) return 0;
    memcpy(header.magic, "W4PAIR01", 8);
    header.pid = GetCurrentProcessId();
    memcpy(header.plan, challenge, 64);
    memcpy(header.image, image, 64);
    memcpy(output, &header, sizeof(header));
    return 1;
}
