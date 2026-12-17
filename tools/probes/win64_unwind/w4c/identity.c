/* Identity of the process which supplies the direct ABI byte stream. */
#include <windows.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "w4_cpu.h"
#include "w1_image.h"

int w4_identify(BCRYPT_ALG_HANDLE *provider, BCRYPT_HASH_HANDLE *stream) {
    /* The plan digest commits to a fresh challenge, the independently assigned
       job, CPU inventory, command, expected cases and executable digest. */
    struct {
        char magic[8];
        DWORD pid, reserved;
        FILETIME creation;
        W4Cpu cpu;
        char plan[64], image[64];
    } header = {0};
    FILETIME end, kernel, user;
    char image[65] = {0};
    _Static_assert(sizeof(header) == 208, "direct identity extent");
    (void)contains; /* The shared header also implements the frame range check. */
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 ||
        fread(header.plan, 1, 64, stdin) != 64 || fread(image, 1, 64, stdin) != 64 ||
        fgetc(stdin) != EOF || ferror(stdin) || !image_matches(image)) return 0;
    if (!GetProcessTimes(GetCurrentProcess(), &header.creation, &end, &kernel, &user) ||
        !w4_read_cpu(&header.cpu)) return 0;
    memcpy(header.magic, "W4DIRECT", 8);
    header.pid = GetCurrentProcessId();
    memcpy(header.image, image, 64);

    /* Accumulate header and observations inside the child, before the
       supervisor creates its receipt. This is a checksum, not a signature. */
    return !BCryptOpenAlgorithmProvider(provider, BCRYPT_SHA256_ALGORITHM, NULL, 0) &&
           !BCryptCreateHash(*provider, stream, NULL, 0, NULL, 0, 0) &&
           !BCryptHashData(*stream, (PUCHAR)&header, sizeof header, 0) &&
           fwrite(&header, sizeof header, 1, stdout) == 1;
}
