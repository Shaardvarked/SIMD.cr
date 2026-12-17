/* Standalone control observer. No Crystal, library or dispatch entry. */
#include <windows.h>
#include <fcntl.h>
#include <io.h>
#include <stdlib.h>
#include <string.h>

int w1a_start(int argc, char **argv);

int main(int argc, char **argv) {
    if (argc != 2 || strcmp(argv[1], "--check-controls")) return 90;
    const char *launch = getenv("W4_FRAME_LAUNCH");
    const char *mask = getenv("SIMD_DISABLE_FEATURES");
    if (!launch || strlen(launch) != 64 || (mask && strcmp(mask, "all"))) return 92;
    /* Prefix the untouched W1C00001 response with the identity of this child.
       _write goes directly to the inherited pipe before C stream output. */
    struct {
        DWORD pid, masked;
        FILETIME creation;
        char launch[64];
    } header;
    FILETIME finished, kernel, user;
    _Static_assert(sizeof(header) == 80, "observer identity extent");
    if (!GetProcessTimes(GetCurrentProcess(), &header.creation, &finished, &kernel, &user))
        return 93;
    header.pid = GetCurrentProcessId();
    header.masked = mask != NULL;
    memcpy(header.launch, launch, sizeof header.launch);
    if (_setmode(1, _O_BINARY) < 0 || _write(1, &header, sizeof header) != sizeof header)
        return 94;
    w1a_start(argc, argv);
    return 91;  /* A handled request always exits in the reader. */
}
