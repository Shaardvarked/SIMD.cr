/* Initialized W4 observer. The parent supplies bytes from a reviewed linked image. */
#include <windows.h>
#include <bcrypt.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <io.h>
#include <fcntl.h>
#include "../w1_image.h"
#include "baseline_identity.h"
#include "live_image.h"
#include "baseline_calls.h"

/* Preserve the raw capability, including a reported zero. Sample before
 * entering the driver, independently of its admission and shim snapshots. */
static uint32_t host_mxcsr_mask(void) {
    _Alignas(16) unsigned char state[512];
    __asm__ volatile("fxsave64 %0" : "=m"(state));
    uint32_t mask;
    memcpy(&mask, state + 28, sizeof mask);
    return mask;
}

int w4_initialized(int argc, char **argv, uint32_t raw, uint32_t effective) {
    if (argc != 3 || !image_matches(argv[2])) return 41;
    int direct = !strcmp(argv[1], "--check-direct");
    if (!direct && strcmp(argv[1], "--check-initialization")) return 41;
    if (_setmode(_fileno(stdin), _O_BINARY) < 0 || !w4_identify_child(direct ? 4 : 3)) return 42;
    base = (const unsigned char *)GetModuleHandleW(NULL);
    if (!base) return 43;
    nt = (const IMAGE_NT_HEADERS64 *)(base + ((const IMAGE_DOS_HEADER *)base)->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 44;
    W4Live live;
    int status = w4_live_start(&live, raw, effective);
    if (status) return status;
    if (direct && (status = w4_direct_batch(&live, host_mxcsr_mask()))) return status;
    if (fgetc(stdin) != EOF || ferror(stdin)) return 45;
    return w4_live_end(&live);
}
