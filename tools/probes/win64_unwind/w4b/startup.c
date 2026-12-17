/* Initialized side of the offline control image. Frame traffic exits in w1a_start.
 * This endpoint only samples tables. It grants no direct-call or hardware credit. */
#include <windows.h>
#include <bcrypt.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <io.h>
#include <fcntl.h>
#include "../w1_image.h"

static int writable(unsigned rva, unsigned bytes) {
    const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
    for (unsigned j = 0; j < nt->FileHeader.NumberOfSections; ++j, ++s) {
        if (rva < s->VirtualAddress) continue;
        unsigned off = rva - s->VirtualAddress;
        if (off >= s->Misc.VirtualSize || bytes > s->Misc.VirtualSize - off) continue;
        unsigned perms = IMAGE_SCN_MEM_EXECUTE | IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE |
                         IMAGE_SCN_MEM_DISCARDABLE;
        return (s->Characteristics & perms) == (IMAGE_SCN_MEM_READ | IMAGE_SCN_MEM_WRITE);
    }
    return 0;
}

int w4_initialized(int argc, char **argv, uint32_t raw, uint32_t effective) {
    if (argc != 3 || strcmp(argv[1], "--check-initialization") || !image_matches(argv[2]))
        return 41;
    if (_setmode(_fileno(stdin),_O_BINARY)<0 || _setmode(_fileno(stdout),_O_BINARY)<0)
        return 42;
    base = (const unsigned char *)GetModuleHandleW(NULL);
    if (!base) return 43;
    nt = (const IMAGE_NT_HEADERS64 *)(base+((const IMAGE_DOS_HEADER *)base)->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 44;
    uint32_t rva[2];
    if (fread(rva, sizeof rva, 1, stdin) != 1 || fgetc(stdin)!=EOF || ferror(stdin) ||
        !writable(rva[0],160) || !writable(rva[1],64) ||
        !(rva[0]+160ULL <= rva[1] || rva[1]+64ULL <= rva[0])) return 45;
    const uint32_t words[] = {0x34494e49,raw,effective,nt->OptionalHeader.SizeOfImage};
    uintptr_t origin = (uintptr_t)base;
    return fwrite(words, sizeof words, 1, stdout)!=1 || fwrite(&origin,8,1,stdout)!=1 ||
           fwrite(base+rva[0],160,1,stdout)!=1 || fwrite(base+rva[1],64,1,stdout)!=1 || fflush(stdout) ? 46 : 0;
}
