// Native W1a observer. No synthetic contexts, kernel calls or virtual unwinds.
// The parent supplies only ranges already proved against the link inputs.
#include <windows.h>
#include <bcrypt.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

extern unsigned w1a_entry(unsigned);

static const unsigned char *base;
static const IMAGE_NT_HEADERS64 *nt;

static int image_matches(const char *expected) {
    static WCHAR path[32768];
    unsigned char block[4096], hash[32];
    DWORD count = GetModuleFileNameW(NULL, path, 32768);
    if (!count || count >= 32768 || strlen(expected) != 64) return 0;
    HANDLE file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) return 0;
    BCRYPT_ALG_HANDLE provider = NULL;
    BCRYPT_HASH_HANDLE state = NULL;
    int ok = 0;
    if (BCryptOpenAlgorithmProvider(&provider, BCRYPT_SHA256_ALGORITHM, NULL, 0) ||
        BCryptCreateHash(provider, &state, NULL, 0, NULL, 0, 0)) goto cleanup;
    do {
        if (!ReadFile(file, block, sizeof block, &count, NULL)) goto cleanup;
        if (count && BCryptHashData(state, block, count, 0)) goto cleanup;
    } while (count);
    if (BCryptFinishHash(state, hash, sizeof hash, 0)) goto cleanup;
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof hash; ++i)
        if (hex[hash[i] >> 4] != expected[i * 2] ||
            hex[hash[i] & 15] != expected[i * 2 + 1]) goto cleanup;
    ok = 1;
cleanup:
    if (state) BCryptDestroyHash(state);
    if (provider) BCryptCloseAlgorithmProvider(provider, 0);
    CloseHandle(file);
    return ok;
}

static int contains(unsigned rva, unsigned len, int executable) {
    unsigned size = nt->OptionalHeader.SizeOfImage;
    if (!len || rva >= size || len > size - rva) return 0;
    const IMAGE_SECTION_HEADER *s = IMAGE_FIRST_SECTION(nt);
    for (unsigned i = 0; i < nt->FileHeader.NumberOfSections; ++i, ++s) {
        if (rva < s->VirtualAddress) continue;
        unsigned offset = rva - s->VirtualAddress;
        if (offset >= s->Misc.VirtualSize || len > s->Misc.VirtualSize - offset) continue;
        DWORD flags = s->Characteristics;
        return (flags & IMAGE_SCN_MEM_READ) && !(flags & (IMAGE_SCN_MEM_WRITE | IMAGE_SCN_MEM_DISCARDABLE)) &&
               (!!(flags & IMAGE_SCN_MEM_EXECUTE) == executable);
    }
    return 0;
}

static int check_bytes(void) {
    char kind, hex[1025];
    unsigned rva;
    if (scanf(" %c %u %1024s", &kind, &rva, hex) != 3 || (kind != 'X' && kind != 'R')) return 0;
    unsigned len = (unsigned)strlen(hex);
    if (len % 2 || !contains(rva, len / 2, kind == 'X')) return 0;
    const char *digits = "0123456789abcdef";
    for (unsigned i = 0; i < len / 2; ++i) {
        unsigned b = base[rva + i];
        if (hex[i * 2] != digits[b >> 4] || hex[i * 2 + 1] != digits[b & 15]) return 0;
    }
    return 1;
}

static int lookup(const char *expected) {
    char name[48];
    unsigned start, end, unwind, interior;
    if (scanf("%47s %u %u %u %u", name, &start, &end, &unwind, &interior) != 5 ||
        strcmp(name, expected) || interior <= start || interior >= end ||
        !contains(start, end - start, 1) || !contains(unwind, 4, 0)) return 0;
    unsigned pcs[] = {start, interior};
    for (int i = 0; i < 2; ++i) {
        DWORD64 module = 0;
        PRUNTIME_FUNCTION fn = RtlLookupFunctionEntry((DWORD64)(base + pcs[i]), &module, NULL);
        if (!fn || module != (DWORD64)base || fn->BeginAddress != start ||
            fn->EndAddress != end || fn->UnwindData != unwind) return 0;
    }
    printf("lookup %s %u %u %u %u\n", name, start, end, unwind, interior);
    return 1;
}

static int check_frames(void) {
    char sha[65], extra[2];
    unsigned count;
    if (scanf("W1A1 %64s %u", sha, &count) != 2 || !count || count > 65536 ||
        !image_matches(sha)) return 10;
    base = (const unsigned char *)GetModuleHandleW(NULL);
    if (!base) return 11;
    nt = (const IMAGE_NT_HEADERS64 *)(base + ((const IMAGE_DOS_HEADER *)base)->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE || nt->FileHeader.Machine != IMAGE_FILE_MACHINE_AMD64 ||
        nt->OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC) return 11;
    for (unsigned i = 0; i < count; ++i)
        if (!check_bytes()) {
            fprintf(stderr, "mismatched or invalid live byte range %u\n", i);
            return 13;
        }
    if (!lookup("dot_f32_avx2") || !lookup("bit_set_counts_avx2")) return 14;
    if (scanf("%1s", extra) != EOF || ferror(stdin)) return 15;
    printf("W1A1 %s %u controls=4\n", sha, count);
    return 0;
}

// MSVC lays out these helpers before the Crystal object. Absorb the
// space freed by folding and removal before the two measured pilots.
__attribute__((aligned(64))) int w1a_start(int argc, char **argv) {
    // Frame mode terminates in the CRT, before returning to Crystal.main.
    if (argc != 2 || strcmp(argv[1], "--check-frames")) return -1;
    // Exercise all four constant-table entries, including both folded calls.
    static const unsigned expected[] = {126, 132, 140, 146};
    for (unsigned i = 0; i < 4; ++i)
        if (w1a_entry(i) != expected[i]) exit(12);
    exit(check_frames());
}
